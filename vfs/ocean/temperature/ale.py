"""Temperature-coordinate ALE: existing enthalpy remap and adaptive projection.

Research translation of the supported algorithm. Same minimum-change step,
energy/entropy constraints and tolerances; no entropy-to-T reconstructions.
"""
from dataclasses import dataclass
import torch
from vfs.ocean.helpers import nonzero_divisor
from vfs.ocean.partial_cells import remap_active_contents
from vfs.ocean.ale import remap_contents, _geometry
from vfs.ocean.stratified.remap import minimum_change_step, AdaptiveThermalReport, ThermalProjectionInfeasible
from vfs.ocean.stratified.enthalpy_remap import EnthalpyRemapReport
from vfs.ocean.stratified.energy_columns import column_terms
from vfs.ocean.mixing.fast_thermo import Caloric
from vfs.ocean.temperature.model import TemperatureOcean


class TemperatureEnergy:
    def __init__(self,ocean):
        self.owner=ocean;self.base=ocean.energy.base;self.reference=ocean.reference
        self.mass_area=ocean.energy.mass_area
    def terms(self,state):
        result=self.base.terms(state)
        ref=self.reference.evaluate(state.salinity(),state.temperature())
        result['reference_thermal']=(self.mass_area(state)*state.h*ref['h0']).sum()
        result['total']=result['total']+result['reference_thermal']
        return result


def entropy_content(energy,state):
    return state.h*energy.reference.evaluate(state.salinity(),state.temperature())['entropy']


def validate(model,state,energy):
    TemperatureOcean(energy.owner).fields(state)
    return state


class TemperatureEnthalpyRemapper:
    def __init__(self, *, method='plm'):
        if method not in ('pcm', 'plm'):
            raise ValueError('method must be pcm or plm')
        self.method = method

    def _temperature(self,reference,salt,enthalpy,guess):
        return Caloric(reference,salt).inverse(enthalpy,guess,'h0')

    def remap_with_report(self, model, state, target_h, energy):
        physical = validate(model, state, energy)
        if target_h.shape != state.h.shape:
            raise ValueError('target must preserve layer layout')
        domain = model.domain
        if domain is not None:
            target_h = torch.where(domain.wet_cell[:, None], target_h, state.h)
        state.column.validate_thickness(target_h, min_thickness=model.dynamics.min_thickness)
        edge_thickness = energy.base.mechanical.edge_thickness
        partial = state.column.layer_reference is not None
        if not partial:
            _geometry(state.h, target_h)
        remap = remap_active_contents if partial else remap_contents
        changed = (target_h != state.h).any(-1)
        fields = ['temp_h', 'salt_h']
        reference = energy.reference
        enthalpy_h = state.h*reference.evaluate(physical.salinity(), physical.temperature())['h0']
        if torch.equal(target_h, state.h):
            end = state
            if partial:
                wet = edge_thickness(state, state.h) > 0
                if ((~wet) & (state.u_e != 0)).any():
                    end = state.with_tensors(torch.where(wet, state.u_e, 0.), state.h,
                                             state.temp_h, state.salt_h, state.tracer_h)
        else:
            contents = [enthalpy_h[...,None], state.salt_h[...,None]]
            if state.tracer_h is not None:
                contents.append(state.tracer_h)
            mapped = remap(state.h, torch.cat(contents,-1), target_h, method=self.method)
            # Retain untouched columns exactly, including land placeholders.
            original = torch.cat(contents,-1)
            mapped = torch.where(changed[:,None,None], mapped, original)
            old_edge = edge_thickness(state, state.h)
            new_edge = edge_thickness(state, target_h)
            if partial:
                # Only shared velocity levels own momentum. Rezone in cumulative
                # edge mass fraction: the adjacent deep column can move mass
                # across the bottom shared level during a cellwise ALE remap.
                old_edge = domain.apply_layer_edge(old_edge)
                new_edge = domain.apply_layer_edge(new_edge)
                ratio = old_edge.sum(-1, keepdim=True) / nonzero_divisor(new_edge.sum(-1, keepdim=True))
                coordinate = new_edge * ratio
            else:
                coordinate = new_edge
            # A moving surface may leave zero-width bins above the first wet
            # velocity. Compact face bins for ALE independently of cell layers.
            momentum = old_edge * state.u_e
            def has_gap(width):
                return ((width[:, :-1] == 0) & (width[:, 1:] > 0)).any()

            if partial and (has_gap(old_edge) | has_gap(coordinate)):
                src = (old_edge == 0).long().argsort(dim=1, stable=True)
                dst = (coordinate == 0).long().argsort(dim=1, stable=True)
                packed = remap(old_edge.gather(1, src), momentum.gather(1, src),
                               coordinate.gather(1, dst), method=self.method)
                momentum = torch.zeros_like(momentum).scatter(1, dst, packed)
            else:
                momentum = remap(old_edge, momentum, coordinate, method=self.method)
            active = (new_edge != old_edge).any(-1)
            if domain is not None:
                active = active & domain.active_edge
            u = torch.where(active[:,None], momentum/nonzero_divisor(new_edge), state.u_e)
            if partial:
                u = torch.where(new_edge > 0, u, 0.)
            den_h = nonzero_divisor(target_h)
            theta = self._temperature(reference,mapped[...,1]/den_h,mapped[...,0]/den_h,physical.temperature())
            temp_h=torch.where(changed[:,None],target_h*theta,state.temp_h)
            end=state.with_tensors(u,target_h,temp_h,mapped[...,1],
                                  None if state.tracer_h is None else mapped[...,2:])
        after_physical = validate(model, end, energy)
        residuals = {k:(getattr(end,k)-getattr(state,k)).sum(-1) for k in ['h']+fields}
        if state.tracer_h is not None:
            residuals['tracer_h'] = (end.tracer_h-state.tracer_h).sum(-2)
        old_edge, new_edge = edge_thickness(state, state.h), edge_thickness(end, end.h)
        factor = model.dynamics.rho0*model.mesh.dc_edge*model.mesh.dv_edge
        momentum_error = factor*(new_edge*end.u_e-old_edge*state.u_e).sum(-1)
        if domain is not None:
            momentum_error = momentum_error*domain.active_edge
        before, after = energy.terms(state), energy.terms(end)
        final_enthalpy = end.h*reference.evaluate(after_physical.salinity(), after_physical.temperature())['h0']
        enthalpy_residual = (final_enthalpy-enthalpy_h).sum(-1)
        report = EnthalpyRemapReport(residuals, momentum_error,
            {k:after[k]-before[k] for k in before},
            (after_physical.temp_h-physical.temp_h).sum(-1), int(changed.sum()),
            (energy.mass_area(state)*(entropy_content(energy,end)-entropy_content(energy,state))).sum(), enthalpy_residual)
        return end, report


class TemperatureRemapper:
    def __init__(self, *, method='plm'):
        self.remapper=TemperatureEnthalpyRemapper(method=method)

    def remap_with_report(self,model,state,target_h,energy):
        provisional,report=self.remapper.remap_with_report(model,state,target_h,energy)
        before=validate(model,state,energy);after=validate(model,provisional,energy)
        old,_=column_terms(energy,before);mass=energy.mass_area(state);wet=mass[:,0]>0
        base=energy.base;reference=energy.reference;theta0=after.temperature();eps=torch.finfo(theta0.dtype).eps
        depth=after.h.sum(-1);weights=after.h/depth[:,None]
        column_mass=mass[:,0]*depth;safe_mass=torch.where(wet,column_mass,torch.ones_like(column_mass))
        energy_scale=sum(v.abs() for v in old.values()).clamp_min(1)
        entropy_scale=(mass*entropy_content(energy,state).abs()).sum(-1).clamp_min(1)
        energy_tolerance=256*eps*energy_scale
        entropy_tolerance=512*eps*entropy_scale
        partition = getattr(energy.owner, "partition", None)
        # Keep all ranks in the same solve even if one patch has no moving
        # interfaces. A further Newton pass can change already admissible
        # columns by a few ulps and affect later energy-limiter decisions.
        unchanged = provisional is state
        if partition is not None:
            unchanged = not partition.any_rank(not unchanged)
            wet = wet & partition.owned
        if unchanged:
            zero=state.h.sum(-1)*0
            return state,AdaptiveThermalReport(**report.__dict__,column_energy_residual=zero,
                column_entropy_change=zero,temperature_increment=torch.zeros_like(state.h),
                provisional_energy_change=report.energy_change,entropy_constraint_columns=torch.zeros_like(wet),iterations=0)
        node,qweight=base._quadrature(after.h)
        z=base.height(after)[...,None]+after.h[...,None]*(node-.5)
        theta=theta0;ever_active=torch.zeros_like(wet)
        entropy_violated=torch.zeros_like(wet)
        for iteration in range(24):
            physical=after.with_tensors(after.u_e,after.h,after.h*theta,after.salt_h,after.tracer_h)
            terms,_=column_terms(energy,physical)
            # The prognostic variable is h*T. Multiplication/division can move
            # T by an ulp, so test the stored candidate, exactly as the final
            # acceptance check does. Testing the unrounded solver coordinate
            # can falsely accept a column right at the entropy tolerance.
            stored_theta=physical.temperature()
            ref=reference.evaluate(physical.salinity(),stored_theta)
            residual=sum(terms[k]-old[k] for k in old)
            entropy_change=(mass*(after.h*ref['entropy']-entropy_content(energy,state))).sum(-1)
            settled = (residual.abs() <= energy_tolerance) & (entropy_change >= -entropy_tolerance)
            if iteration >= 2 and (settled.all() if partition is None else partition.all_owned(settled)):
                break
            _,pt,_,_=base.parcel_potential(stored_theta[...,None],physical.salinity()[...,None],z)
            g=weights*(ref['h_theta']+(pt*qweight).sum(-1))
            s=weights*ref['entropy_theta']
            # A rounded stored candidate can violate entropy even when the
            # next linearized prediction lies just inside its tolerance.
            # Once that happens, keep the entropy constraint engaged toward
            # zero change instead of repeatedly taking the same ineffective
            # unconstrained step. Final acceptance tolerances are unchanged.
            entropy_violated=entropy_violated|(entropy_change < -entropy_tolerance)
            activation_tolerance=torch.where(entropy_violated,torch.zeros_like(entropy_tolerance),entropy_tolerance)
            step,active=minimum_change_step(theta-theta0,g,s,residual/safe_mass,
                entropy_change/safe_mass,weights,activation_tolerance/safe_mass,
                settled=settled if state.column.layer_reference is not None else None, partition=partition)
            ever_active=ever_active|(active&wet)
            step=torch.where(wet[:,None],step,torch.zeros_like(step))
            # Fraction-to-boundary damping changes the attempted step, never
            # clips a state or substitutes a floor for invalid thermodynamics.
            low=-2.5/reference.to_90+1024*eps;high=40./reference.to_90-1024*eps
            room=torch.where(step>0,high-theta,theta-low)
            ratio=torch.where(step!=0,room/torch.where(step!=0,step.abs(),torch.ones_like(step)),torch.ones_like(step))
            fraction=torch.minimum(torch.ones_like(depth),.9*ratio.amin(-1))
            failed = fraction <= 0
            if (failed.any() if partition is None else partition.any_cells(failed)):
                raise ThermalProjectionInfeasible('thermal projection has no interior-domain step', failed)
            theta=theta+fraction[:,None]*step
        temp_h = torch.where(wet[:,None], after.h*theta, state.temp_h)
        if partition is not None:
            partition.sync("cell", temp_h)
        end=provisional.with_tensors(provisional.u_e,provisional.h,temp_h,provisional.salt_h,provisional.tracer_h)
        final=validate(model,end,energy);final_terms,_=column_terms(energy,final)
        residual=sum(final_terms[k]-old[k] for k in old)
        entropy_change=(mass*(entropy_content(energy,end)-entropy_content(energy,state))).sum(-1)
        infeasible = (residual.abs() > energy_tolerance) | (entropy_change < -entropy_tolerance)
        if partition is not None:
            # Discard residuals computed at an artificial patch boundary.
            residual = torch.where(partition.owned, residual, 0.)
            entropy_change = torch.where(partition.owned, entropy_change, 0.)
            infeasible = infeasible & partition.owned
        if state.column.layer_reference is not None and infeasible.any():
            raise ThermalProjectionInfeasible('partial-cell rezone failed the column energy or entropy check', infeasible)
        if (residual.abs()>energy_tolerance).any():
            ratio=residual.abs()/energy_tolerance;index=int(ratio.argmax())
            raise FloatingPointError('adaptive thermal projection failed column energy residual check '
                f'(column={index}, residual/tolerance={float(ratio[index]):.9g}, iterations={iteration+1})')
        if (entropy_change < -entropy_tolerance).any():
            ratio=entropy_change/entropy_tolerance;index=int(ratio.argmin())
            raise ValueError('adaptive thermal projection decreases column entropy '
                f'(column={index}, change/tolerance={float(ratio[index]):.9g}, iterations={iteration+1})')
        old_h0=reference.evaluate(before.salinity(),before.temperature())['h0']
        new_h0=reference.evaluate(final.salinity(),final.temperature())['h0']
        residuals=dict(report.content_residuals);residuals['entropy_h']=(entropy_content(energy,end)-entropy_content(energy,state)).sum(-1)
        terms0,terms1=energy.terms(state),energy.terms(end)
        result=AdaptiveThermalReport(residuals,report.momentum_residual,
            {k:terms1[k]-terms0[k] for k in terms0},(final.temp_h-before.temp_h).sum(-1),
            report.changed_columns,entropy_change.sum(),(end.h*new_h0-state.h*old_h0).sum(-1),
            residual,entropy_change,theta-theta0,report.energy_change,ever_active,iteration+1)
        return end,result
