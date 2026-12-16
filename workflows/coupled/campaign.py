"""Coupled campaigns with seasonal radiation, explicit device and precision."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import logging
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from workflows.pyam21.setup import example
from workflows.pyam21.dynamics import advance_dynamics, pressure_velocity
from workflows.coupled.grid_io import read_mesh, read_geography
from workflows.coupled.state_io import (
    append_diagnostics, checkpoint, clock_attrs,
    grid_coordinates, read_checkpoint,
)
from workflows.coupled.continuation import (
    archive_previous_output, check_grid, check_state_layout, latest_checkpoint,
    configure_fork, lock_run, read_run_settings, recover_inputs,
)
from workflows.coupled.component_io import apply_initial_conditions, write_initial_conditions
from workflows.coupled.snapshots import snapshot, snapshot_path
from workflows.coupled.surface_output import (SurfaceAverages, sea_surface_temperature,
                                              surface_currents, write_surface_mean)
from workflows.coupled.driver import exchange_step
from workflows.coupled.schedule import ocean_events, event_due
from workflows.coupled.ice_temperature import (
    ThermalIceReceiver,
    ThermalSnowOceanIce,
    ThermalIceState,
)
from workflows.pyam21.resident import DEFAULT_HALO_RINGS
from workflows.pyam21.state import copy_tree
from workflows.coupled.compilation import configure_compilation
from workflows.coupled.energy_trace import EnergyTrace
from workflows.coupled.device import (validate_precision, resolve_device, execution_context,
    runtime_manifest, synchronize, initialization_dtype, mixing_budget_rtol)
from vfs.ice.ocean_ice import OceanIce
from vfs.ice.ridging import CategoryIce, RidgingState
from vfs.ice.snow import SnowState
from vfs.ocean.temperature.roquet import RoquetOcean, RoquetMixing, RoquetHeating
from vfs.ocean.temperature.eddy import GMRedi
from vfs.ocean.temperature.eddy_energy import EddyMixingLength, EddyDissipation
from vfs.ocean.temperature.backscatter import EddyBackscatter
from vfs.ocean.temperature.shelf_momentum import install_opening_momentum, wet_ocean_peak
from vfs.land import LandState
from vfs.ocean.domain import OceanDomain
from vfs.ocean.stratified.remap import ThermalProjectionInfeasible
from workflows.coupled.coast import CoastalReceiver
from vfs.ocean import OceanColumn

DAY = 86400
VAPOR_SUMS = ("vapor_correction_events", "vapor_correction_kg_m2",
              "interface_vapor_correction_events", "interface_vapor_correction_kg_m2")
VAPOR_PEAKS = ("vapor_correction_proxy_residual_J_m2",)
REDI_ENERGY_SUMS = (
    "redi_energy_limiting_passes", "redi_energy_limited_rows", "redi_energy_blocked_rows",
)
REDI_ENERGY_PEAKS = ("redi_energy_deficit_max_J_kg",)
LIMITER_SUMS = ("ocean_carrier_subdivisions", "gm_blocked_interfaces", "tke_limited_interfaces", "tke_deferred_columns",
                "ice_sublimation_limited_tiles", "ice_sublimation_withheld_kg_m2")
OCEAN_BOUNDARY_SUMS = (
    "ocean_bottom_drag_tke_J_m2", "ocean_open_water_shortwave_J_m2",
    "ocean_subsurface_shortwave_J_m2", "ocean_seabed_shortwave_J_m2",
)
OCEAN_SUMS = (
    *LIMITER_SUMS,
    *OCEAN_BOUNDARY_SUMS,
    "gmredi_steps",
    "gm_limiting_passes",
    "gm_limited_interfaces",
    "redi_limited_fluxes",
    *REDI_ENERGY_SUMS,
    "eddy_decay_steps",
    "ale_steps",
    "ale_changed_columns",
    "ale_deferred_columns",
    "gm_exchange_J_m2",
    "redi_exchange_J_m2",
    "eddy_dissipation_J_m2",
    "ale_energy_change_J_m2",
)
OCEAN_PEAKS = (
    "gm_outflow_fraction",
    "redi_step_number",
    *REDI_ENERGY_PEAKS,
    "gmredi_local_residual_J_m2",
    "eddy_decay_local_residual_J_m2",
    "ale_column_residual_J_m2",
)


@dataclass(frozen=True)
class CampaignConfig:
    days: int = 365
    start_year: int = 2001  # non-leap year on upstream Julian calendar
    cells: int = 256
    atmosphere_levels: int = 24
    atmosphere_top_pa: float = 1000.0
    ocean_levels: int = 12
    ocean_depth_m: float = 1000.0
    top_layer_m: float = 20.0
    lloyd_iterations: int = 10
    physics_dt: int = 1200
    atmosphere_dt: int = 240
    ocean_dt: int = 1200
    ocean_dynamics_integrator: str = "ssprk3"
    barotropic_dt: int | None = None
    mixing_dt: int | None = None  # None = every ocean dynamics step
    mesoscale_dt: int | None = None  # None = every ocean dynamics step
    ale_dt: int | None = None  # None = every physics exchange
    radiation_dt: int = 3600
    solar_constant: float = 1361.0
    obliquity_degrees: float = 23.44
    eccentricity: float = 0.01671
    ice_temperature_K: float = 265.0
    mixing_length_m: float = 2.0
    mixing_substeps: int = 10
    gm_redi: bool = True
    gm_energy_scheme: str = "midpoint"
    gm_length_m: float = 10000.0
    gm_efficiency: float = 0.1
    gm_kinetic_fraction: float = 0.5
    redi_diffusivity_m2_s: float = 100.0
    ocean_ct_limiter: str = "donor_entropy"
    shelf_redi: bool = False
    partial_cell_layers: bool = False
    matched_shelf_momentum: bool = False
    redi_positive_transport: bool = True
    eddy_initial_energy_J_kg: float = 0.1
    eddy_substeps: int = 10
    eddy_dissipation: bool = True
    eddy_decay_days: float = 30.0
    backscatter: bool = True
    backscatter_viscosity_m2_s: float = 10000.0
    backscatter_days: float = 1.0
    backscatter_fraction: float = 0.25
    biharmonic_viscosity_m4_s: float = 1e13
    ale_remap: bool = True
    threads: int = 1
    compile: bool = False
    resident_coupled: bool = False
    coupled_workers: int = 2
    resident_atmosphere: bool = False
    continuity_halo: bool = False
    fixed_mesh_transport: bool = False
    device: str = "cpu"
    dtype: str = "float64"
    diagnostic_hours: int = 6
    restart_days: int = 5
    overlap_dynamics: bool = False
    atmosphere_dynamics_integrator: str = "ssprk3"
    ice_ocean_drag: str = "midpoint"
    average_hours: float = 6
    atmosphere_vertical_momentum: str = "centered"
    atmosphere_vertical_entropy: str = "centered"
    column_remap: str = "minimum_norm"
    atmosphere_turbulence: str = "am2"
    halo: int = DEFAULT_HALO_RINGS
    ice_stress_substeps: int = 0
    ocean_dynamic_convection: bool = False
    ocean_convective_length_cap_m: float = 20.0
    ocean_bottom_drag_coefficient: float = 0.0
    ocean_penetrating_shortwave: bool = False
    ocean_shortwave_fast_fraction: float = 0.6
    ocean_shortwave_fast_length_m: float = 0.5
    ocean_shortwave_slow_length_m: float = 20.0

    def validate(self):
        validate_precision(self.device, self.dtype)
        for key in (
            "days",
            "start_year",
            "cells",
            "atmosphere_levels",
            "ocean_levels",
            "physics_dt",
            "atmosphere_dt",
            "ocean_dt",
            "radiation_dt",
            "mixing_substeps",
            "eddy_substeps",
            "threads",
            "diagnostic_hours",
            "restart_days",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in (
            "gm_redi",
            "ocean_dynamic_convection",
            "ocean_penetrating_shortwave",
            "redi_positive_transport",
            "shelf_redi",
            "partial_cell_layers",
            "matched_shelf_momentum",
            "eddy_dissipation",
            "backscatter",
            "ale_remap",
            "compile",
            "resident_atmosphere",
            "resident_coupled",
            "continuity_halo",
            "fixed_mesh_transport",
            "overlap_dynamics",
        ):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a YAML boolean (true/false)")
        if (type(self.average_hours) not in (int, float) or not math.isfinite(self.average_hours)
                or self.average_hours < 0 or not float(self.average_hours * 3600).is_integer()):
            raise ValueError("average_hours must express a nonnegative whole number of seconds")
        if self.ocean_ct_limiter not in ("ordinary_fct", "donor_entropy"):
            raise ValueError("unknown ocean_ct_limiter")
        if self.ocean_ct_limiter == "ordinary_fct" and not self.shelf_redi:
            raise ValueError("ordinary_fct requires the split-face shelf ocean")
        if self.matched_shelf_momentum and not (self.shelf_redi and self.partial_cell_layers):
            raise ValueError("matched_shelf_momentum requires partial_cell_layers and shelf_redi")
        if type(self.coupled_workers) is not int or self.coupled_workers not in (2, 4, 8):
            raise ValueError("coupled_workers must be 2, 4, or 8")
        if type(self.ice_stress_substeps) is not int or self.ice_stress_substeps < 0:
            raise ValueError("ice_stress_substeps must be a nonnegative integer")
        if self.ice_stress_substeps and self.ice_ocean_drag != "native_edge":
            raise ValueError("ice_stress_substeps requires native_edge drag")
        if type(self.halo) is not int or self.halo < 2:
            raise ValueError("halo must be an integer of at least 2 cell rings")
        if self.resident_coupled:
            if self.dtype != "float64":
                raise ValueError("resident_coupled requires float64 native geometry")
            if torch.device(self.device).type != "cpu" or self.threads < self.coupled_workers or self.threads % self.coupled_workers:
                raise ValueError("resident_coupled requires a total CPU thread count divisible by coupled_workers")
            if self.resident_atmosphere or self.continuity_halo or self.overlap_dynamics:
                raise ValueError("resident_coupled manages its own dynamics scheduling")
            if self.ale_remap and not self.partial_cell_layers:
                raise ValueError("resident ALE requires the coordinated partial-cell projection")
            if self.ice_ocean_drag != "native_edge" or (self.gm_redi and not self.shelf_redi):
                raise ValueError("resident_coupled requires native_edge ice drag and shelf GM/Redi when enabled")
        if self.resident_atmosphere and self.continuity_halo:
            raise ValueError("choose one atmospheric halo implementation")
        if self.resident_atmosphere and (torch.device(self.device).type != "cpu" or self.threads < 2):
            raise ValueError("resident atmosphere requires CPU and at least two threads")
        if self.continuity_halo and (torch.device(self.device).type != "cpu" or self.threads < 2):
            raise ValueError("continuity_halo requires CPU and at least two threads")
        if self.fixed_mesh_transport and (not self.compile or torch.device(self.device).type != "cpu"):
            raise ValueError("fixed_mesh_transport requires compile on CPU")
        if self.overlap_dynamics and torch.device(self.device).type != "cpu":
            raise ValueError("overlap_dynamics requires CPU components")
        if self.start_year % 4 == 0:
            raise ValueError("campaign requires a non-leap start year")
        if self.cells < 16 or self.atmosphere_levels < 4 or self.ocean_levels < 2:
            raise ValueError("insufficient cells or levels")
        if type(self.lloyd_iterations) is not int or self.lloyd_iterations < 0:
            raise ValueError("lloyd_iterations must be a nonnegative integer")
        cap = self.ocean_convective_length_cap_m
        for key in ("ocean_bottom_drag_coefficient", "ocean_shortwave_fast_fraction",
                    "ocean_shortwave_fast_length_m", "ocean_shortwave_slow_length_m"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.ocean_shortwave_fast_fraction > 1:
            raise ValueError("ocean_shortwave_fast_fraction must lie in [0,1]")
        if min(self.ocean_shortwave_fast_length_m, self.ocean_shortwave_slow_length_m) <= 0:
            raise ValueError("ocean shortwave attenuation lengths must be positive")
        if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0:
            raise ValueError("ocean_convective_length_cap_m must be finite and positive")
        for key in (
            "atmosphere_top_pa",
            "ocean_depth_m",
            "top_layer_m",
            "solar_constant",
            "mixing_length_m",
            "ice_temperature_K",
            "gm_length_m",
            "gm_efficiency",
            "gm_kinetic_fraction",
            "eddy_decay_days",
            "backscatter_days",
        ):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {key}")
        for key in (
            "redi_diffusivity_m2_s",
            "eddy_initial_energy_J_kg",
            "backscatter_viscosity_m2_s",
            "backscatter_fraction",
            "biharmonic_viscosity_m4_s",
        ):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.ice_ocean_drag not in ("midpoint", "native_edge"):
            raise ValueError("ice_ocean_drag must be midpoint or native_edge")
        if self.gm_energy_scheme not in GMRedi.energy_schemes:
            raise ValueError("unknown gm_energy_scheme")
        if self.atmosphere_vertical_momentum not in ("centered", "upwind"):
            raise ValueError("atmosphere_vertical_momentum must be centered or upwind")
        if self.atmosphere_vertical_entropy not in ("centered", "upwind", "local_upwind"):
            raise ValueError("atmosphere_vertical_entropy must be centered, upwind or local_upwind")
        if self.atmosphere_turbulence not in ("am2", "tke"):
            raise ValueError("atmosphere_turbulence must be am2 or tke")
        if self.atmosphere_turbulence == "tke" and self.dtype != "float64":
            raise ValueError("atmospheric TKE requires float64 execution")
        if self.column_remap not in ("minimum_norm", "smooth"):
            raise ValueError("column_remap must be minimum_norm or smooth")
        if self.atmosphere_dynamics_integrator not in ("ssprk3", "ssprk43"):
            raise ValueError("atmosphere_dynamics_integrator must be ssprk3 or ssprk43")
        if self.ocean_dynamics_integrator not in ("ssprk3", "ssprk43", "split_explicit"):
            raise ValueError("unknown ocean_dynamics_integrator")
        if self.ocean_dynamics_integrator == "split_explicit":
            if type(self.barotropic_dt) is not int or self.barotropic_dt <= 0:
                raise ValueError("split_explicit requires positive integer barotropic_dt")
            if not self.matched_shelf_momentum:
                raise ValueError("split_explicit requires matched shelf momentum")
        elif self.barotropic_dt is not None:
            raise ValueError("barotropic_dt requires split_explicit ocean dynamics")
        if self.gm_kinetic_fraction > 1 or self.backscatter_fraction > 1:
            raise ValueError("eddy kinetic and backscatter fractions must be <= 1")
        if (
            self.backscatter
            and self.ocean_dt * self.backscatter_fraction > self.backscatter_days * DAY
        ):
            raise ValueError("backscatter requires ocean_dt*fraction <= timescale")
        if (
            not 0.0 < self.atmosphere_top_pa < 100000.0
            or self.ocean_depth_m <= self.top_layer_m
            or not 0 < self.ice_temperature_K <= 273.15
        ):
            raise ValueError("invalid depth or ice temperature")
        if not 0 <= self.obliquity_degrees < 90 or not 0 <= self.eccentricity < 1:
            raise ValueError("invalid orbital parameters")
        if any(
            interval % self.physics_dt
            for interval in (
                6 * 3600,
                DAY,
                self.radiation_dt,
                self.diagnostic_hours * 3600,
                self.restart_days * DAY,
            )
        ):
            raise ValueError("physics_dt must divide radiation and output cadences")
        if self.physics_dt % self.atmosphere_dt or self.physics_dt % self.ocean_dt:
            raise ValueError("component timesteps must divide physics_dt")
        mixing_dt = self.ocean_dt if self.mixing_dt is None else self.mixing_dt
        mesoscale_dt = self.ocean_dt if self.mesoscale_dt is None else self.mesoscale_dt
        # Fail closed for unsupported, non-commensurate closure schedules.
        # Every closure interval completes before the next coupled checkpoint.
        if self.physics_dt % mixing_dt or self.physics_dt % mesoscale_dt:
            raise ValueError("mixing_dt and mesoscale_dt must divide physics_dt")
        tuple(ocean_events(self.physics_dt, self.ocean_dt, mixing_dt, mesoscale_dt))
        ale_dt = self.physics_dt if self.ale_dt is None else self.ale_dt
        if (type(ale_dt) is not int or ale_dt < self.physics_dt
                or ale_dt % self.physics_dt):
            raise ValueError("ale_dt must be a positive multiple of physics_dt")
        return self


def snapshot_times(days=365):
    """Six-hourly through day 14, then daily through the configured horizon."""
    end = days * DAY
    early = list(range(0, min(14 * DAY, end) + 1, 6 * 3600))
    return early + list(range(15 * DAY, end + 1, DAY))


def _load_config(path):
    """Separate one-time fork instructions from persistent model settings."""
    text = path.read_text()
    settings = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(settings, dict):
        raise ValueError("configuration must be a YAML/JSON dictionary")
    settings.pop("_run", None)
    if "fork" in settings and not isinstance(settings["fork"], dict):
        raise ValueError("fork must be a dictionary")
    fork = settings.pop("fork", None)
    return settings, fork


def read_config(path):
    """Load model options without starting a fork (e.g. for a profiler)."""
    return _load_config(path)[0]


def rest_thickness(config):
    """Shared initial/ALE layer distribution, with a nominal fixed top depth."""
    tail = torch.logspace(0, 1, config.ocean_levels - 1, dtype=torch.float64)
    return torch.cat(
        (
            torch.tensor([config.top_layer_m], dtype=torch.float64),
            tail / tail.sum() * (config.ocean_depth_m - config.top_layer_m),
        )
    )


def gm_redi_operator(config):
    factory = GMRedi
    options = {}
    if config.shelf_redi:
        from vfs.ocean.temperature.shelf_redi import ShelfGMRedi
        factory = ShelfGMRedi
        options["nominal"] = rest_thickness(config)
    return factory(
        **options,
        kappa_redi=config.redi_diffusivity_m2_s,
        positive_redi=config.redi_positive_transport,
        fund_redi=True,
        gm_energy_scheme=config.gm_energy_scheme,
        energy_closure=EddyMixingLength(
            config.gm_length_m, config.gm_efficiency, config.gm_kinetic_fraction
        ),
    )


def mesoscale_step(receiver, sea, dt, config, *, on_event=None):
    """Explicit GM/Redi then eddy decay; both exchange energy internally.

    Fixed-h tracer changes do not alter ice loading/KE or its cold content.
    Operators own parameters only: all prognostic energy is in the restart state.
    """
    model = receiver.H.model
    area = sea.coupled.ocean.ocean.mesh.cell_area
    report = dict.fromkeys(OCEAN_SUMS + OCEAN_PEAKS, 0.0)
    ocean = sea.coupled.ocean
    partition = getattr(receiver, "partition", None)
    owned = partition.owned if partition else slice(None)
    area_total = area[owned].sum()
    if config.gm_redi:
        eddy = gm_redi_operator(config)
        for substep in range(config.eddy_substeps):
            if partition:
                partition.sync_ocean(ocean)
            ocean, r = eddy.apply(model, ocean, dt / config.eddy_substeps)
            if on_event is not None:
                on_event("gmredi", ocean, {"substep": substep + 1, "substeps": config.eddy_substeps})
            report["gmredi_steps"] += 1
            report["gm_limiting_passes"] += r.gm_limiting_passes
            report["gm_limited_interfaces"] += r.gm_limited_interfaces
            report["gm_blocked_interfaces"] += r.gm_blocked_interfaces
            report["redi_limited_fluxes"] += r.redi_limited_fluxes
            report["redi_energy_limiting_passes"] += r.redi_energy_limiting_passes
            report["redi_energy_limited_rows"] += r.redi_energy_limited_rows
            report["redi_energy_blocked_rows"] += r.redi_energy_blocked_rows
            report["redi_energy_deficit_max_J_kg"] = max(
                report["redi_energy_deficit_max_J_kg"], r.redi_energy_deficit_max_J_kg
            )
            report["gm_exchange_J_m2"] += float(r.gm_reservoir_exchange / area_total)
            report["redi_exchange_J_m2"] += float(
                r.redi_reservoir_exchange / area_total
            )
            report["gm_outflow_fraction"] = max(
                report["gm_outflow_fraction"], float(r.gm_outflow_fraction[owned].max())
            )
            report["redi_step_number"] = max(
                report["redi_step_number"], float(r.redi_step_number[owned].max())
            )
            for residual in (r.gm_local_energy_residual, r.redi_local_energy_residual):
                report["gmredi_local_residual_J_m2"] = max(
                    report["gmredi_local_residual_J_m2"],
                    float((residual / area[:, None])[owned].abs().max()),
                )
    if config.eddy_dissipation:
        ocean, r = EddyDissipation(config.eddy_decay_days * DAY).apply(model, ocean, dt)
        if on_event is not None:
            on_event("eddy_dissipation", ocean, {})
        report["eddy_decay_steps"] = 1
        report["eddy_dissipation_J_m2"] = float(r.dissipated_energy / area_total)
        report["eddy_decay_local_residual_J_m2"] = float(
            (r.local_energy_residual / area[:, None])[owned].abs().max()
        )
    return replace(sea, coupled=replace(sea.coupled, ocean=ocean)), report


def ale_step(receiver, sea, config):
    """Post-exchange adaptive thermal ALE, retaining the current water depth.

    Returning to the initial stretched fractions does not restore water mass.
    Ice energy depends on total liquid depth, not its layer partition: the
    existing ocean column-energy remapper therefore also closes combined H.
    """
    report = dict.fromkeys(OCEAN_SUMS + OCEAN_PEAKS, 0.0)
    if not config.ale_remap:
        return sea, report
    model = receiver.H.model
    partition = getattr(receiver, "partition", None)
    if partition is not None:
        partition.sync_sea(sea)
    initial = sea.coupled.ocean
    s = initial.ocean
    fractions = rest_thickness(config).to(s.h)
    fractions = fractions / fractions.sum()
    if s.column.layer_reference is not None:
        reference = s.column.layer_reference
        fractions = reference / reference.sum(-1, keepdim=True)
    target = s.h.sum(-1, keepdim=True) * fractions
    if s.column.active_layers is None:
        ocean, r = model.remap_with_report(initial, target)
    elif partition is not None:
        (ocean, r), deferred = partition.remap(model, initial, target)
        report["ale_deferred_columns"] = int(deferred.sum())
    else:
        domain = model.ocean.domain
        left, right = s.mesh.cellsOnEdge[domain.active_edge].T
        # ALE is optional motion of the computational interfaces. A nearly
        # homogeneous shelf can lack two independent thermal directions for
        # simultaneously conserving H and maintaining its entropy. Keep that
        # column and the other ends of its velocity faces at their current
        # geometry, then retry the remaining target from the original state.
        requested = domain.wet_cell & (target != s.h).any(-1)
        deferred = torch.zeros_like(requested)
        while True:
            try:
                ocean, r = model.remap_with_report(initial, torch.where(deferred[:, None], s.h, target))
                break
            except ThermalProjectionInfeasible as exc:
                touching = exc.columns[left] | exc.columns[right]
                hold = exc.columns.clone()
                hold[left[touching]] = True
                hold[right[touching]] = True
                additional = requested & hold & ~deferred
                if not additional.any():
                    raise
                deferred |= additional
        report["ale_deferred_columns"] = int(deferred.sum())
    report["ale_steps"] = 1
    if partition is None:
        report["ale_changed_columns"] = r.changed_columns
        # Keep remap error visible in the numerical ledger, never external forcing.
        report["ale_energy_change_J_m2"] = float(
            (model.total_energy(ocean) - model.total_energy(initial))
            / s.mesh.cell_area.sum()
        )
        report["ale_column_residual_J_m2"] = float(
            (r.column_energy_residual / s.mesh.cell_area).abs().max()
        )
    else:
        owned = partition.owned
        report["ale_changed_columns"] = int((ocean.ocean.h[owned] != s.h[owned]).any(-1).sum())
        # The remapper already provides its column-local resolved Hamiltonian
        # change. Add the two prognostic reservoirs on the same owned columns.
        mass = model.hamiltonian.mass_area(s)
        storage = mass * ((ocean.tke_h - initial.tke_h) + (ocean.eddy_h - initial.eddy_h))
        area = s.mesh.cell_area[owned]
        report["ale_energy_change_J_m2"] = float((r.column_energy_residual + storage.sum(-1))[owned].sum() / area.sum())
        report["ale_column_residual_J_m2"] = float((r.column_energy_residual[owned] / area).abs().max())
    return replace(sea, coupled=replace(sea.coupled, ocean=ocean)), report


def accumulate_ocean(report, addition):
    for key in OCEAN_SUMS:
        report[key] += addition[key]
    for key in OCEAN_PEAKS:
        report[key] = max(report[key], addition[key])
    for key in ("runoff_kg_m2", "runoff_gravity_heat_J_m2"):
        if key in addition:
            report[key] = report.get(key, 0.) + addition[key]


def load_mesh(config, path):
    """Load saved unit-sphere generators, without additional relaxation.

    The mesh identity follows the ordered generators across lossless conversion.
    """
    if path is None:
        return config, None, dict(kind="generated", cells=config.cells)
    xyz, mesh_sha256 = read_mesh(path)
    effective = replace(config, cells=len(xyz), lloyd_iterations=0).validate()
    metadata = dict(
        kind="saved_generators",
        cells=len(xyz),
        path=str(Path(path).resolve()),
        sha256=mesh_sha256,
        bytes=Path(path).stat().st_size,
        additional_lloyd_iterations=0,
    )
    return effective, xyz, metadata


def island_height(mesh):
    radius = ((mesh.cell_xyz[:, 0] - 0.65) / 0.35).clamp_min(0.)
    return 1000. * radius.square()


def load_geography(path, *, mesh_sha256=None, xyz=None):
    if path is None:
        return None
    fields = read_geography(path, mesh_sha256=mesh_sha256, xyz=xyz)
    if mesh_sha256 is None and json.loads(str(fields.get("metadata", "{}"))).get("mesh_sha256") is not None:
        raise ValueError("geography mesh_sha256 requires the matching saved mesh")
    return {k: fields[k] for k in ("land", "height_m", "depth_m")}


def build_water(config, mesh, domain):
    """Construct the ocean, ice and snow operators and their native state template."""
    device, dtype = mesh.cell_area.device, mesh.cell_area.dtype
    column_options = dict(total_depth=config.ocean_depth_m)
    if domain is not None:
        depths = domain.depth[:, 0]
        column_options = dict(total_depth=depths, rest_thickness=rest_thickness(config),
                              partial_cells=config.partial_cell_layers)
    with initialization_dtype(torch.float64):
        column = OceanColumn(
            config.ocean_levels, gravity=9.8, **column_options
        ).to(device=device, dtype=dtype)
    model = RoquetOcean(
        mesh,
        column,
        domain=domain,
        closure=RoquetMixing(config.mixing_length_m, substeps=config.mixing_substeps,
                            dynamic_convection=config.ocean_dynamic_convection,
                            convective_length_cap_m=config.ocean_convective_length_cap_m,
                            budget_rtol=mixing_budget_rtol(dtype)),
        backscatter=(
            EddyBackscatter(
                config.backscatter_viscosity_m2_s,
                config.backscatter_days * DAY,
                config.backscatter_fraction,
                config.biharmonic_viscosity_m4_s,
            )
            if config.backscatter
            else None
        ),
    )
    if config.shelf_redi:
        from vfs.ocean.temperature.shelf_transport import ShelfTemperatureOcean
        model.dynamics = ShelfTemperatureOcean(model.ocean, ct_limiter=config.ocean_ct_limiter)
        if config.matched_shelf_momentum:
            install_opening_momentum(model)
    dz = rest_thickness(config).to(mesh.cell_area)
    h = dz[None].expand(mesh.nCells, -1).clone()
    if config.partial_cell_layers:
        h = column.layer_reference.clone()
    elif domain is not None:
        h = (h / dz.sum()) * depths[:, None]
    z = h.cumsum(-1) - h / 2
    sinlat = mesh.cell_xyz[:, 2]
    sst = (28 - 37 * sinlat.square()).clamp_min(-0.054 * 34.0)
    deep = torch.minimum(sst, torch.full_like(sst, 2.0))
    ct = deep[:, None] + (sst - deep)[:, None] * torch.exp(-(z - z[:, :1]) / 250.0)
    ocean = model.state(
        u_e=h.new_zeros(mesh.nEdges, config.ocean_levels),
        h=h,
        conservative_temperature=ct,
        absolute_salinity=torch.full_like(h, 34.0),
        tracer=torch.ones_like(h)[..., None],
        tke=1e-4 if domain is None else 1e-4 * domain.wet_cell[:, None],
        eddy_energy=config.eddy_initial_energy_J_kg,
    )
    # Smooth polar ice cap, with no prescribed velocity or ongoing restoring.
    cover = ((sinlat.abs() - 0.90) / 0.08).clamp(0, 0.7)
    if domain is not None:
        cover = domain.apply_cell(cover)
    area = cover[:, None] * cover.new_tensor([0.8, 0.2])
    ice = CategoryIce(
        area, area * area.new_tensor([0.3, 1.0]), area.new_zeros(mesh.nEdges, 1)
    )
    owner = ThermalSnowOceanIce(OceanIce(
        model, drag_scheme=config.ice_ocean_drag,
        bottom_drag_coefficient=config.ocean_bottom_drag_coefficient,
    ))
    bare = SnowState(RidgingState(ocean, ice), torch.zeros_like(area))
    sea = owner.initialize(bare, config.ice_temperature_K)
    return owner, sea


def build(
    config, source, radiation_data, *, smoke_no_radiation=False, generator_xyz=None, geography=None, island=False,
    mesh=None, ocean_mesh=None,
):
    config.validate()
    if ocean_mesh is not None:
        from vfs.geometry.exchange_grid import ExchangeGrid
        if (config.device != "cpu" or config.dtype != "float64" or config.compile
                or config.resident_atmosphere or config.continuity_halo):
            raise ValueError("two-grid exchange requires eager CPU float64 with a serial atmosphere")
    device = resolve_device(config.device)
    dtype = validate_precision(device, config.dtype)
    if radiation_data is None and not smoke_no_radiation:
        raise ValueError(
            "--radiation-data /path/to/sea_esf is required for the seasonal campaign"
        )
    nml = dict(
        astronomy_nml=dict(
            obliq=config.obliquity_degrees,
            ecc=config.eccentricity,
            period=365 * DAY,
            year_ae=config.start_year,
            month_ae=9,
            day_ae=23,
            hour_ae=0,
            minute_ae=0,
            second_ae=0,
        ),
        radiation_driver_nml=dict(
            solar_constant=config.solar_constant,
            solar_dataset_entry=[1, 1, 1, 0, 0, 0],
            time_varying_solar_constant=False,
            zenith_spec="diurnally_varying",
        ),
    )
    if config.partial_cell_layers and not config.shelf_redi:
        raise ValueError("partial_cell_layers requires shelf_redi")
    if config.shelf_redi and (not config.gm_redi or (geography is None and not island and ocean_mesh is None)):
        raise ValueError('shelf_redi requires GM/Redi and coastal geography or an island')
    if island and geography is not None:
        raise ValueError("choose either island or supplied geography")
    height = None
    if island:
        # Generate terrain after any mesh relaxation.
        height = island_height
    elif geography is not None:
        mask, height, depth = (np.asarray(geography[k]) for k in ("land", "height_m", "depth_m"))
        count = config.cells if ocean_mesh is None else ocean_mesh.nCells
        if (mask.dtype != np.bool_ or any(v.shape != (count,) for v in (mask, height, depth))
                or not mask.any() or mask.all() or not np.isfinite(height).all() or not np.isfinite(depth).all()
                or (height[~mask] != 0).any() or (height[mask] < 0).any() or (depth[~mask] <= 0).any()):
            raise ValueError("invalid coastal geometry: use mesh-ordered land mask, nonnegative terrain and positive wet depths")
    grid = None
    surface_height = None
    if ocean_mesh is not None and height is not None:
        # Land, outlets and shelf geometry live on the surface mesh. Air
        # columns see the integral of terrain over their actual footprints.
        if mesh is None:
            from vfs import VoronoiMesh
            with initialization_dtype(torch.float64):
                mesh = VoronoiMesh(config.cells, generator_xyz=generator_xyz,
                                   lloyd_iters=config.lloyd_iterations, rotation_scheme="compatible")
        grid = ExchangeGrid(mesh, ocean_mesh)
        surface_height = island_height(ocean_mesh) if island else torch.as_tensor(height, dtype=dtype)
        height = grid.air_mean(surface_height[grid.j])
    adapter, air = example(
        source,
        cells=config.cells,
        levels=config.atmosphere_levels,
        top_pressure_pa=config.atmosphere_top_pa,
        vertical_momentum=config.atmosphere_vertical_momentum,
        vertical_entropy=config.atmosphere_vertical_entropy,
        column_remap=config.column_remap,
        turbulence=config.atmosphere_turbulence,
        aquaplanet=True,
        radiation_data=radiation_data,
        radiation_step=config.radiation_dt,
        start=(config.start_year, 1, 1, 0, 0, 0),
        namelist_overrides=nml,
        surface_height_m=height,
        device=device,
        dtype=dtype,
        mesh=mesh,
        mesh_options=dict(
            lloyd_iters=config.lloyd_iterations,
            generator_xyz=generator_xyz,
            rotation_scheme="compatible",
            verbose=False,
        ),
    )
    torch.set_num_threads(config.threads)
    mesh = adapter.model.mesh if ocean_mesh is None else ocean_mesh
    domain = None
    if ocean_mesh is not None and config.shelf_redi and height is None:
        # The split-explicit solver uses opening metrics, also for a flat
        # all-wet bed. No fictitious land or catchment is needed.
        depths = torch.full_like(mesh.cell_area, config.ocean_depth_m)
        domain = OceanDomain.global_ocean(mesh, depth=depths)
    elif height is not None:
        if island:
            land = (adapter.model.column.phi_s if surface_height is None else surface_height) > 0
        else:
            land = torch.as_tensor(mask, device=device)
        depths = torch.full_like(mesh.cell_area, config.ocean_depth_m)
        if not island:
            depths[~land] = torch.as_tensor(depth[~mask], dtype=dtype, device=device)
        domain = OceanDomain(mesh, ~land, depth=depths).to(device=device, dtype=dtype)
    owner, sea = build_water(config, mesh, domain)
    adapter.campaign_ocean_thickness = rest_thickness(config).to(mesh.cell_area)
    receiver = ThermalIceReceiver(owner)
    if height is not None:
        receiver = CoastalReceiver(owner, adapter, land, height_m=surface_height)
        air_mask = land
        temperature = air.surface["t_surf"]
        if grid is not None:
            # Only column physics requiring a boolean uses majority cover.
            # Surface exchange always uses the individual link masks.
            receiver.air_land_fraction = grid.air_mean(land[grid.j].to(dtype)).clamp(0., 1.)
            air_mask = receiver.air_land_fraction >= 0.5
            temperature = grid.surface_mean(temperature[grid.i]) / grid.surface_mean(torch.ones_like(grid.area))
        air = replace(air, surface={**air.surface, "land": air_mask})
        soil = receiver.land_surface.column.initialize(temperature[land])
        sea = replace(sea, land=soil)
        digest = hashlib.sha256()
        for field in (land, depths):
            digest.update(field.detach().cpu().numpy().tobytes())
        if surface_height is not None:
            digest.update(surface_height.numpy().tobytes())
        adapter.geography_hash = digest.hexdigest()
    if ocean_mesh is not None:
        receiver.exchange_grid = grid = grid or ExchangeGrid(adapter.model.mesh, ocean_mesh)
        digest = hashlib.sha256()
        for field in (ocean_mesh.cell_xyz, ocean_mesh.cellsOnEdge, ocean_mesh.cell_area,
                      grid.i, grid.j, grid.area):
            digest.update(field.detach().numpy().tobytes())
        adapter.exchange_hash = digest.hexdigest()
    receiver.ice_stress_substeps = config.ice_stress_substeps
    if config.ocean_penetrating_shortwave:
        receiver.penetrating_shortwave = RoquetHeating(
            config.ocean_shortwave_fast_fraction,
            (config.ocean_shortwave_fast_length_m, config.ocean_shortwave_slow_length_m),
            bottom="absorb",
        )
    # Equilibrate the liquidus and latent/sensible storage without external heat.
    sea, _, _ = owner.phase_step(sea, 1, torch.zeros_like(sea.snow_mass[:, :1]))
    configure_compilation(adapter, receiver, enabled=config.compile,
                          fixed_mesh_transport=config.fixed_mesh_transport)
    if config.resident_atmosphere:
        from workflows.pyam21.resident import ResidentAtmosphere
        adapter.resident_atmosphere = ResidentAtmosphere(adapter.model, config.threads, config.compile)
    if config.continuity_halo:
        from vfs.atmosphere.continuity_halo import ContinuityHalo
        adapter.model.dynamics.kernel.continuity_halo = ContinuityHalo(
            mesh, config.atmosphere_levels, config.threads, compiled=config.compile)
    return adapter, air, receiver, sea


def _advance_air(adapter, air, receiver, sea, dt, config, trace):
    evolved = air
    for elapsed in range(0, dt, config.atmosphere_dt):
        evolved = advance_dynamics(
            adapter, evolved, min(config.atmosphere_dt, dt - elapsed),
            integrator=config.atmosphere_dynamics_integrator,
        )
        if trace is not None:
            trace.observe("atmosphere_dynamics", adapter, evolved, receiver, sea,
                          details={"substep_seconds": min(config.atmosphere_dt, dt - elapsed)})
    return evolved


def _advance_water(adapter, evolved, receiver, sea, dt, config, trace):
    water = sea
    external = 0.0
    ocean_report = dict.fromkeys(OCEAN_SUMS + OCEAN_PEAKS, 0.0)
    A = sea.coupled.ocean.ocean.mesh.cell_area
    mix_dt = config.ocean_dt if config.mixing_dt is None else config.mixing_dt
    meso_dt = config.ocean_dt if config.mesoscale_dt is None else config.mesoscale_dt
    mixing_reports = []
    for event in ocean_events(dt, config.ocean_dt, mix_dt, meso_dt):
        step_dt = event.dynamics_dt
        ocean_callback = None
        if trace is not None and trace.ocean_stages:
            def ocean_callback(stage, intermediate, external_energy):
                trace.observe(stage, adapter, evolved, receiver, intermediate,
                              external=float(external_energy / A.sum()),
                              details={"substep_seconds": step_dt})
        # Preserve the historical within-step mixing placement when the
        # mixing cadence equals ocean_dt. A slower mixing cadence deliberately
        # uses operator splitting after the completed ocean/ice update.
        inline_mixing = mix_dt == config.ocean_dt
        water, r = receiver.snow.step(
            water, step_dt, stage_callback=ocean_callback,
            dynamics_integrator=config.ocean_dynamics_integrator, barotropic_dt=config.barotropic_dt,
            apply_drag=not config.ice_stress_substeps, apply_mixing=inline_mixing, retry_carrier=True,
        )
        ocean_report["ocean_carrier_subdivisions"] += r.carrier_subdivisions
        if r.bottom_drag_gain is not None:
            part = getattr(receiver, "partition", None)
            owned = part.owned if part is not None else slice(None)
            ocean_report["ocean_bottom_drag_tke_J_m2"] += float(r.bottom_drag_gain[owned].sum() / A[owned].sum())
        snow_external = float(r.external_energy / A.sum())
        if getattr(receiver, "partition", None) is not None and snow_external != 0:
            raise ValueError("partitioned snow step received an unaccounted external forcing")
        external += snow_external
        if event.mixing_dt is not None and not inline_mixing:
            water, mixing = receiver.snow.mixing_step_with_report(
                water, event.mixing_dt, stage_callback=ocean_callback
            )
            if mixing is not None:
                mixing_reports.append(mixing.mixing_limiter)
        elif r.mixing_limiter is not None:
            mixing_reports.append(r.mixing_limiter)
        if trace is not None and not trace.ocean_stages:
            trace.observe("ocean_ice_snow_dynamics", adapter, evolved, receiver, water,
                          external=snow_external,
                          details={"substep_seconds": step_dt,
                                   "mixing_elapsed_seconds": event.mixing_dt})
        if event.mesoscale_dt is not None:
            callback = None
            if trace is not None and trace.substeps:
                def callback(stage, ocean, detail):
                    intermediate = replace(water, coupled=replace(water.coupled, ocean=ocean))
                    trace.observe(stage, adapter, evolved, receiver, intermediate,
                                  details=detail)
            water, r = mesoscale_step(
                receiver, water, event.mesoscale_dt, config, on_event=callback
            )
            if trace is not None and not trace.substeps:
                trace.observe("gmredi_and_eddy_dissipation", adapter, evolved, receiver,
                              water, details={"substep_seconds": event.mesoscale_dt})
            accumulate_ocean(ocean_report, r)
    if mixing_reports:
        # Read both accumulated device counters together after the mixing substeps.
        counts = torch.stack([torch.stack((r["limited_interfaces"], r["deferred_columns"]))
                              for r in mixing_reports]).sum(0).tolist()
        ocean_report["tke_limited_interfaces"], ocean_report["tke_deferred_columns"] = counts
    return water, external, ocean_report


def interface_vapor_totals(area, correction):
    cells = correction["indices"][:, 0]
    return dict(interface_vapor_correction_events=cells.numel(),
                interface_vapor_correction_kg_m2=float((area[cells] * correction["vapor_added_kg_m2"]).sum() / area.sum()))


def advance(adapter, air, receiver, sea, dt, config, *, trace=None, surface_amounts=None,
            exchange_fields=None, ocean_workers=None):
    """Join the independent dynamics advances before the atomic surface exchange."""
    if config.resident_coupled and hasattr(receiver, "exchange_grid") and ocean_workers is None:
        raise ValueError("two-grid resident_coupled requires an active ocean worker group")
    if trace is not None:
        trace.begin(adapter, air, receiver, sea)
    # Energy traces observe a serial sequence of whole coupled states. Keep
    # autograd and autocast calls on their calling thread as well.
    overlap = (config.overlap_dynamics and trace is None and not torch.is_grad_enabled()
               and not torch.is_autocast_enabled("cpu"))
    if ocean_workers is not None:
        if trace is not None or torch.is_grad_enabled() or torch.is_autocast_enabled("cpu"):
            raise ValueError("ocean workers require no-grad CPU execution without tracing or autocast")
        evolved, (water, external, ocean_report) = ocean_workers.advance(
            sea, dt, lambda: _advance_air(adapter, air, receiver, sea, dt, config, None))
    elif overlap:
        inference = torch.is_inference_mode_enabled()

        def advance_air_worker():
            with torch.inference_mode(inference), torch.no_grad():
                return _advance_air(adapter, air, receiver, sea, dt, config, None)

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="vfs-air") as executor:
            future = executor.submit(advance_air_worker)
            water, external, ocean_report = _advance_water(adapter, air, receiver, sea, dt, config, None)
            evolved = future.result()
    else:
        evolved = _advance_air(adapter, air, receiver, sea, dt, config, trace)
        water, external, ocean_report = _advance_water(adapter, evolved, receiver, sea, dt, config, trace)
    A = adapter.model.mesh.cell_area
    if partition := getattr(receiver, "partition", None):
        partition.sync_sea(water)
    evolved, water, x, ar, sr = exchange_step(
        adapter, evolved, receiver, water, dt, omega=pressure_velocity(adapter, evolved)
    )
    if exchange_fields is not None:
        exchange_fields["exchange"] = vars(x).copy()
        if "exchange_budget" in ar.column_result:
            exchange_fields["exchange_budget"] = ar.column_result["exchange_budget"]
        exchange_fields["exchange"]["runoff_received"] = sr.runoff_received
        exchange_fields["exchange"]["runoff_gravity_heat"] = sr.runoff_gravity_heat
    owned = partition.owned if partition else slice(None)
    if partition:
        A = A * partition.owned
    exchange_external = float((A * x.toa).sum() / A.sum())
    # These are pathway diagnostics. The atmosphere already supplied the
    # entire radiative amount and bed drag is an internal conversion.
    if "open_water_shortwave" in ar.column_result:
        B = water.coupled.ocean.ocean.mesh.cell_area
        ocean_report["ocean_open_water_shortwave_J_m2"] = float(
            (B * ar.column_result["open_water_shortwave"]).sum() / B.sum())
    elif x.tile_shortwave is not None:
        wet = ~evolved.surface["land"]
        ocean_report["ocean_open_water_shortwave_J_m2"] = float((A * wet * x.tile_shortwave[:, 0]).sum() / A.sum())
    if sr.subsurface_shortwave is not None:
        B = water.coupled.ocean.ocean.mesh.cell_area if not partition else A
        ocean_report["ocean_subsurface_shortwave_J_m2"] = float((B * sr.subsurface_shortwave).sum() / B.sum())
        ocean_report["ocean_seabed_shortwave_J_m2"] = float((B * sr.seabed_shortwave).sum() / B.sum())
    exchange_upstream = float((A * ar.energy_changes["am2_energy_residual"]).sum() / A.sum())
    vapor_report = dict.fromkeys(VAPOR_SUMS + VAPOR_PEAKS, 0.0)
    if "ice_sublimation_limited" in ar.column_result:
        ocean_report["ice_sublimation_limited_tiles"] = int(ar.column_result["ice_sublimation_limited"][owned].sum())
        withheld = ar.column_result["ice_sublimation_withheld"].sum(-1)
        ocean_report["ice_sublimation_withheld_kg_m2"] = float((A * withheld).sum() / A.sum())
    if ar.interface_vapor_correction is not None:
        correction = ar.interface_vapor_correction
        vapor_report.update(interface_vapor_totals(A, correction))
        if partition:
            vapor_report["interface_vapor_correction_events"] = int(owned[correction["indices"][:, 0]].sum())
    if ar.vapor_correction is not None:
        correction = ar.vapor_correction
        cell = correction["indices"][:, 0]
        events = correction.get("recipient_count", cell.numel())
        residual = correction["am2_energy_residual_J_m2"]
        if partition:
            events = int((owned[cell] & (correction["upstream_tracers"][:, 0] <= 0)).sum())
            residual = residual[owned[cell]]
        vapor_report.update(
            vapor_correction_events=events,
            vapor_correction_kg_m2=float(
                (A[cell] * correction["vapor_added_kg_m2"]).sum() / A.sum()
            ),
            vapor_correction_proxy_residual_J_m2=float(
                residual.abs().max() if residual.numel() else 0.
            ),
        )
    if trace is not None:
        mixing = {}
        if ar.turbulence is not None:
            t = ar.turbulence
            for key in ("shear", "buoyancy_work", "heat", "mixing_heat"):
                mixing[f"air_tke_{key}_J_m2"] = float((A * t[key].sum(-1)).sum() / A.sum())
            mixing["air_tke_limited_pairs"] = int(t["limited"].sum())
            mixing["air_tke_residual_max_J_m2"] = float(t["tke_residual"].abs().max())
            mixing["air_tke_heat_residual_max_J_m2"] = float(t["heat_residual"].abs().max())
        trace.observe("atmosphere_surface_exchange", adapter, evolved, receiver,
                      water, external=exchange_external, upstream=exchange_upstream,
                      details={**vapor_report, **mixing,
                               "surface_residual_max_J": float(sr.energy_residual[owned].abs().max()),
                               "air_residual_max_J": float(ar.energy_transfer["layer_residual"][owned].abs().max()),
                               "radiation_residual_max_W": float(
                                   ar.energy_changes["radiation_flux_residual"][owned].abs().max() / dt)})
    # Immediately consume latent excess at the melting constraint, rather than
    # leaving an artificially warm ice-covered top ocean layer until next step.
    water, _, _ = receiver.snow.phase_step(
        water, dt, torch.zeros_like(water.snow_mass[:, :1])
    )
    if trace is not None:
        trace.observe("post_exchange_ice_phase", adapter, evolved, receiver, water)
    ale_dt = config.physics_dt if config.ale_dt is None else config.ale_dt
    # Preserve historical behavior on a truncated final interval when ALE
    # remains at its default every-exchange cadence.
    if (event_due(evolved.time_seconds, ale_dt)
            or (config.ale_dt is None and dt != config.physics_dt)):
        water, r = ale_step(receiver, water, config)
        if trace is not None:
            trace.observe("ale_remap", adapter, evolved, receiver, water,
                          details={"ale_energy_change_J_m2": r["ale_energy_change_J_m2"],
                                   "ale_changed_columns": r["ale_changed_columns"],
                                   "ale_deferred_columns": r["ale_deferred_columns"]})
        accumulate_ocean(ocean_report, r)
    if surface_amounts is not None:
        surface_amounts.update(precipitation=x.rain + x.snow, evaporation=x.vapor.sum(-1))
    if sr.runoff_received is not None:
        B = water.coupled.ocean.ocean.mesh.cell_area if not partition else A
        ocean_report.update(runoff_kg_m2=float((sr.runoff_received * B).sum() / B.sum()),
                            runoff_gravity_heat_J_m2=float((sr.runoff_gravity_heat * B).sum() / B.sum()))
    return (
        evolved,
        water,
        dict(
            **ocean_report,
            **vapor_report,
            external=external + exchange_external,
            upstream=exchange_upstream,
            surface_residual=float(sr.energy_residual[owned].abs().max()),
            air_residual=float(ar.energy_transfer["layer_residual"][owned].abs().max()),
            radiation_residual=float(
                ar.energy_changes["radiation_flux_residual"][owned].abs().max() / dt
            ),
            radiation_energy_residual=float(
                (A * ar.energy_changes["radiation_flux_residual"]).sum() / A.sum()
            ),
        ),
    )


def inventories(adapter, air, receiver, sea):
    A = adapter.model.mesh.cell_area
    s = sea.coupled.ocean.ocean
    air_diag = adapter.model.diagnostics(air.atmosphere)
    if air.tke_energy is not None:
        air_diag["energy"] = air_diag["energy"] + (A[:, None] * air.tke_energy).sum()
    wet_area = s.mesh.cell_area
    land_energy = land_water = 0.
    if sea.land is not None:
        l = receiver.land_surface
        wet_area = l.mesh.cell_area * l.wet
        land_area = l.mesh.cell_area[l.land]
        land_energy = (land_area * l.column.energy(sea.land)).sum()
        land_water = (land_area * sea.land.water()).sum()
    return dict(
        energy=float((land_energy + air_diag["energy"] + receiver.snow.total_energy(sea)) / A.sum()),
        water=float(
            (
                land_water + air_diag["species"].sum()
                + (
                    wet_area
                    * (s.column.rho0 * s.h.sum(-1) + receiver.H.mass(sea.coupled)[:, 0])
                ).sum()
            )
            / A.sum()
        ),
        salt=float((wet_area[:, None] * s.salt_h).sum() / A.sum()),
    )


def initial_ledger(adapter, air, receiver, sea):
    return dict(
        **dict.fromkeys(OCEAN_SUMS + OCEAN_PEAKS, 0.0),
        **dict.fromkeys(VAPOR_SUMS + VAPOR_PEAKS, 0.0),
        initial=inventories(adapter, air, receiver, sea),
        external=0.0,
        upstream=0.0,
        radiation_energy_residual=0.0,
        surface_residual=0.0,
        air_residual=0.0,
        radiation_residual=0.0,
        steps=0,
    )


def record_interval(ledger, report):
    ledger["steps"] += 1
    ledger["external"] += report["external"]
    ledger["upstream"] += report["upstream"]
    ledger["radiation_energy_residual"] += report["radiation_energy_residual"]
    accumulate_ocean(ledger, report)
    for k in VAPOR_SUMS:
        ledger[k] += report[k]
    for k in VAPOR_PEAKS:
        ledger[k] = max(ledger[k], report[k])
    for k in ("surface_residual", "air_residual", "radiation_residual"):
        ledger[k] = max(ledger[k], report[k])


def diagnostics(adapter, air, receiver, sea, ledger, config=None):
    current = inventories(adapter, air, receiver, sea)
    s = sea.coupled.ocean.ocean
    ice = sea.coupled.ice
    T = receiver.snow.temperature(sea)
    present = ice.area > 0
    A = s.mesh.cell_area
    wet = torch.ones_like(A, dtype=torch.bool) if sea.land is None else receiver.land_surface.wet
    land_diag = {}
    if sea.land is not None:
        l = receiver.land_surface
        land_diag = dict(land_water_kg_m2_global=float((A[l.land] * sea.land.water()).sum() / A.sum()),
                         runoff_kg_m2=ledger.get("runoff_kg_m2", 0.),
                         runoff_gravity_heat_J_m2=ledger.get("runoff_gravity_heat_J_m2", 0.))
    entropy = {}
    if config is not None and config.ocean_ct_limiter == "ordinary_fct":
        stage_dt = config.ocean_dt * (0.5 if config.ocean_dynamics_integrator in ("ssprk43", "split_explicit") else 1.0)
        entropy = receiver.H.model.dynamics.entropy_probe(s, stage_dt)
    wet_layers = wet[:, None] & (s.h > 0)
    peak_speed, peak_edge, peak_level = wet_ocean_peak(receiver.H.model, s)
    return dict(
        **({"atmosphere_tke_J_m2": float((adapter.model.mesh.cell_area * air.tke_energy.sum(-1)).sum()
                                          / adapter.model.mesh.cell_area.sum())}
           if air.tke_energy is not None else {}),
        **land_diag,
        **entropy,
        seconds=air.time_seconds,
        day=air.time_seconds / DAY,
        energy_minus_toa_J_m2=current["energy"]
        - ledger["initial"]["energy"]
        - ledger["external"],
        upstream_residual_J_m2=ledger["upstream"],
        radiation_energy_residual_J_m2=ledger["radiation_energy_residual"],
        upstream_minus_radiation_residual_J_m2=ledger["upstream"]
        - ledger["radiation_energy_residual"],
        numerical_energy_residual_J_m2=current["energy"]
        - ledger["initial"]["energy"]
        - ledger["external"]
        - ledger["upstream"],
        water_residual_kg_m2=current["water"] - ledger["initial"]["water"],
        salt_relative=(current["salt"] - ledger["initial"]["salt"])
        / ledger["initial"]["salt"],
        sst_min_K=float(s.temperature()[wet, 0].min() + 273.15),
        sst_max_K=float(s.temperature()[wet, 0].max() + 273.15),
        ice_min_K=float(T[present].min()) if present.any() else None,
        ice_max_K=float(T[present].max()) if present.any() else None,
        ice_mass_kg=float((A[:, None] * receiver.H.mass(sea.coupled)).sum()),
        snow_mass_kg=float((A[:, None] * sea.snow_mass).sum()),
        ice_sensible_J_m2=float((A[:, None] * sea.cold_content).sum() / A.sum()),
        max_air_speed_m_s=float(air.atmosphere.u_e.abs().max()),
        max_ocean_speed_m_s=peak_speed, max_ocean_edge=peak_edge, max_ocean_level=peak_level,
        max_ice_speed_m_s=float(ice.velocity.abs().max()),
        min_ocean_thickness_m=float(s.h[wet_layers].min()),
        min_eddy_energy_J_kg=float(sea.coupled.ocean.specific_eddy_energy()[wet_layers].min()),
        max_eddy_energy_J_kg=float(sea.coupled.ocean.specific_eddy_energy()[wet_layers].max()),
        **{k: ledger[k] for k in OCEAN_SUMS + OCEAN_PEAKS},
        **{k: ledger.get(k, 0.0) for k in VAPOR_SUMS + VAPOR_PEAKS},
        **{
            k: ledger[k]
            for k in ("surface_residual", "air_residual", "radiation_residual")
        },
    )


def energy_trace_measure(adapter, air, receiver, sea):
    """Diagnostic-only decomposition of the campaign's energy inventory."""
    inv = inventories(adapter, air, receiver, sea)
    A = adapter.model.mesh.cell_area.sum()
    atm = float(adapter.model.diagnostics(air.atmosphere)["energy"] / A)
    if air.tke_energy is not None:
        atm += float((adapter.model.mesh.cell_area * air.tke_energy.sum(-1)).sum()/A)
    ocean = float(receiver.H.model.total_energy(sea.coupled.ocean) / A)
    sea_total = float(receiver.snow.total_energy(sea) / A)
    if sea.land is not None:
        land = receiver.land_surface
        inv["land_energy"] = float((land.mesh.cell_area[land.land] * land.column.energy(sea.land)).sum() / A)
    return dict(inv, atmosphere_energy=atm, ocean_energy=ocean,
                ice_snow_energy=sea_total - ocean)


def energy_trace_extrema(adapter, air, receiver, sea):
    """Global velocity extrema, indices and state-admissibility indicators."""
    ocean = sea.coupled.ocean.ocean
    def peak(x):
        f = x.abs().reshape(-1)
        k = int(f.argmax().item())
        return float(f[k]), k
    va, ia = peak(air.atmosphere.u_e)
    vo, oe, ol = wet_ocean_peak(receiver.H.model, ocean)
    vi, ii = peak(sea.coupled.ice.velocity)
    wet = torch.ones_like(ocean.h[:, 0], dtype=torch.bool) if sea.land is None else receiver.land_surface.wet
    wet_layers = wet[:, None] & (ocean.h > 0)
    e = sea.coupled.ocean.specific_eddy_energy()[wet_layers]
    return dict(max_air_speed_m_s=va, max_air_edge=ia // air.atmosphere.u_e.shape[-1],
                max_air_level=ia % air.atmosphere.u_e.shape[-1],
                max_ocean_speed_m_s=vo, max_ocean_edge=oe,
                max_ocean_level=ol,
                max_ice_speed_m_s=vi, max_ice_flat_index=ii,
                min_ocean_thickness_m=float(ocean.h[wet_layers].min()),
                max_eddy_energy_J_kg=float(e.max()), min_eddy_energy_J_kg=float(e.min()),
                sst_min_K=float(ocean.temperature()[wet, 0].min() + 273.15),
                sst_max_K=float(ocean.temperature()[wet, 0].max() + 273.15))




def fingerprint(config, adapter, smoke_no_radiation, mesh_sha256=None):
    payload = dict(
        schema=1,
        config=config if isinstance(config, dict) else asdict(config),
        atmosphere=adapter.fingerprint,
        torch=str(torch.__version__),
        numpy=np.__version__,
        smoke_no_radiation=smoke_no_radiation,
        mesh_sha256=mesh_sha256,
        compilation=adapter.compilation_manifest,
        execution=runtime_manifest(adapter.model.mesh.cell_area.device, adapter.model.mesh.cell_area.dtype),
    )
    if hasattr(adapter, "geography_hash"):
        payload["geography_hash"] = adapter.geography_hash
    if hasattr(adapter, "exchange_hash"):
        payload["exchange_hash"] = adapter.exchange_hash
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def pack(adapter, air, receiver, sea, identity, ledger):
    receiver.snow.check(sea)
    return dict(
        **({"land": {k: v.clone() for k, v in vars(sea.land).items()}} if sea.land is not None else {}),
        schema=1,
        fingerprint=identity,
        air=adapter.pack(air),
        ledger=copy_tree(ledger),
        **copy_tree(water_fields(sea)),
    )


def water_fields(sea):
    """Native prognostic tensors, excluding the separately advanced land columns."""
    s = sea.coupled.ocean.ocean
    return dict(
        ocean={
            k: getattr(s, k)
            for k in ("u_e", "h", "temp_h", "salt_h", "tracer_h")
        },
        tke_h=sea.coupled.ocean.tke_h,
        eddy_h=sea.coupled.ocean.eddy_h,
        ice={
            k: getattr(sea.coupled.ice, k)
            for k in ("area", "volume", "velocity")
        },
        snow_mass=sea.snow_mass,
        cold_content=sea.cold_content,
    )


def with_water_fields(template, p, model=None):
    """Attach native tensors. Enforce the opening mask only when reading a checkpoint."""
    physical = template.coupled.ocean.ocean.with_tensors(**p["ocean"])
    if model is not None and getattr(model.dynamics, "matched_openings", False):
        u = model.energy.base.mechanical.velocity(physical)
        physical = physical.with_tensors(u, physical.h, physical.temp_h, physical.salt_h, physical.tracer_h)
    ocean = replace(
        template.coupled.ocean, ocean=physical, tke_h=p["tke_h"], eddy_h=p["eddy_h"]
    )
    return ThermalIceState(
        RidgingState(ocean, CategoryIce(**p["ice"])), p["snow_mass"], p["cold_content"], land=template.land
    )


def unpack(payload, adapter, receiver, template, identity, *, verified_grid=False):
    """Restore a supported state after fingerprint or native-grid validation."""
    if payload.get("schema") != 1 or (not verified_grid and payload.get("fingerprint") != identity):
        raise ValueError("campaign restart schema or configuration does not match")
    p = copy_tree(payload, device=adapter.model.mesh.cell_area.device)
    air = adapter.unpack(p["air"], verified_grid=verified_grid)
    sea = with_water_fields(template, p, receiver.H.model)
    if template.land is not None:
        land = LandState(**p["land"])
        receiver.land_surface.column.check(land)
        if land.skin.shape != template.land.skin.shape:
            raise ValueError("restart land geometry mismatch")
        sea = replace(sea, land=land)
    receiver.snow.check(sea)
    return air, sea, p["ledger"]


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_restart(path, adapter, air, receiver, sea, identity, ledger, *, averages=None):
    payload = pack(adapter, air, receiver, sea, identity, ledger)
    if averages is not None:
        payload["surface_output"] = averages.pack()
    checkpoint(path, payload,
               grid=grid_coordinates(adapter, air, receiver, sea), time_attrs=clock_attrs(adapter))


def run_logger(output, verbose):
    """One run owns its handlers; no global logging configuration is changed."""
    logger = logging.Logger("vfs.coupled.campaign", level=logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%SZ"
    )
    formatter.converter = time.gmtime
    file_handler = logging.FileHandler(output / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if verbose:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(console)
    return logger


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="YAML configuration (on in-place restart the saved configuration is the default)",
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="PyAM21 checkout containing the physics namelist",
    )
    coast = parser.add_mutually_exclusive_group()
    coast.add_argument("--island", action="store_true", help="idealized island and flat-bottom active ocean")
    coast.add_argument("--geography", type=Path, help="mesh-ordered .nc or .npz with land, height_m and depth_m")
    parser.add_argument("--radiation-data", type=Path)
    parser.add_argument(
        "--mesh",
        type=Path,
        help="Saved .nc or .npy unit-sphere generators; infers cells and disables extra Lloyd relaxation",
    )
    parser.add_argument("--output", type=Path, help="run directory; --restart defaults to the working directory")
    resume = parser.add_mutually_exclusive_group()
    parser.add_argument("--atmos-ic", type=Path, help="warm-start the atmosphere from a native snapshot or IC/checkpoint")
    parser.add_argument("--ocean-ice-ic", type=Path, help="initialize ocean and sea ice from a native IC/checkpoint")
    parser.add_argument("--land-ic", type=Path, help="initialize land from a native IC/checkpoint")
    resume.add_argument("--resume", type=Path, help="resume this checkpoint into a new output directory")
    resume.add_argument("--restart", action="store_true", help="continue the latest checkpoint in the existing run directory")
    parser.add_argument("--atmosphere-vertical-momentum", choices=("centered", "upwind"),
                        help="Vertical flux of horizontal wind at all atmospheric interfaces (overrides config)")
    parser.add_argument("--atmosphere-vertical-entropy", choices=("centered", "upwind", "local_upwind"),
                        help="Vertical transport of atmospheric entropy at the limited composition")
    parser.add_argument("--atmosphere-turbulence", choices=("am2", "tke"),
                        help="Use AM2 local mixing or the experimental prognostic native TKE closure")
    parser.add_argument("--column-remap", choices=("minimum_norm", "smooth"),
                        help="Interface temperature reconstruction at fixed PyAM21 layer energy")
    parser.add_argument("--ocean-dynamics-integrator", choices=("ssprk3", "ssprk43", "split_explicit"))
    parser.add_argument("--ocean-dt", type=int, help="3-D ocean timestep in seconds")
    parser.add_argument("--barotropic-dt", type=int, help="maximum fast substep in seconds for split_explicit")
    parser.add_argument("--ocean-ct-limiter", choices=("ordinary_fct", "donor_entropy"),
                        help="Shelf ocean temperature flux limiter (overrides YAML)")
    parser.add_argument("--ocean-dynamic-convection", action=argparse.BooleanOptionalAction, default=None,
                        help="Use a dynamic convective length for ocean scalar mixing")
    parser.add_argument("--ocean-convective-length-cap-m", type=float,
                        help="Maximum convective length in metres when enabled (default 20)")
    parser.add_argument("--ocean-bottom-drag-coefficient", type=float,
                        help="Dimensionless quadratic seabed drag coefficient (zero disables drag)")
    parser.add_argument("--ocean-penetrating-shortwave", action=argparse.BooleanOptionalAction, default=None,
                        help="Distribute absorbed open-water sunlight across wet ocean layers")
    parser.add_argument("--ocean-shortwave-fast-fraction", type=float)
    parser.add_argument("--ocean-shortwave-fast-length-m", type=float)
    parser.add_argument("--ocean-shortwave-slow-length-m", type=float)
    parser.add_argument("--average-hours", type=float, help="surface time-mean interval in hours (default 6, 0 disables means)")
    parser.add_argument("--device", help="cpu, cuda, cuda:N, or mps (overrides YAML)")
    parser.add_argument("--dtype", choices=("float32", "float64"), help="Floating-point precision; MPS requires float32 (overrides YAML)")
    parser.add_argument("--overlap-dynamics", action=argparse.BooleanOptionalAction, default=None,
                        help="Run CPU atmosphere and ocean dynamics concurrently before surface exchange")
    parser.add_argument("--resident-coupled", action=argparse.BooleanOptionalAction, default=None,
                        help="Advance the complete coastal interval on persistent CPU workers")
    parser.add_argument("--ice-stress-substeps", type=int, help="wind impulse and native ice-ocean drag substeps per physics interval")
    parser.add_argument("--halo", type=int, metavar="RINGS", help="cell rings around each resident coupled patch (minimum 2, default 5)")
    parser.add_argument("--coupled-workers", type=int, choices=(2, 4, 8),
                        help="number of geographic workers with --resident-coupled (default 2); --threads is the total")
    parser.add_argument("--resident-atmosphere", action=argparse.BooleanOptionalAction, default=None,
                        help="Advance full atmospheric dycore steps on two persistent CPU workers")
    parser.add_argument("--continuity-halo", action=argparse.BooleanOptionalAction, default=None,
                        help="Split atmospheric mass continuity across two CPU processes")
    parser.add_argument("--fixed-mesh-transport", action=argparse.BooleanOptionalAction, default=None,
                        help="Use ordered cell gathers for moist and cloud transport (CPU with --compile)")
    parser.add_argument("--threads", type=int, help="CPU thread count, including host work for GPU (overrides YAML)")
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=None,
        help="Compile shared mesh and atmosphere/ocean thermal kernels with Inductor; first calls include compilation (overrides YAML)",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="build and execute one coupled interval, including restart replay",
    )
    parser.add_argument(
        "--stop-after-days",
        type=float,
        help="stop at this elapsed model day; retain full campaign restart identity",
    )
    parser.add_argument(
        "--smoke-no-radiation",
        action="store_true",
        help="explicit radiation-OFF plumbing test, limited to one day",
    )
    parser.add_argument("--energy-trace", action="store_true",
                        help="Opt-in per-operator energy ledger to energy_stages.jsonl (computationally expensive)")
    parser.add_argument("--energy-trace-substeps", action="store_true",
                        help="Trace each GM–Redi substep; requires --energy-trace")
    parser.add_argument("--energy-trace-ocean-stages", action="store_true",
                        help="Trace snow/phase/drag/SSPRK3/TKE mixing separately; requires --energy-trace")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Also print initialization/progress to the terminal; run.log is always written",
    )
    args = parser.parse_args(argv)
    if args.config:
        settings, fork = _load_config(args.config)
        if fork is not None:
            try:
                configure_fork(args, fork)
            except (ValueError, FileNotFoundError) as error:
                parser.error(str(error))
    donors = {name: path for name, path in (("atmos", args.atmos_ic), ("ocean", args.ocean_ice_ic),
                                            ("land", args.land_ic)) if path is not None}
    if donors and (args.resume or args.restart):
        parser.error("component ICs start a fresh campaign; choose either component ICs or --resume/--restart")
    if args.output is None and not args.restart:
        parser.error("--output is required for a new run or --resume")
    output = args.output or Path.cwd()
    previous = {}
    explicit_mesh, explicit_geography = args.mesh, args.geography
    if args.restart:
        if args.preflight:
            parser.error("--restart cannot be combined with --preflight")
        if not (output / "configuration.json").is_file():
            parser.error(f"--restart requires an existing campaign directory: {output}")
        previous = read_run_settings(output)
        recover_inputs(args, previous)
    if not args.source:
        parser.error("specify --source with the path to PyAM21")
    if args.energy_trace_substeps and not args.energy_trace:
        parser.error("--energy-trace-substeps requires --energy-trace")
    if args.energy_trace_ocean_stages and not args.energy_trace:
        parser.error("--energy-trace-ocean-stages requires --energy-trace")
    if args.preflight and args.energy_trace:
        parser.error("--energy-trace does not support --preflight")
    override_keys = ("device", "dtype", "threads", "compile", "resident_coupled", "coupled_workers", "halo", "ice_stress_substeps", "resident_atmosphere", "continuity_halo", "fixed_mesh_transport", "overlap_dynamics", "average_hours",
                     "atmosphere_vertical_momentum", "atmosphere_vertical_entropy", "column_remap", "atmosphere_turbulence",
                     "ocean_ct_limiter", "ocean_dynamics_integrator", "ocean_dt", "barotropic_dt",
                     "ocean_dynamic_convection", "ocean_convective_length_cap_m",
                     "ocean_bottom_drag_coefficient", "ocean_penetrating_shortwave",
                     "ocean_shortwave_fast_fraction", "ocean_shortwave_fast_length_m",
                     "ocean_shortwave_slow_length_m")
    overrides = {name: getattr(args, name) for name in override_keys if getattr(args, name) is not None}
    if not args.config:
        settings = (previous["configuration"] if args.restart else
                    read_config(Path(__file__).with_name("coupled_aquaplanet_1yr.yaml")))
    config = CampaignConfig(**(settings | overrides)).validate()
    if args.coupled_workers is not None and not config.resident_coupled:
        parser.error("--coupled-workers requires --resident-coupled or resident_coupled: true in the config")
    if args.halo is not None and not config.resident_coupled:
        parser.error("--halo requires --resident-coupled or resident_coupled: true in the config")
    if config.resident_coupled:
        if args.energy_trace:
            parser.error("--resident-coupled does not support serial energy tracing")
        if not (args.geography or args.island or args.restart):
            parser.error("--resident-coupled requires coastal geography or --island")
    end = (
        config.days * DAY
        if args.stop_after_days is None
        else args.stop_after_days * DAY
    )
    if (
        not math.isfinite(end)
        or not 0 < end <= config.days * DAY
        or not float(end).is_integer()
    ):
        parser.error("stop time must be positive integer seconds within the campaign")
    end = int(end)
    if args.smoke_no_radiation and (
        args.radiation_data is not None or (not (args.preflight or args.resume or args.restart) and end > DAY)
    ):
        parser.error(
            "radiation-OFF smoke requires at most one simulated day and no --radiation-data"
        )
    output.mkdir(parents=True, exist_ok=True)
    execution = ExitStack()
    try:
        lock_run(output, execution)
        if args.restart:
            if read_run_settings(output) != previous:
                raise ValueError("campaign metadata changed while opening the run; retry --restart")
            args.resume = latest_checkpoint(output)
            # The checkpoint carries the grid if a recorded input has moved.
            if explicit_mesh is None and args.mesh is not None and not args.mesh.is_file():
                args.mesh = args.resume
            if explicit_geography is None and args.geography is not None and not args.geography.is_file():
                args.geography = args.resume
        elif any(path.name != ".campaign.lock" for path in output.iterdir()):
            parser.error("output directory must be new/empty; use --restart to continue in place")
        logger = run_logger(output, args.verbose)
    except BaseException:
        execution.close()
        raise
    air = sea = adapter = receiver = identity = ledger = averages = None
    energy_trace = None
    resident_checkpoint = None
    accepted = False
    start = time.perf_counter()
    try:
        device = resolve_device(config.device)
        config = replace(config, device=str(device))
        execution.enter_context(execution_context(device))
        runtime = runtime_manifest(device, config.dtype)
        logger.info("Execution: %s", json.dumps(runtime))
        logger.info(
            "Starting %s; target %.6f model days; radiation %s",
            "preflight" if args.preflight else "campaign",
            end / DAY,
            "OFF (explicit smoke test)" if args.smoke_no_radiation else "SeaEsfRad",
        )
        config, generators, mesh_info = load_mesh(config, args.mesh)
        logger.info(
            "Initializing %d cells; mesh=%s; additional Lloyd iterations=%d",
            config.cells,
            mesh_info["kind"],
            config.lloyd_iterations,
        )
        if args.mesh:
            logger.info("Mesh %s; SHA256 %s", args.mesh, mesh_info["sha256"])
        if config.compile:
            logger.info("Enabling regional torch.compile with Inductor; first kernel calls can take several minutes")
        geography = load_geography(args.geography, mesh_sha256=mesh_info.get("sha256"), xyz=generators)
        adapter, air, receiver, sea = build(
            config,
            args.source,
            args.radiation_data,
            smoke_no_radiation=args.smoke_no_radiation,
            generator_xyz=generators, island=args.island, geography=geography,
        )
        if config.resident_atmosphere:
            execution.callback(adapter.resident_atmosphere.close)
            logger.info("Atmospheric dycore uses two resident CPU partitions")
        if config.continuity_halo:
            halo = adapter.model.dynamics.kernel.continuity_halo
            execution.callback(halo.close)
            logger.info("Atmospheric continuity halo: owned cells %s, ghost cells %s, ghost edges %s",
                        [len(p.cells) for p in halo.parts], [len(p.peer_cells) for p in halo.parts],
                        [len(p.peer_edges) for p in halo.parts])
        adapter.campaign_mesh_sha256 = mesh_info.get("sha256")
        adapter.logger = logger
        logger.info("Ice–ocean drag=%s, matched shelf momentum=%s",
                    config.ice_ocean_drag, config.matched_shelf_momentum)
        logger.info("Ocean TKE mixing length=%g m, dynamic convection=%s, convective length cap=%g m",
                    config.mixing_length_m, config.ocean_dynamic_convection, config.ocean_convective_length_cap_m)
        logger.info("Ocean bottom drag Cd=%g, penetrating shortwave=%s, fast fraction=%g, lengths=%g/%g m",
                    config.ocean_bottom_drag_coefficient, config.ocean_penetrating_shortwave,
                    config.ocean_shortwave_fast_fraction, config.ocean_shortwave_fast_length_m,
                    config.ocean_shortwave_slow_length_m)
        if config.shelf_redi:
            if config.partial_cell_layers:
                ocean_state = sea.coupled.ocean.ocean
                counts = ocean_state.column.active_layers.sum(-1)[receiver.land_surface.wet]
                logger.info("Prognostic wet ocean layers per column: %d to %d", counts.min(), counts.max())
            logger.info("Resolved and GM transport use physical wet openings; Redi uses partial-cell geometry")
        identity = fingerprint(
            config, adapter, args.smoke_no_radiation, mesh_info.get("sha256")
        )
        logger.info("Initialization complete; restart fingerprint %s", identity)
        logger.info("Compilation: %s", json.dumps(adapter.compilation_manifest))
        if config.compile:
            logger.info("Initial diagnostics and first intervals include compilation; later new tensor shapes may compile once too")
        logger.info(
            "Ocean processes: GM-Redi=%s (Redi %.8g m2/s; %d substeps); eddy decay=%s (%g days); backscatter=%s (nu2=%g m2/s, nu4=%g m4/s); ALE=%s (every %d s)",
            config.gm_redi,
            config.redi_diffusivity_m2_s,
            config.eddy_substeps,
            config.eddy_dissipation,
            config.eddy_decay_days,
            config.backscatter,
            config.backscatter_viscosity_m2_s,
            config.biharmonic_viscosity_m4_s,
            config.ale_remap,
            config.ale_dt or config.physics_dt,
        )
        logger.info(
            "Atmosphere dynamics integrator=%s (dt=%d s), vertical momentum=%s, vertical entropy=%s, "
            "column remap=%s, turbulence=%s, ocean–ice integrator=%s (dt=%d s)",
            config.atmosphere_dynamics_integrator, config.atmosphere_dt, config.atmosphere_vertical_momentum,
            config.atmosphere_vertical_entropy, config.column_remap, config.atmosphere_turbulence,
            config.ocean_dynamics_integrator, config.ocean_dt,
        )
        if config.ocean_dynamics_integrator == "split_explicit":
            logger.info("External gravity wave maximum substep=%d s (mesh CFL bound also applied)", config.barotropic_dt)
        logger.info(
            "GM energy scheme=%s; Redi conservative positive-inventory transport=%s; initial eddy energy=%g J/kg",
            config.gm_energy_scheme,
            config.redi_positive_transport,
            config.eddy_initial_energy_J_kg,
        )
        run_inputs = {
            key: str(getattr(args, key).resolve()) if getattr(args, key) else None
            for key in ("source", "mesh", "geography", "radiation_data")
        }
        run_inputs["island"] = args.island
        saved_output = None
        ledger = initial_ledger(adapter, air, receiver, sea)
        if donors:
            fresh = pack(adapter, air, receiver, sea, identity, ledger)
            mixed = apply_initial_conditions(donors, fresh, grid_coordinates(adapter, air, receiver, sea),
                                             clock_attrs(adapter), adapter, air)
            air, sea, ledger = unpack(mixed, adapter, receiver, sea, identity)
            air, _ = adapter.fund_restart_vapor(air)
            ledger["initial"] = inventories(adapter, air, receiver, sea)
            logger.info("Day-zero initial conditions: %s", donors)
            del mixed, fresh
        if args.resume:
            payload = read_checkpoint(args.resume)
            dev_restart = args.resume.suffix == ".nc"
            if dev_restart:
                # A fork rebuilding directly from the checkpoint generators
                # can have the same metric roundoff as a component IC.
                check_grid(args.resume, grid_coordinates(adapter, air, receiver, sea), clock_attrs(adapter),
                           regenerated_metrics=not args.restart and args.mesh == args.resume)
                if air.tke_energy is not None and "tke_energy" not in payload["air"]:
                    logger.info("Legacy atmosphere restart. Initializing native TKE with zero energy.")
                    payload["air"]["tke_energy"] = torch.zeros_like(air.tke_energy)
                check_state_layout(payload, pack(adapter, air, receiver, sea, identity, {}))
                if args.smoke_no_radiation and not args.restart and payload["air"]["radiation"]:
                    logger.info("Explicit radiation-off replay: discarding the source restart radiation cache")
                    payload["air"]["radiation"] = None
                if bool(payload["air"]["radiation"]) != bool(air.radiation):
                    raise ValueError("incompatible restart radiation cache: radiation mode differs")
            saved_output = payload.pop("surface_output", None)
            air, sea, ledger = unpack(
                payload, adapter, receiver, sea, identity, verified_grid=dev_restart
            )
            for key in VAPOR_SUMS + VAPOR_PEAKS + REDI_ENERGY_SUMS + REDI_ENERGY_PEAKS + LIMITER_SUMS + OCEAN_BOUNDARY_SUMS + ("ale_deferred_columns",):
                ledger.setdefault(key, 0.0)
            air, correction = adapter.fund_restart_vapor(air)
            if correction is not None:
                for key, value in interface_vapor_totals(adapter.model.mesh.cell_area, correction).items():
                    ledger[key] += value
            logger.info("Resumed %s at day %.6f", args.resume, air.time_seconds / DAY)
        if args.smoke_no_radiation and not args.preflight and end - air.time_seconds > DAY:
            raise ValueError("radiation-OFF smoke supports at most one simulated day per segment")
        if args.restart and air.time_seconds == end:
            status_path = output / "status.json"
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            if (status.get("status") in ("completed", "segment_completed")
                    and status.get("latest", {}).get("seconds") == end):
                logger.info("Campaign is already at the requested end (second %d)", end)
                return 0
        elif air.time_seconds >= end:
            raise ValueError("restart is already at or beyond requested end")
        grid = grid_coordinates(adapter, air, receiver, sea)
        clock = clock_attrs(adapter)
        period = int(config.average_hours * 3600)
        if saved_output:
            saved_output = copy_tree(saved_output, device=adapter.model.mesh.cell_area.device)
        averages = SurfaceAverages(period, air.time_seconds, saved_output)

        def emit_mean(start, stop, amounts):
            write_surface_mean(output, grid, clock, start, stop, amounts)

        row = diagnostics(adapter, air, receiver, sea, ledger, config)
        fields, csv_last, nc_last = list(row), None, None
        if args.restart:
            fields, csv_last, nc_last = archive_previous_output(output, air.time_seconds, fields)
        atomic_json(output / "configuration.json", {
            **asdict(config),
            "_run": {
                "inputs": run_inputs,
                "initial_conditions": previous.get("initial_conditions", {k: str(v.resolve()) for k, v in donors.items()}),
                "radiation_enabled": not args.smoke_no_radiation,
            },
        })
        accepted = True
        if (saved_output and saved_output["period"] != period) or air.time_seconds == config.days * DAY:
            averages.flush(air.time_seconds, emit_mean)
        if args.energy_trace:
            energy_trace = EnergyTrace(output / "energy_stages.jsonl",
                                       energy_trace_measure, energy_trace_extrema,
                                       substeps=args.energy_trace_substeps,
                                       ocean_stages=args.energy_trace_ocean_stages)
            logger.info("Opt-in energy trace enabled, extra diagnostics may be slow")
        def start_workers(a, water):
            from workflows.coupled.resident_run import resident_workers
            static = geography
            if static is None:
                domain = receiver.H.model.ocean.domain
                static = dict(land=receiver.land_surface.land.numpy(), depth_m=domain.depth[:, 0].numpy(),
                              height_m=island_height(adapter.model.mesh).numpy())
            local = replace(config, resident_coupled=False, threads=config.threads // config.coupled_workers)
            return resident_workers(adapter, receiver, local, args.source, static,
                                    pack(adapter, a, receiver, water, identity, {}), radiation_data=args.radiation_data)

        def materialize(pool):
            state = pool.gather()
            a, water, _ = unpack(state, adapter, receiver, sea, None, verified_grid=True)
            return a, water

        def preflight_step(a, water):
            if config.resident_coupled:
                with start_workers(a, water) as pool:
                    _, report, _ = pool.campaign_step(config.physics_dt)
                    a, water = materialize(pool)
                    return a, water, report
            return advance(adapter, a, receiver, water, config.physics_dt, config)

        if args.preflight:
            logger.info(
                "Advancing one complete coupled interval and replaying its restart"
            )
            save_restart(output / "preflight_restart.nc", adapter, air, receiver, sea, identity, ledger)
            with torch.no_grad():
                a, s, r = preflight_step(air, sea)
                ra, rs, _ = unpack(
                    read_checkpoint(output / "preflight_restart.nc"),
                    adapter, receiver, sea, identity,
                )
                b, t, u = preflight_step(ra, rs)
                synchronize(device)
            left = pack(adapter, a, receiver, s, identity, ledger)
            right = pack(adapter, b, receiver, t, identity, ledger)

            def equal(x, y):
                if isinstance(x, torch.Tensor):
                    return torch.equal(x, y)
                if isinstance(x, dict):
                    return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
                if isinstance(x, (tuple, list)):
                    return len(x) == len(y) and all(equal(i, j) for i, j in zip(x, y))
                return x == y

            if not equal(left, right) or r != u:
                raise AssertionError("restart replay differs")
            atomic_json(
                output / "status.json",
                dict(
                    status="preflight_passed",
                    radiation_enabled=not args.smoke_no_radiation,
                    restart_replay="bitwise",
                    wall_seconds=time.perf_counter() - start,
                    interval=r,
                ),
            )
            logger.info("Preflight passed; restart replay bitwise; %s", json.dumps(r))
            print((output / "status.json").read_text(), flush=True)
            return 0
        scheduled = set(snapshot_times(config.days))
        if not args.restart:
            write_initial_conditions(output, pack(adapter, air, receiver, sea, identity, {}), grid, clock)
        restarts = output / "restarts"
        restarts.mkdir(exist_ok=args.restart)
        components = ("atmos", "ocean", "land") if sea.land is not None else ("atmos", "ocean")
        initial_path = snapshot_path(air.time_seconds)
        if air.time_seconds in scheduled and not all((output / name / initial_path).exists() for name in components):
            snapshot(output, adapter, air, receiver, sea, last_flux=averages.last)
            logger.info("Wrote initial snapshot at day %.6f", air.time_seconds / DAY)
        initial_restart = restarts / f"restart_{air.time_seconds:08d}.nc"
        if not initial_restart.exists():
            save_restart(initial_restart, adapter, air, receiver, sea, identity, ledger, averages=averages)
            logger.info("Wrote initial restart at day %.6f", air.time_seconds / DAY)
        pool = None
        if config.resident_coupled:
            resident_checkpoint = initial_restart
            pool = execution.enter_context(start_workers(air, sea))
            logger.info("Coupled interval CPU partitions: %d, threads per worker: %d, halo: %d rings",
                        config.coupled_workers, config.threads // config.coupled_workers, config.halo)
            sst = sea_surface_temperature(sea) if period else None
            currents = surface_currents(sea, receiver.H.model.ocean.domain) if period else None
        seconds = air.time_seconds
        last_log = time.perf_counter()
        csv_path = output / "diagnostics.csv"
        with csv_path.open("a", newline="") as f, torch.no_grad():
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            if f.tell() == 0:
                writer.writeheader()
            if csv_last != air.time_seconds:
                writer.writerow(row)
            f.flush()
            if nc_last != air.time_seconds:
                append_diagnostics(output / "diagnostics.nc", row, adapter, identity)
            tke_deferred_last_interval = ledger.get("tke_deferred_last_interval", False)
            while seconds < end:
                dt = min(config.physics_dt - seconds % config.physics_dt, end - seconds)
                if pool is None:
                    amounts = {}
                    candidate, water, report = advance(
                        adapter, air, receiver, sea, dt, config, trace=energy_trace, surface_amounts=amounts
                    )
                    synchronize(device)
                    averages.accumulate(seconds, candidate.time_seconds, amounts,
                                        sea_surface_temperature(sea) if period else None,
                                        sea_surface_temperature(water) if period else None, emit_mean,
                                        currents=(surface_currents(sea, receiver.H.model.ocean.domain),
                                                  surface_currents(water, receiver.H.model.ocean.domain)) if period else None)
                    air, sea = candidate, water
                    seconds = air.time_seconds
                else:
                    stop, report, surface = pool.campaign_step(dt)
                    amounts = {k: surface[k] for k in ("precipitation", "evaporation")}
                    next_currents = {k: surface[k] for k in ("uos", "vos")} if period else None
                    next_sst = surface.get("sst")
                    averages.accumulate(seconds, stop, amounts, sst, next_sst, emit_mean,
                                        currents=(currents, next_currents) if period else None)
                    seconds, sst, currents = stop, next_sst, next_currents
                    if (seconds in scheduled or seconds == end or seconds % (config.diagnostic_hours * 3600) == 0
                            or seconds % (config.restart_days * DAY) == 0):
                        air, sea = materialize(pool)
                record_interval(ledger, report)
                if report["ocean_carrier_subdivisions"]:
                    logger.warning("Day %.6f: subdivided %d ocean-ice dynamics steps for carrier outflow",
                                   seconds / DAY, report["ocean_carrier_subdivisions"])
                if report["gm_blocked_interfaces"]:
                    logger.warning("Day %.6f: closed %d energy-limited GM loops, counted per substep",
                                   seconds / DAY, report["gm_blocked_interfaces"])
                if report["tke_deferred_columns"] and tke_deferred_last_interval:
                    logger.warning("Day %.6f: TKE deferred scalar mixing in consecutive intervals; "
                                   "%d column deferrals this interval, counted per substep",
                                   seconds / DAY, report["tke_deferred_columns"])
                tke_deferred_last_interval = bool(report["tke_deferred_columns"])
                ledger["tke_deferred_last_interval"] = tke_deferred_last_interval
                if report["ice_sublimation_limited_tiles"]:
                    logger.warning("Day %.6f: limited sublimation on %d ice tiles; "
                                   "%.6g kg/m2 withheld (global mean)",
                                   seconds / DAY, report["ice_sublimation_limited_tiles"],
                                   report["ice_sublimation_withheld_kg_m2"])
                if report["redi_energy_limiting_passes"]:
                    logger.warning(
                        "Day %.6f: local eddy energy limited Redi mixing in this interval. "
                        "%d flux rows reduced (%d fully blocked, counted per substep), "
                        "%d retries, largest rejected deficit %.6g J/kg",
                        seconds / DAY, report["redi_energy_limited_rows"],
                        report["redi_energy_blocked_rows"], report["redi_energy_limiting_passes"],
                        report["redi_energy_deficit_max_J_kg"],
                    )
                if energy_trace is not None:
                    energy_trace.commit(ledger, seconds=seconds, report=report)
                if seconds == config.days * DAY:
                    averages.flush(seconds, emit_mean)
                if seconds in scheduled:
                    snapshot(output, adapter, air, receiver, sea, last_flux=averages.last)
                    logger.info("Wrote snapshot at day %.6f", seconds / DAY)
                if seconds % (config.diagnostic_hours * 3600) == 0 or seconds == end:
                    row = diagnostics(adapter, air, receiver, sea, ledger, config)
                    writer.writerow(row)
                    f.flush()
                    append_diagnostics(output / "diagnostics.nc", row, adapter, identity)
                    atomic_json(
                        output / "status.json",
                        dict(
                            status="running",
                            wall_seconds=time.perf_counter() - start,
                            latest=row,
                        ),
                    )
                    logger.info(
                        "Diagnostics at day %.6f: numerical energy %.8g J/m2; water %.8g kg/m2; salt relative %.8g",
                        seconds / DAY,
                        row["numerical_energy_residual_J_m2"],
                        row["water_residual_kg_m2"],
                        row["salt_relative"],
                    )
                if seconds % (config.restart_days * DAY) == 0 or seconds == end:
                    save_restart(
                        restarts / f"restart_{seconds:08d}.nc",
                        adapter, air, receiver, sea, identity, ledger, averages=averages,
                    )
                    if pool is not None:
                        resident_checkpoint = restarts / f"restart_{seconds:08d}.nc"
                    logger.info("Wrote restart at day %.6f", seconds / DAY)
                if time.perf_counter() - last_log >= 30 or seconds == end:
                    logger.info(
                        "day %.6f/%g; %d total steps; %.1f wall seconds",
                        seconds / DAY,
                        end / DAY,
                        ledger["steps"],
                        time.perf_counter() - start,
                    )
                    last_log = time.perf_counter()
        atomic_json(
            output / "status.json",
            dict(
                status="completed" if end == config.days * DAY else "segment_completed",
                wall_seconds=time.perf_counter() - start,
                latest=diagnostics(adapter, air, receiver, sea, ledger, config),
            ),
        )
        logger.info(
            "Run finished at day %.6f; %.1f wall seconds",
            air.time_seconds / DAY,
            time.perf_counter() - start,
        )
        print((output / "status.json").read_text(), flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        status = dict(
            status=(
                "failed" if not isinstance(exc, KeyboardInterrupt) else "interrupted"
            ),
            error=f"{type(exc).__name__}: {exc}",
            last_committed_seconds=None if air is None else air.time_seconds,
            wall_seconds=time.perf_counter() - start,
        )
        logger.exception(
            "Run %s at last committed second %s",
            status["status"],
            status["last_committed_seconds"],
        )
        if resident_checkpoint is not None:
            from shutil import copyfile
            from workflows.coupled.grid_io import atomic_path
            try:
                with atomic_path(output / "last_good_restart.nc") as path:
                    copyfile(resident_checkpoint, path)
                status["last_committed_seconds"] = int(resident_checkpoint.stem.split("_")[-1])
                logger.info("Recovered completed resident checkpoint %s", resident_checkpoint)
            except OSError as checkpoint_error:
                status["checkpoint_error"] = str(checkpoint_error)
        elif accepted and identity is not None and ledger is not None:
            try:
                save_restart(
                    output / "last_good_restart.nc",
                    adapter, air, receiver, sea, identity, ledger, averages=averages,
                )
                logger.info("Saved last_good_restart.nc at second %d", air.time_seconds)
            except Exception as checkpoint_error:
                status["checkpoint_error"] = str(checkpoint_error)
                logger.exception("Could not save last-good restart")
        if accepted or not args.restart:
            atomic_json(output / "status.json", status)
        print(json.dumps(status, indent=2), file=sys.stderr, flush=True)
        return 1
    finally:
        if energy_trace is not None:
            energy_trace.close()
        execution.close()
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)


if __name__ == "__main__":
    raise SystemExit(main())
