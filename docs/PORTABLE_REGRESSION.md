# Portable fixture regression

The portable tests compare CPU float64 outputs with frozen numerical references. Pass `--fixture-mode=portable` to apply the tolerances below. Exact mode compares the outputs bit for bit.

## Mapping and budgets

[`fixture_quantities.json`](../tests/regression/fixture_quantities.json) explicitly maps
the original 372 leaves (335 tensors) to a quantity and component count. The
retained subset checks 235 tensors; the 100 canonical-core tensors were explicitly
retired with that removed algorithm, without rewriting the archive. Unknown paths,
containers, categories or fixtures fail; there is no name-based fallback.
`components` identifies the last axis: three water species, four ledger
species including dry air, or two tracers. Each component gets its own scale.
Zero means one field scale. Review mapping changes alongside any new fixture.

For each field/component, require `max(abs(actual-reference)) <= tau*S`,
where `S = max(abs(reference))`. This is a field-scaled absolute bound, not
pointwise relative error. There is no dimensionless floor: zero reference
scale requires exact zero. Distinct fields, species and units never share a
scale. `eps` is float64 machine epsilon; `128 eps = 2.842170943040401e-14`.

| Category | tau | Scope / rationale |
| --- | ---: | --- |
| state | 5e-13 | Ordinary states/geopotential |
| dry_helper | 5e-13 | Dry helpers/norms/forces |
| tendency | 2e-12 | Ordinary tendencies, including cancellation |
| gradient | 2e-13 | Analytic gradients by field/species |
| inventory | 128 eps | Mass/species/tracer reductions |
| ledger | 128 eps | Amounts, integrated fluxes and beta |
| energy | 2e-13 | Extensive totals/components |
| jw_thermal | 1e-11 | JW initial/final mtheta only; differenced initialization |
| jw_tendency | 2e-10 | JW momentum/thermal RHS only; propagated initialization error |
| limiter_force | 1e-9 | Small force correction only, not full momentum tendency |
| limiter_heat | 2e-11 | Heat/entropy correction only; near-cancelling Gibbs work |
| cfl | 128 eps | Floating CFL metadata |
| energy_rate | 128 eps | Scale is reference sum of absolute gradient-times-RHS work |
| rotation_work | 128 eps | Scale is reference work_abs_scale in each formulation's units |
| rotation_relative | 128 eps | Absolute bound on an already normalized residual (S=1) |

Integer and optional metadata use exact comparisons.

## Independent checks

The policy rejects mismatched structures, shapes and dtypes, non-CPU tensors,
and any nonfinite float, including matching NaNs. It also requires:

- Strictly positive pressure, layer mass, dry fraction and vapor; nonnegative
  condensates, ledger amounts and released heat. No floor or tolerance permits
  negative water. Existing kernel roundoff-policy tests remain separate.
- Beta in [0,1], exactly the fixture's active mask, limited-face count and stage
  counts. Euler water must equal recovery from the amount ledger **exactly**.
- Recomputed mass and each species conserved independently within 128 eps of
  that species' initial inventory. Absent species have zero allowance. Check
  reported inventories, ledger species totals and each ledger carrier amount.
- Dry mass conservation, positive dry thermodynamic fields and per-tracer
  area-weighted tendency cancellation, scaled by absolute tracer work.
- Actual instantaneous energy closure within 128 eps of actual absolute work,
  in addition to reference-scaled regression. Captured gradients/RHS are checked
  first, and their contraction must equal the reported rate exactly. Dry
  rotation has independent closure and exact normalized-work identity checks.

Finite-step energy drift is reported separately; SSPRK3 is not asserted to
conserve energy exactly. The old external dry helper binding table was removed; retained methods,
fixture checks and independent physical/derivative assertions remain in pytest.
Adversarial tests perturb every mapped tensor and each comparison category,
species scaling, structures, nonfinite values and each invariant. Perturbations
below numerical budgets also demonstrate independent mask, ledger, positivity,
heat and work-identity rejection.

## Running the comparisons

Use `python -m pytest tests --fixture-mode=portable` from the repository root. The suite checks the saved atmospheric and ocean references, budgets, positivity and relevant work identities. Select `--fixture-mode=exact` for bitwise comparisons in a matching environment. See [Contributing](../CONTRIBUTING.md) for the installed-wheel procedure.
