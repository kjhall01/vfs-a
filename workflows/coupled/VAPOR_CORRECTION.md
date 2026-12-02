# Positive vapor at the PyAM21 boundary

A nonpositive physics endpoint first draws on liquid and ice in its layer.
When that is insufficient, the adapter draws vapor from the nearest funded
layers in the same column, weighting transfers by layer pressure thickness.
Donors retain positive vapor. A finite column with insufficient available
water still rejects. Temperature adjustments account for the AM2 latent
energy of the transfer. The native endpoint solve uses the original upstream
energy target. Precipitation, surface exchange and radiation fluxes are retained.

The sparse report records donors, recipients, actual layer transfers and column
water residual. The existing campaign counters measure recipient events and
the global area-weighted vapor credited. Positive columns require no repair.

## Native atmospheric interfaces

The column physics returns layer means. A positive layer endpoint can still
leave a drier neighboring Charney–Phillips interface below the bounded
transport vapor floor after mapping. The adapter checks the mapped vapor
content against the new interface pressure mass, using the active transport
operator's floor (normally `1e-14` kg/kg).

An affected interface draws liquid, then ice, at the same node. If that is
insufficient, the nearest same-column interfaces can donate vapor above
their own floor. Donor debits use representable amounts. The original native
layer energy targets still apply to the new mixture. A column with insufficient
available water raises an error with its cell and interface. The normal path
returns the mapped water unchanged.

Both full-level PyAM21 vapor repairs and native interface repairs emit
`WARNING` records. A campaign writes them to `run.log` and also prints them
with `--verbose`. Native warnings include the model day, context, recipient
count, first location, minimum incoming vapor fraction and transport floor.
`interface_vapor_correction_events` counts recipient interfaces and
`interface_vapor_correction_kg_m2` accumulates global area-mean vapor
credited to them. The older `vapor_correction_*` fields continue to describe
the upstream physics-layer repairs. A parcel can participate at both stages.

After a restart, the campaign checks native interfaces before advancing the dynamics. A funded repair enters the warning log and cumulative ledger at the checkpoint time.
