# Verification of offline campaign evaluation

The portable regression tests in `tests/test_coupled_evaluation.py` use small generated campaign NetCDF files.

- A Julian leap-day window crosses a month boundary. Expected March precipitation is the duration-weighted mean of the two contributing pieces. Coverage of a missing surface current is tracked separately.
- A state scheduled at day 14 shares a boundary with the first daily snapshot. Missing subsequent days stay uncovered.
- A partial bottom layer straddles 100 m. Another shelf interface closes at the neighboring bed despite both columns containing that layer.
- Area-integrated concentration, ice extent, pressure-staggered wind jumps and upper-ocean isotherm depth have analytic checks. Adding bounded surface means selects that archive over the snapshot fluxes.
- Clipped time windows, unequal diagnostic intervals across restart, overlapping flux intervals and mismatched cell geography exercise file handling.

Run the focused tests and open the offline report using the [campaign evaluation guide](../../handoff/COUPLED_EVALUATION.md).
