"""Replay one two-grid checkpoint across CPU layouts and compare final native fields."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from tools.profile_resident_coupled import differences
from workflows.coupled import campaign as c
from workflows.coupled import multiresolution


def final_state(directory):
    path = c.latest_checkpoint(directory, expected_format=multiresolution.restart.FORMAT)
    payload = c.read_checkpoint(path)
    # Execution fingerprints and scalar reductions are layout-dependent.
    # Keep all native fields, cached physics, clocks and final surface fluxes.
    del payload["fingerprint"], payload["ledger"]
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--radiation-data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, nargs="+", required=True, help="Total budgets to compare")
    parser.add_argument("--coupled-workers", type=int, choices=(2, 4, 8), nargs="+", default=[2])
    parser.add_argument("--halo", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1, help="Initial intervals excluded from timing")
    parser.add_argument("--intervals", type=int, default=2, help="Consecutive measured intervals")
    args = parser.parse_args(argv)
    if args.intervals < 1 or args.warmup < 0 or args.halo < 2:
        parser.error("use positive intervals, nonnegative warmup and halo >= 2")
    if any(n < w or n % w for n in args.threads for w in args.coupled_workers):
        parser.error("each thread budget must be divisible by every worker count")
    args.output.mkdir(parents=True)
    common = ["--resume", str(args.resume), "--source", str(args.source),
              "--steps", str(args.warmup + args.intervals)]
    if args.radiation_data:
        common += ["--radiation-data", str(args.radiation_data)]
    results = []
    for n in args.threads:
        reference = None
        for workers in (0, *args.coupled_workers):
            directory = args.output / f"threads-{n}-workers-{workers}"
            layout = ["--no-resident-coupled"]
            if workers:
                layout = ["--resident-coupled", "--coupled-workers", str(workers), "--halo", str(args.halo)]
            multiresolution.main(common + layout + ["--output", str(directory), "--threads", str(n)])
            with (directory / "timing.csv").open() as stream:
                times = [float(row["advance_wall_s"]) for row in csv.DictReader(stream)][args.warmup:]
            if len(times) != args.intervals:
                raise RuntimeError(f"incomplete timing data in {directory}")
            if not workers:
                reference = final_state(directory)
                baseline = mean(times)
                changes = []
            else:
                changes = list(differences(reference, final_state(directory)))
            results.append(dict(threads=n, workers=workers, advance_s=times, mean_s=mean(times),
                                speedup=baseline / mean(times), field_differences=changes))
            c.atomic_json(args.output / "summary.json", results)
            print(f"{n} threads, {workers} workers, {mean(times):.3f} s/interval, "
                  f"{baseline / mean(times):.3f}x, {len(changes)} differing fields", flush=True)


if __name__ == "__main__":
    main()
