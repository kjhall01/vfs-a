"""Generate a local evaluation report from standard VFS coupled campaign output."""

import argparse
import tempfile
from pathlib import Path

from .campaign import run_evaluation
from .graphics import plots, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="campaign output directory")
    parser.add_argument("--output", type=Path, help="report directory (default: RUN/evaluation)")
    parser.add_argument("--start-day", type=float, help="first model day to include")
    parser.add_argument("--end-day", type=float, help="last model day to include")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    if not run.is_dir():
        parser.error(f"run directory does not exist: {run}")
    dest = (args.output or run / "evaluation").resolve()
    if dest in (run, *run.parents) or any(
        dest.is_relative_to(run / k) for k in ["snapshots", "averages", "restarts", "history"]
    ):
        parser.error("choose a report directory separate from campaign inputs")
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {run} …", flush=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        info, df, metrics, events, monthly = run_evaluation(run, stage, args.start_day, args.end_day)
        figures = plots(stage, info, df, metrics, monthly)
        report(stage, info, df, metrics, events, monthly, figures)
        for path in sorted(stage.iterdir(), key=lambda p: p.name == "index.html"):
            path.replace(dest / path.name)
    print(dest / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
