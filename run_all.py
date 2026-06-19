"""Single reproducible entry point: audit -> data -> matrix -> plots -> report.

Usage:
  python run_all.py                 # full study (smoke-validates first)
  python run_all.py --profile smoke # fast end-to-end validation only
  python run_all.py --skip-audit    # reuse existing config/auto_config.yaml

Each stage is its own script/module so stages can also be run individually
(see scripts/ and experiments/). Results are cached, so re-running is cheap.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(cmd: list[str], desc: str) -> None:
    print("\n" + "#" * 72)
    print(f"# {desc}")
    print("#" * 72)
    result = subprocess.run([PY, "-u"] + cmd, cwd=str(ROOT))
    if result.returncode != 0:
        raise SystemExit(f"Stage failed ({desc}): exit {result.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["full", "smoke"], default="full")
    ap.add_argument("--skip-audit", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true",
                    help="skip the smoke validation before the full matrix")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel worker processes for the matrix "
                         "(cell-level; try ~10 on a many-core CPU)")
    args = ap.parse_args()

    if not args.skip_audit:
        run(["scripts/00_hardware_audit.py"], "Phase 0 — hardware audit")
        run(["scripts/00b_verify_stack.py"], "Phase 0 — verify quantum stack")
    run(["scripts/01_build_data.py"], "Phase 1 — build data")

    jobs = ["--jobs", str(args.jobs)]
    # Always smoke-validate the pipeline before a full launch.
    if args.profile == "full" and not args.skip_smoke:
        run(["experiments/run.py", "--profile", "smoke"] + jobs,
            "Phase 4 — smoke matrix (validation)")

    run(["experiments/run.py", "--profile", args.profile] + jobs,
        f"Phase 4 — {args.profile} experiment matrix")

    csv = "results/results_smoke.csv" if args.profile == "smoke" else "results/results.csv"
    run(["experiments/analyze.py", "--csv", csv], "Phase 5 — plots & summary")
    if args.profile == "full":
        run(["experiments/report.py"], "Phase 5 — REPORT.md")

    print("\nAll stages complete. See results/ and REPORT.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
