"""Assemble results/results.csv from whatever cells are already cached.

The matrix runner only writes the consolidated CSV when the whole run finishes.
This tool rebuilds the CSV from results/cache/*.json at any time, so the run can
be analysed/reported mid-flight or after an interruption without re-computing.

Run:  python scripts/assemble_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from common.config import RESULTS_DIR  # noqa: E402

CACHE_DIR = RESULTS_DIR / "cache"


def main() -> int:
    rows = []
    for p in sorted(CACHE_DIR.glob("*.json")):
        try:
            with open(p, "r", encoding="utf-8") as fh:
                obj = json.load(fh)
            if "row" in obj:
                rows.append(obj["row"])
        except Exception as exc:  # noqa: BLE001 - skip partially-written files
            print(f"  [skip] {p.name}: {type(exc).__name__}")
    if not rows:
        print("No cached cells found.")
        return 1

    df = pd.DataFrame(rows)
    # Drop stray smoke-test cells: they share (model, subset_N, seed) with the
    # full run but used fewer epochs. Keep the longest run per cell key.
    before = len(df)
    df = (df.sort_values("epochs_run")
            .drop_duplicates(subset=["model", "subset_N", "seed"], keep="last")
            .reset_index(drop=True))
    if before != len(df):
        print(f"  (deduped {before - len(df)} stray/smoke duplicate cells)")
    out = RESULTS_DIR / "results.csv"
    df.to_csv(out, index=False)

    # Quick completeness summary by model family.
    df["fam"] = df["model"].str.extract(r"^(gcn|gin|qgnn)")
    by_fam = df.groupby("fam").size()
    print(f"Assembled {len(df)} cells -> {out.relative_to(ROOT)}")
    print("By family:")
    for fam, n in by_fam.items():
        print(f"  {fam:5s}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
