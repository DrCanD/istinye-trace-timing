"""Run the offline analysis and check the manuscript's quantitative anchors."""

import csv
import json
import os
from pathlib import Path

# Small matrix products in the paired bootstrap are faster on one thread.
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from . import istanbul, primary, season, spring

OUT = Path(__file__).resolve().parents[1] / "results"


def rows(path):
    with (OUT / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    print(
        "Recomputing the European comparisons and paired time intervals...", flush=True
    )
    primary.main()
    decision = json.loads((OUT / "primary/decision.json").read_text(encoding="utf-8"))
    gain = decision["joint_reduction_pct"]
    lo, hi = decision["interval_pct_by_block_length"]["28"]
    if not decision["joint_test_passed"] or len(decision["supported_gases"]) != 4:
        raise ValueError("Primary decision does not match the frozen study")
    print(
        f"2025   Daily levels     {gain:6.2f}% reduction (95% interval {lo:.2f} to {hi:.2f}%)"
    )
    pooled = {
        r["metric"]: float(r["reduction_pct"])
        for r in rows("primary/comparisons.csv")
        if (r["year"], r["gas"], r["reference"], r["alternative"])
        == ("pooled", "joint", "consecutive", "stratified")
    }
    print(
        f"2023-2025   Daily levels {pooled['level']:.2f}%   Daily changes {pooled['change']:.2f}%"
    )
    np.testing.assert_allclose(
        [gain, lo, hi, pooled["level"], pooled["change"]],
        [8.19, 7.69, 8.70, 9.04, 0.90],
        atol=0.005,
        rtol=0,
    )
    spring.main()
    transfer = [float(r["mae_pooled"]) for r in rows("spring/transfer.csv")]
    np.testing.assert_allclose(transfer, [8.816, 8.830], atol=0.0005, rtol=0)
    season.main()
    scores = rows("season/calendars.csv")
    wins = 0
    for year in primary.YEARS:
        for target in season.SEASONS:
            alternatives = {
                r["calendar"]: float(r["reduction_pct"])
                for r in scores
                if (r["year"], r["gas"], r["target"]) == (str(year), "ALL", target)
            }
            if len(alternatives) != 5:
                raise ValueError("Incomplete calendar comparison")
            wins += int(max(alternatives, key=alternatives.get) == target)
    np.testing.assert_equal(wins, 11)
    print(f"Season-matched schedule ranked first in {wins} of 12 comparisons")
    istanbul.main()
    local = rows("istanbul/comparisons.csv")
    reductions = [float(r["reduction_pct"]) for r in local]
    np.testing.assert_allclose(reductions, [14.98, 14.90], atol=0.005, rtol=0)
    print(
        "Istanbul    "
        + "   ".join(f"{r['radius_km']} km {v:.2f}%" for r, v in zip(local, reductions))
    )
    print("Checks passed. Tables and supporting statistics are in results/.")


if __name__ == "__main__":
    main()
