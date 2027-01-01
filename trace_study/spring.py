"""Spring calendar diagnostics (Supplementary Table 5).

The spring and spread schedules share both autumn end dates. For each
station–gas record, the inputs average 20 paired sets and both endings.
Outcome-year conditions are used here only for retrospective diagnostics.
"""

import csv
from pathlib import Path

import numpy as np

YEARS = (2023, 2024, 2025)
GASES = ("NO2", "CO2", "CH4", "N2O")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / Path("results/spring")


def write(name, header, rows):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def by_gas(values, gas):
    """Each station has equal weight within its gas."""
    return np.stack([values[gas == g].mean(axis=0) for g in GASES])


def distances(data, gas):
    # Panel a uses the first five columns. The sixth counts usable days.
    # Panel b compares each campaign's mean local-minus-network offset
    # to the following year's mean before averaging absolute differences.
    rows = []
    for j, year in enumerate(YEARS):
        weather = by_gas(data["campaign"][j], gas).mean(axis=0)
        offset = by_gas(data["offset_gap"][j], gas)
        for k, plan in enumerate(("spring", "spread")):
            rows.append((year, plan, *weather[k, :5], *offset[:, k]))
    write(
        "distances",
        "year plan layer_m temperature_c speed_m_s vector_m_s origin_pp "
        "offset_no2_ug_m3 offset_co2_ppm offset_ch4_ppb offset_n2o_ppb",
        rows,
    )


def balance(data, gas):
    """Match weather and month distributions using their common mass."""
    # Axes: year, retained record, month, weather class, then plan for losses.
    # Each of 16 classes combines layer height, temperature, speed and an
    # Atlantic trajectory indicator. Cell totals preserve the weighted MAE.
    counts, totals = data["cell_n"], data["cell_sum"]
    shared = counts.min(axis=0)
    subset = gas[data["eligible"]]
    rows = []
    for year, n, total in zip(YEARS, counts, totals):
        month = shared.sum(axis=2, keepdims=True) / np.maximum(
            1, n.sum(axis=2, keepdims=True)
        )
        joint = shared / np.maximum(1, n)
        reductions = []
        for weight in (1, month, joint):
            mass = (n * weight).sum(axis=(1, 2))
            weighted = (total * np.asarray(weight)[..., None]).sum(axis=(1, 2))
            spring, spread = by_gas(weighted / mass[:, None], subset).T
            reductions.append(-100 * np.expm1(np.log(spread / spring).mean()))
        rows.append((year, len(subset), *reductions, n[joint > 0].sum()))
    write(
        "balance",
        "year records eligible_pct same_month_pct same_month_weather_pct "
        "days_with_weight",
        rows,
    )


def transfer(data):
    """Predict log error ratios with the target year and region both excluded."""
    gas, fold, site = np.tile(data["ids"], (len(YEARS), 1)).T
    region = np.char.add(np.where(gas == "NO2", "EEA:", "ICOS:"), fold)
    year = np.repeat(YEARS, len(data["ids"]))
    intercept = (gas[:, None] == GASES).astype(float)
    spring, spread = data["annual_mae"].reshape(-1, 2).T
    response = 100 * np.log(spread / spring)
    delta = np.diff(data["campaign"], axis=2).reshape(len(year), -1)
    rows = []
    for name, x in (
        ("usable_days", delta[:, -1:]),
        ("usable_days_and_distances", delta),
    ):
        prediction = np.full_like(response, np.nan)
        penalty = np.diag([0.0] * len(GASES) + [0.1] * x.shape[1])
        for y in YEARS:
            for group in np.unique(region):
                test = (year == y) & (region == group)
                train = (year != y) & (region != group) & ~np.isin(site, site[test])
                # Equal total weight per gas. Standardize on training rows only.
                weight = 1 / (intercept[train] @ intercept[train].sum(axis=0))
                weight /= weight.sum()
                mean = weight @ x[train]
                sd = np.sqrt(weight @ (x[train] - mean) ** 2)
                sd[sd < 1e-12] = 1
                design = np.column_stack((intercept, (x - mean) / sd))
                left = design[train].T * weight
                beta = np.linalg.solve(
                    left @ design[train] + penalty, left @ response[train]
                )
                prediction[test] = design[test] @ beta
        errors = np.abs(prediction - response)
        scores = [by_gas(errors[year == y], gas[year == y]).mean() for y in YEARS]
        rows.append((name, *scores, np.mean(scores)))
    write("transfer", "predictors mae_2023 mae_2024 mae_2025 mae_pooled", rows)


def offset_contribution(data, gas):
    """Split the 2023 increase in error into offset and residual contributions."""
    # The frozen penalty is MAE minus MAE after subtracting the median
    # signed error separately for each station, schedule and initialization.
    spring, spread = by_gas(data["annual_mae"][0], gas).T
    change = by_gas(data["penalty_change_2023"], gas)
    log_ratio = np.log(spread / spring)
    scale = np.divide(
        log_ratio, spread - spring, out=1 / spring, where=spread != spring
    )
    # Allocate each gas's log ratio, then convert to additive percentage points.
    mean = log_ratio.mean()
    factor = np.expm1(mean) / mean if mean else 1
    increase = 100 * np.expm1(mean)
    offset = 100 * factor * (scale * change).mean()
    write(
        "offset",
        "year increase_pct offset_pp residual_pp offset_share_pct",
        [(2023, increase, offset, increase - offset, 100 * offset / increase)],
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "data/spring/diagnostics.npz", allow_pickle=False) as archive:
        data = dict(archive)
    gas = data["ids"][:, 0]
    distances(data, gas)
    balance(data, gas)
    transfer(data)
    offset_contribution(data, gas)


if __name__ == "__main__":
    main()
