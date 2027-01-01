"""Paired campaign comparisons for Table 1, Figure 2 and Supplementary Tables 2–4.

Rows follow the eligible subset of records.csv. Daily arrays have axes (station–gas record, arm, date)
and contain absolute errors averaged over schedules and initializations. The
change errors were computed after differencing predictions and observations
on adjacent dates. A missing day remains in place in every arm.
"""

import csv
import json
from pathlib import Path

import numpy as np

from . import design


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "primary"
OUT = ROOT / "results" / "primary"
YEARS = (2023, 2024, 2025)
UNITS = {"NO2": "ug/m3", "CO2": "ppm", "CH4": "ppb", "N2O": "ppb"}
DRAWS = 10_000

# Each contrast is (reference, alternative). The first two arms are TRACE.
BASIC = ("consecutive", "stratified")
LEVEL = (*BASIC, "consecutive_matched_end")
EXTRA = (
    "quarterly",
    "random",
    "weighted_consecutive",
    "weighted_stratified",
    "trees_ridge_consecutive",
    "trees_ridge_stratified",
    "offset_consecutive",
    "offset_stratified",
    "weather",
    "risk",
    "combined",
    "external",
)
SECONDARY = (
    ("consecutive", "quarterly"),
    ("consecutive", "random"),
    ("weighted_consecutive", "weighted_stratified"),
    ("trees_ridge_consecutive", "trees_ridge_stratified"),
    ("offset_consecutive", "offset_stratified"),
    ("stratified", "weather"),
    ("stratified", "risk"),
    ("stratified", "combined"),
    ("weighted_stratified", "stratified"),
    ("trees_ridge_stratified", "stratified"),
    ("offset_stratified", "stratified"),
    ("external", "stratified"),
)


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def by_gas(values, gas):
    """Give each station equal weight within its gas."""
    return np.stack([values[gas == g].mean(axis=0) for g in UNITS])


def joint(ratios):
    return np.exp(np.log(ratios).mean(axis=0))


def reduction(ratio):
    return 100 * (1 - ratio)


def resample(errors, gas, seed=240028, block=28):
    """Paired circular time blocks shared by all records and arms in a year."""
    n, arms, days = errors.shape
    starts = np.random.default_rng(seed).integers(days, size=(DRAWS, -(-days // block)))
    draws = (starts[:, :, None] + np.arange(block)) % days
    # Trim the final block to the original calendar length.
    weights = np.stack(
        [np.bincount(row, minlength=days) for row in draws.reshape(DRAWS, -1)[:, :days]]
    ).astype(float)
    del draws
    valid = np.isfinite(errors[:, 0])
    count = valid.astype(float) @ weights.T
    if np.any(count == 0):
        raise ValueError("Empty station record in a time resample")
    draws_by_gas = []
    for g in UNITS:
        mask = gas == g
        values = np.nan_to_num(errors[mask]).reshape(-1, days) @ weights.T
        values = values.reshape(-1, arms, DRAWS)
        values /= count[mask, None]
        draws_by_gas.append(values.mean(axis=0))
    return np.stack(draws_by_gas)


def panels(db, metric, include_alternatives):
    """Return named daily losses and the contrasts evaluated on them."""
    if metric == "change":
        return db["change"], BASIC, [BASIC]

    losses = [db["level"]]
    names = list(LEVEL)
    pairs = [BASIC, (LEVEL[0], LEVEL[2]), (LEVEL[2], LEVEL[1])]
    for season, delay in (("summer", 21), ("spring", 49)):
        # Four cells cross concentrated/spread with early/late final visits.
        x = db[season]
        losses.extend([(x[:, :2] + x[:, 2:]) / 2, (x[:, ::2] + x[:, 1::2]) / 2])
        pairs.extend(
            [
                (f"early_{delay}", f"late_{delay}"),
                (f"{season}_concentrated", f"{season}_spread"),
            ]
        )
        names.extend(pairs[-2] + pairs[-1])
    losses.append(db["long_delay"])
    pairs.append(("early_168", "late_168"))
    names.extend(pairs[-1])
    if include_alternatives:
        losses.append(db["alternatives"])
        names.extend(EXTRA)
        pairs.extend(SECONDARY)
    return np.concatenate(losses, axis=1), names, pairs


def comparison(year, metric, names, pair, gas, count, observed, station_mae, draws):
    a, b = (names.index(name) for name in pair)
    reference, alternative = by_gas(station_mae[:, [a, b]], gas).T
    baseline = by_gas(observed, gas)
    wins = station_mae[:, b] < station_mae[:, a] - 1e-10
    ratios = alternative / reference
    sampled = draws[:, b] / draws[:, a]
    for i, name in enumerate((*UNITS, "joint")):
        combined = name == "joint"
        use = np.ones(gas.size, dtype=bool) if combined else gas == name
        ratio = joint(ratios) if combined else ratios[i]
        distribution = joint(sampled) if combined else sampled[i]
        lo, hi = np.quantile(reduction(distribution), [0.025, 0.975])
        yield dict(
            year=year,
            metric=metric,
            reference=pair[0],
            alternative=pair[1],
            gas=name,
            unit=UNITS.get(name, ""),
            records=use.sum(),
            days=count[use].sum(),
            reference_mae="" if combined else reference[i],
            reference_pct="" if combined else 100 * reference[i] / baseline[i],
            alternative_mae="" if combined else alternative[i],
            alternative_pct="" if combined else 100 * alternative[i] / baseline[i],
            improved=wins[use].sum(),
            ratio=ratio,
            reduction_pct=reduction(ratio),
            low_pct=lo,
            high_pct=hi,
        )


def primary_test(db, records, draws):
    """Apply the prespecified gate before assessing individual gases."""
    gas, group, station = records.T
    errors = db["level"][:, :2]
    mae = np.nanmean(errors, axis=-1)
    reference, alternative = by_gas(mae, gas).T
    ratio = alternative / reference
    sampled = draws[:, 1] / draws[:, 0]
    regions = np.char.add(np.where(gas == "NO2", "EEA/", "ICOS/"), group)
    omitted = {}
    for region in np.unique(regions):
        keep = regions != region
        ref, alt = by_gas(mae[keep], gas[keep]).T
        omitted[str(region)] = float(joint(alt / ref))
    passed = bool(
        np.quantile(joint(sampled), 0.975) < 1
        and np.all(ratio < 1)
        and max(omitted.values()) < 1
    )
    upper = np.quantile(sampled, 0.99375, axis=1) if passed else []
    intervals = {}
    for block in (14, 28, 56):
        boot = draws if block == 28 else resample(errors, gas, block=block)
        gain = reduction(joint(boot[:, 1] / boot[:, 0]))
        intervals[block] = np.quantile(gain, [0.025, 0.975]).tolist()
    result = {
        "joint_ratio": float(joint(ratio)),
        "joint_reduction_pct": float(reduction(joint(ratio))),
        "interval_pct_by_block_length": intervals,
        "ratio_omitting_each_region": omitted,
        "joint_test_passed": passed,
        "ratio_upper_99.375": dict(zip(UNITS, map(float, upper))),
        "supported_gases": [g for g, limit in zip(UNITS, upper) if limit < 1],
        "mean_usable_days": dict(zip(BASIC, db["usable_days"].mean(axis=0).tolist())),
    }
    (OUT / "decision.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    save(
        "records_2025.csv",
        [
            dict(
                gas=g,
                station=s,
                region=r,
                consecutive_mae=c,
                stratified_mae=t,
                reduction_pct=reduction(t / c),
            )
            for g, s, r, (c, t) in zip(gas, station, regions, mae)
        ],
    )


def matched_counts(data, gas):
    """S4. Each matched pair contains consecutive and stratified station MAEs.

    For each minimum, shared usable-day counts were weighted by their frequency
    in stratified schedules. The pooled comparison retains only records with
    both estimates in all three years. The final row requires a shared valid
    last measurement, with consecutive blocks restricted to matched end dates.
    """
    rows = []
    for i, minimum in enumerate((2, 21, 28, "valid_final")):
        if minimum == "valid_final":
            losses = np.stack([db["valid_final"] for db in data.values()])
        else:
            losses = np.stack([db["matched"][:, i] for db in data.values()])
        use = np.isfinite(losses).all(axis=2)
        for year, mae, keep in zip(
            (*YEARS, "pooled"), (*losses, losses.mean(axis=0)), (*use, use.all(axis=0))
        ):
            ref, alt = by_gas(mae[keep], gas[keep]).T
            rows.append(
                dict(
                    condition=minimum,
                    year=year,
                    records=keep.sum(),
                    reduction_pct=reduction(joint(alt / ref)),
                )
            )
    save("matched.csv", rows)


def events(db, gas):
    """S2c. Sign accuracy excludes zero changes. Large pairs meet the
    station-specific 95th percentile of absolute observed changes.
    """
    rows = []
    for name in UNITS:
        series = db["events"][gas == name]
        hit, _, large_hit, mae, baseline, gap = series.mean(axis=0)
        rows.append(
            dict(
                gas=name,
                unit=UNITS[name],
                sign_accuracy_pct=hit,
                large_pairs=int(series[:, 1].sum()),
                large_accuracy_pct=large_hit,
                large_mae=mae,
                large_mae_pct=100 * mae / baseline,
                magnitude_gap=gap,
            )
        )
    save("events.csv", rows)


def main():
    candidates, records = design.cohort()
    gas, _, station = records.T
    if (
        len(set(zip(gas, station))) != 114
        or len(set(station)) != 66
        or [(gas == g).sum() for g in UNITS] != [25, 38, 37, 14]
    ):
        raise ValueError("Unexpected station cohort")
    data = {}
    for year in YEARS:
        with np.load(DATA / f"{year}.npz", allow_pickle=False) as archive:
            data[year] = dict(archive)

    OUT.mkdir(parents=True, exist_ok=True)
    design.audit(candidates, records, data)
    rows = []
    for metric in ("level", "change"):
        means, counts, denominators, pool = [], [], [], []
        for year, db in data.items():
            errors, names, pairs = panels(db, metric, year == 2025)
            valid = np.isfinite(db["level"][:, 0])
            if (
                valid.shape != (114, 365 + (year == 2024))
                or valid.sum(axis=1).min() < 275
            ):
                raise ValueError(f"Invalid date coverage in {year}")
            if metric == "change":
                valid = valid[:, 1:] & valid[:, :-1]
            if (
                np.isinf(errors).any()
                or (errors < 0).any()
                or not np.all(np.isfinite(errors) == valid[:, None])
            ):
                raise ValueError(f"Unpaired or invalid {metric} errors in {year}")

            mae = np.nanmean(errors, axis=-1)
            n = valid.sum(axis=1)
            observed = db[metric + "_mean"]
            boot = resample(errors, gas)
            for pair in pairs:
                rows.extend(
                    comparison(year, metric, names, pair, gas, n, observed, mae, boot)
                )
            if (year, metric) == (2025, "level"):
                primary_test(db, records, boot)

            # Preserve annual draws. Pool with independent random streams per
            # year, averaging MAEs over years before forming gas-specific ratios.
            if year == 2023:
                common_names, common_pairs = names, pairs
            common = slice(0, len(common_names))
            means.append(mae[:, common])
            counts.append(n)
            denominators.append(observed)
            pool.append(resample(errors[:, common], gas, seed=310028 + year))

        for pair in common_pairs:
            rows.extend(
                comparison(
                    "pooled",
                    metric,
                    common_names,
                    pair,
                    np.tile(gas, len(YEARS)),
                    np.concatenate(counts),
                    np.concatenate(denominators),
                    np.concatenate(means),
                    np.mean(pool, axis=0),
                )
            )
    save("comparisons.csv", rows)
    matched_counts(data, gas)
    events(data[2025], gas)


if __name__ == "__main__":
    main()
