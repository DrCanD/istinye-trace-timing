"""Reproduce the five-visit comparisons from frozen 2023–2025 error panels.

Calendar axes follow the order DJF, MAM, JJA, SON, BAL. End dates are early,
then late. A positive reduction means a lower MAE than the stated reference.

Each input holds record IDs (gas, omitted region, station), zero-based campaign
dates in the prior year and paired-day availability. The 'loss' array contains
MAEs by record, repetition, calendar, end and target season. 'daily' contains
absolute errors averaged over eligible repetitions, retaining the day axis for
block resampling. Both arrays average errors over three model initializations.
"""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
YEARS = (2023, 2024, 2025)
POOL = "2023-2025"
GASES = ("NO2", "CO2", "CH4", "N2O")
UNITS = ("ug/m3", "ppm", "ppb", "ppb")
SEASONS = ("DJF", "MAM", "JJA", "SON")
ARMS = (*SEASONS, "BAL")
DRAWS = 10_000


def months(year):
    dates = np.arange(str(year), str(year + 1), dtype="datetime64[D]")
    return dates.astype("datetime64[M]").astype(int) % 12 + 1


def load_panels():
    """Check planned weeks, shared final dates and eligibility before scoring."""
    panels = {}
    for year in YEARS:
        with np.load(
            ROOT / "data" / "season" / f"panel_{year}.npz", allow_pickle=False
        ) as src:
            p = panels[year] = dict(src)
        dates, valid = p["dates"], p["valid"]
        np.testing.assert_equal(dates.shape, (32, 5, 2, 28))
        np.testing.assert_equal(valid.shape, (114, 32, 5, 2, 28))
        np.testing.assert_array_equal(p["ids"], panels[2023]["ids"])
        np.testing.assert_array_equal(dates[:, :, 0, :27], dates[:, :, 1, :27])
        np.testing.assert_array_equal(valid[:, :, :, 0, :27], valid[:, :, :, 1, :27])
        np.testing.assert_equal(np.diff(dates[..., -1], axis=2), 21)
        np.testing.assert_equal(np.ptp(dates[..., -1], axis=1), 0)
        np.testing.assert_equal(np.ptp(valid[..., -1].astype(int), axis=2), 0)
        np.testing.assert_equal(np.sum(np.diff(dates) > 1, axis=3), 4)
        np.testing.assert_equal((np.diff(dates) > 0).all(), True)
        for weekday in range(7):
            counts = (dates % 7 == weekday).sum(axis=-1)
            np.testing.assert_equal(np.ptp(counts, axis=(1, 2)), 0)
        np.testing.assert_equal((dates >= 0).all(), True)
        month = months(year - 1)[dates]
        np.testing.assert_equal(month[..., -1], 12)
        np.testing.assert_equal((month[..., :-1] < 12).all(), True)
        period = month % 12 // 3
        for i in range(4):
            np.testing.assert_equal(period[:, i, :, :27], i)
            np.testing.assert_equal((period[:, 4] == i).sum(-1), 7)
        p["paired"] = valid[:, :, 0, :, -1].all(-1)
        p["complete"] = valid.all(axis=(2, 3, 4))
    common = np.logical_and.reduce([p["paired"] for p in panels.values()])
    keep = common.any(axis=1)
    for p in panels.values():
        np.testing.assert_array_equal(p["common"], common)
        expected = keep[:, None] & p["present"]
        np.testing.assert_equal(
            np.isfinite(p["daily"]),
            np.broadcast_to(expected[:, None, None], p["daily"].shape),
        )
    ids = panels[2023]["ids"][keep]
    np.testing.assert_equal(
        (len(ids), len(set(ids[:, 2])), int(common.sum())), (107, 63, 2835)
    )
    return panels, ids, keep


def by_gas(values, ids):
    """Each record has equal weight within its gas."""
    return np.stack([values[ids[:, 0] == gas].mean(axis=0) for gas in GASES])


def geometric(ratios):
    return np.exp(np.log(ratios).mean(axis=-1))


def changes(ratios):
    """Append the joint four-gas result before converting ratios to reductions."""
    return 100 * (1 - np.concatenate([ratios, geometric(ratios)[..., None]], axis=-1))


def replicate_mean(values, mask):
    counts = mask.sum(axis=1, keepdims=True)
    weights = mask / np.maximum(counts, 1)
    return np.einsum("ir,ir...->i...", weights, values)


def block_weights(year, days):
    """One shared sequence of circular 28-day blocks per draw and year."""
    rng = np.random.default_rng(330028 + year)
    starts = rng.integers(days, size=(DRAWS, (days + 27) // 28))
    dates = ((starts[..., None] + np.arange(28)) % days).reshape(DRAWS, -1)
    return np.stack(
        [np.bincount(d, minlength=days) for d in dates[:, :days]], axis=1
    ).astype(float)


def evaluate(year, p, ids, keep):
    """Return point, geographic omissions and time draws, in that order.

    Each sample has axes gas, target period (four seasons and full year),
    calendar and final visit. The full year weights all valid days equally.
    """
    daily = p["daily"][keep]
    season = months(year) % 12 // 3
    weights = block_weights(year, len(season))
    observed = p["target"][keep]
    counts = np.stack(
        [p["present"][keep][:, season == s].sum(1) for s in range(4)], axis=1
    )
    full = (observed * counts).sum(1) / counts.sum(1)
    targets = by_gas(np.column_stack([observed, full]), ids)
    point = np.empty((len(ids), 5, 5, 2))
    boot = np.empty((DRAWS, 4, 5, 5, 2))
    for s in range(5):
        days = season == s if s < 4 else np.ones_like(season, dtype=bool)
        block = daily[..., days]
        point[:, s] = np.nanmean(block, axis=-1)
        valid = np.isfinite(block[:, 0, 0]).astype(float)
        values = np.nan_to_num(block).reshape(-1, days.sum())
        for first in range(0, DRAWS, 1000):
            batch = slice(first, first + 1000)
            w = weights[days, batch]
            n = valid @ w
            # Propagate empty series as NaN so each contrast keeps its cohort.
            n[n == 0] = np.nan
            means = (values @ w).reshape(len(ids), 5, 2, -1) / n[:, None, None]
            boot[batch, :, s] = by_gas(means, ids).transpose(3, 0, 1, 2)
    # The separate replicate-level seasonal panel must reproduce the daily MAEs.
    repeated = replicate_mean(p["loss"], p["common"])[keep]
    np.testing.assert_allclose(
        point[:, :4], np.moveaxis(repeated, -1, 1), atol=1e-10, rtol=0
    )
    # The same ICOS cell is omitted for all gases. NO2 has distinct region IDs.
    samples = [by_gas(point, ids)]
    for group in np.unique(ids[:, 1]):
        use = ids[:, 1] != group
        samples.append(by_gas(point[use], ids[use]))
    return np.concatenate([np.stack(samples), boot]), targets


def estimate(column):
    point, omitted, draws = column[0], column[1:-DRAWS], column[-DRAWS:]
    draws = draws[np.isfinite(draws)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(
        reduction_pct=point,
        low95_pct=low,
        high95_pct=high,
        draws=len(draws),
        omit_group_min_pct=omitted.min(),
        omit_group_max_pct=omitted.max(),
    )


def summarize(tables, year, sample, target):
    """Tables 6–10 and 12. Average MAEs before taking ratios."""
    mean = sample.mean(-1)
    ratios = mean / mean[..., -1:]
    for i, period in enumerate((*SEASONS, "year")):
        effects = changes(ratios[:, :, i].transpose(0, 2, 1))
        for j, arm in enumerate(ARMS):
            for g, gas in enumerate((*GASES, "ALL")):
                row = dict(year=year, target=period, calendar=arm, gas=gas)
                if g < 4:
                    mae = mean[0, g, i, j]
                    row.update(
                        unit=UNITS[g],
                        observed=target[g, i],
                        mae=mae,
                        mae_pct=100 * mae / target[g, i],
                    )
                row.update(estimate(effects[:, j, g]))
                tables["calendars"].append(row)

    focused = mean[:, :, :4, :4]
    match = focused.diagonal(axis1=-2, axis2=-1)
    other = (focused.sum(-1) - match) / 3
    ends = sample[:, :, :4].mean(axis=3)
    for term, ratio in (
        ("match_vs_balanced", match / mean[:, :, :4, 4]),
        ("match_vs_other_three", match / other),
        ("late_vs_early", ends[..., 1] / ends[..., 0]),
    ):
        for s, period in enumerate((*SEASONS, "equal_seasons")):
            effect = changes(ratio[..., s] if s < 4 else geometric(ratio))
            for g, gas in enumerate((*GASES, "ALL")):
                tables["contrasts"].append(
                    dict(
                        year=year,
                        target=period,
                        contrast=term,
                        gas=gas,
                        **estimate(effect[:, g]),
                    )
                )


def availability(tables, panels):
    """Table 11a. Match the outcomes across calendars within each cohort."""
    pooled = {}
    for year, p in panels.items():
        for basis, mask in (
            ("common", p["common"]),
            ("planned", np.ones_like(p["common"])),
            ("paired", p["paired"]),
            ("complete", p["complete"]),
        ):
            use = mask.any(1)
            scores = replicate_mean(p["loss"].mean(3), mask)[use]
            mae = by_gas(scores, p["ids"][use])
            if basis in ("common", "planned"):
                pooled.setdefault(basis, []).append(mae)
            report_cohort(tables, year, basis, mask, mae)
    common = panels[2023]["common"]
    for basis, values in pooled.items():
        mask = common if basis == "common" else np.ones_like(common)
        report_cohort(tables, POOL, basis, mask, np.mean(values, axis=0))


def report_cohort(tables, year, basis, mask, mae):
    ratios = mae / mae[:, 4:5]
    reductions = changes(ratios.transpose(1, 2, 0))[..., -1]
    for s, period in enumerate(SEASONS):
        tables["coverage"].append(
            dict(
                year=year,
                cohort=basis,
                target=period,
                records=mask.any(1).sum(),
                sets=mask.sum(),
                reduction_pct=reductions[s, s],
                rank=1 + (reductions[:, s] > reductions[s, s]).sum(),
                equal_seasons_pct=100 * (1 - geometric(np.diag(1 - reductions / 100))),
            )
        )


def robustness(tables, panels, ids, keep):
    """Table 11b. Drop one repetition across all sites and years at a time."""
    mask = panels[2023]["common"][keep]
    loss = np.mean([p["loss"][keep] for p in panels.values()], axis=0)
    loss = np.moveaxis(loss, -1, 2)  # record, repetition, target season, calendar, end
    paired = replicate_mean(loss, mask)
    average = paired.mean(-1)
    ends = by_gas(paired, ids)
    for s, period in enumerate(SEASONS):
        ratios = ends[:, s, s] / ends[:, s, 4]
        early, late = changes(ratios.T)[:, -1]
        omitted = []
        for j in range(mask.shape[1]):
            use = mask.copy()
            use[:, j] = False
            mae = by_gas(replicate_mean(loss[:, :, s].mean(-1), use), ids)
            omitted.append(changes(mae[:, s] / mae[:, 4])[-1])
        tables["robustness"].append(
            dict(
                target=period,
                early_pct=early,
                late_pct=late,
                omit_repetition_min_pct=min(omitted),
                omit_repetition_max_pct=max(omitted),
                improved=(average[:, s, s] < average[:, s, 4]).sum(),
                records=len(ids),
            )
        )


def recency(tables, panels, ids, keep):
    """Table 11c. Use the same records across years for each period."""
    for name, start, end in (
        ("Jan-Feb", 1, 2),
        ("Mar-May", 3, 5),
        ("Jun-Aug", 6, 8),
        ("Sep-Nov", 9, 11),
        ("Dec", 12, 12),
    ):
        scores = {}
        for year, p in panels.items():
            month = months(year)
            x = p["daily"][keep][..., (month >= start) & (month <= end)]
            n = np.isfinite(x[:, 0, 0]).sum(1)
            scores[year] = (
                np.nansum(x, axis=-1).mean(1) / np.where(n > 0, n, np.nan)[:, None]
            )
        scores[POOL] = np.mean(list(scores.values()), axis=0)
        use = np.isfinite(scores[POOL][:, 0])
        for year, values in scores.items():
            early, late = by_gas(values[use], ids[use]).T
            tables["recency"].append(
                dict(
                    year=year,
                    target=name,
                    records=use.sum(),
                    reduction_pct=changes(late / early)[-1],
                )
            )


def main():
    panels, ids, keep = load_panels()
    tables = {
        name: []
        for name in ("calendars", "contrasts", "coverage", "robustness", "recency")
    }
    pool = []
    for year, panel in panels.items():
        sample, target = evaluate(year, panel, ids, keep)
        summarize(tables, year, sample, target)
        pool.append((sample, target))
    summarize(tables, POOL, *(np.mean(column, axis=0) for column in zip(*pool)))
    availability(tables, panels)
    robustness(tables, panels, ids, keep)
    recency(tables, panels, ids, keep)

    joint = [
        row
        for row in tables["contrasts"]
        if row["year"] == POOL
        and row["target"] == "equal_seasons"
        and row["gas"] == "ALL"
    ]
    np.testing.assert_equal([r["draws"] for r in joint], [7547] * 3)
    np.testing.assert_allclose(
        [r["reduction_pct"] for r in joint], [3.03, 7.91, 0.05], atol=0.005, rtol=0
    )
    out = ROOT / "results" / "season"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()
                    }
                )
    print(
        f"Seasonal match {joint[0]['reduction_pct']:.2f}% | Later final visit {joint[2]['reduction_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
