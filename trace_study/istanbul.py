"""Istanbul NO2 case study (Supplementary Table 13).

The frozen arrays contain absolute errors, station means, availability and
network summaries. Daily errors average over initializations and calendars
after averaging the six European predictions. The municipal comparison is
restricted to days with >=18 matched hours in the two feeds.
"""

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

RADII = (5, 10)  # km
CAMPUS = (41.1018753, 28.9774081)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / Path("results/istanbul")


def write(name, columns, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def distances(origin, donors):
    """Great-circle distances in km from one site to all candidate donors."""
    lat, lon = np.radians(origin)
    x, y = np.radians(donors.T)
    a = (
        np.sin((x - lat) / 2) ** 2
        + np.cos(x) * np.cos(lat) * np.sin((y - lon) / 2) ** 2
    )
    return 12742 * np.arcsin(np.sqrt(a))


def design(data):
    """Reconstruct 2024 calendar eligibility and the gap to 1 January 2025."""
    edges = np.arange(29) * 366 // 28
    rng = np.random.default_rng(531028)
    rows = []
    for site, location, valid in zip(
        data["target_id"], data["target_latlon"], data["valid_2024"]
    ):
        windows = np.lib.stride_tricks.sliding_window_view(valid, 28)
        starts = np.flatnonzero(windows.all(axis=1))
        bins = [np.flatnonzero(valid[i:j]) + i for i, j in zip(edges[:-1], edges[1:])]
        if not len(starts) or any(len(days) == 0 for days in bins):
            continue
        stratified = np.column_stack([rng.choice(days, size=128) for days in bins])
        km = distances(location, data["donor_latlon"])
        rows.append(
            (
                site,
                len(starts),
                len(stratified),
                (366 - starts - 27).mean(),
                (366 - stratified[:, -1]).mean(),
                *(sum(km > r) for r in RADII),
            )
        )
    np.testing.assert_array_equal([row[0] for row in rows], data["site_id"])
    write(
        "design",
        "site consecutive_n stratified_n consecutive_gap_days stratified_gap_days "
        "donors_5km donors_10km",
        rows,
    )


def intervals(loss):
    """Resample 28-day circular blocks jointly across sites, plans and radii."""
    rng = np.random.default_rng(531025)
    draws = []
    valid = np.isfinite(loss[0, 0])
    np.testing.assert_array_equal(np.isfinite(loss), np.broadcast_to(valid, loss.shape))
    errors = np.nan_to_num(loss)
    for _ in range(10):  # 10,000 draws in bounded-memory batches
        start = rng.integers(0, 365, size=(1000, 14, 1))
        days = ((start + np.arange(28)) % 365).reshape(1000, -1)[:, :365]
        counts = np.zeros((1000, 365))
        np.add.at(counts, (np.arange(1000)[:, None], days), 1)
        n = valid @ counts.T
        if (n == 0).any():
            raise ValueError("A resample has no valid days for a station.")
        means = ((errors @ counts.T) / n).mean(axis=2)
        draws.append(100 * (1 - means[:, 1] / means[:, 0]))
    return np.quantile(np.hstack(draws), [0.025, 0.975], axis=1).T


def comparisons(data):
    # Axes: radius (5, 10), plan (consecutive, stratified), site, day.
    # The two source checks have an extra leading feed axis and no day axis.
    loss = data["daily_mae"]
    bounds = intervals(loss)
    obs = data["site_mean"].mean()
    rows = []
    for i, radius in enumerate(RADII):
        per_site = np.nanmean(loss[i], axis=-1)
        block, spread = per_site.mean(axis=1)
        shared = data["shared_site_mae"][:, i].mean(axis=-1)
        sensitivity = 100 * (1 - shared[:, 1] / shared[:, 0])
        rows.append(
            (
                radius,
                per_site.shape[1],
                np.isfinite(loss[i, 0]).sum(),
                obs,
                block,
                100 * block / obs,
                spread,
                100 * spread / obs,
                100 * (1 - spread / block),
                *bounds[i],
                (per_site[1] < per_site[0]).sum(),
                data["shared_days"].sum(),
                *sensitivity,
            )
        )
    write(
        "comparisons",
        "radius_km sites station_days mean_ug_m3 consecutive_mae_ug_m3 "
        "consecutive_pct stratified_mae_ug_m3 stratified_pct reduction_pct lower_pct "
        "upper_pct sites_improved shared_days eea_shared_reduction_pct "
        "municipal_shared_reduction_pct",
        rows,
    )


def campus(data):
    """Describe the external reference and draw the illustrative field plan."""
    km = distances(CAMPUS, data["donor_latlon"])
    rows = []
    for i, radius in enumerate(RADII):
        donors = np.flatnonzero(km > radius)
        nearest = donors[km[donors].argmin()]
        ref = data["reference"][i]  # 2025 daily medians outside the radius
        rows.append(
            (
                radius,
                len(donors),
                data["donor_id"][nearest],
                data["donor_name"][nearest],
                km[nearest],
                data["reporting"][i].min(),
                np.isfinite(ref).sum(),
                ref.mean(),
            )
        )
    write(
        "campus_reference",
        "radius_km candidates nearest_id nearest_name nearest_km "
        "fewest_reporting days mean_reference_ug_m3",
        rows,
    )

    # The 2027 field plan alone requires exactly four visits per weekday.
    first = date(2027, 1, 1)
    edges = np.arange(29) * 365 // 28
    rng = np.random.default_rng(531027)
    for _ in range(100_000):
        days = rng.integers(edges[:-1], edges[1:])
        if np.all(np.bincount((days + first.weekday()) % 7, minlength=7) == 4):
            dates = [first + timedelta(days=int(d)) for d in days]
            write("campus_plan", "interval date_utc", enumerate(dates, start=1))
            return
    raise RuntimeError("No weekday-balanced calendar found.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "data/istanbul/no2.npz", allow_pickle=False) as archive:
        data = dict(archive)
    design(data)
    comparisons(data)
    campus(data)


if __name__ == "__main__":
    main()
