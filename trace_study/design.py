"""Reconstruct the European cohort and audit the primary design (Table S1)."""

import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA.parent / "results" / "primary"


def dates(n_days):
    """Zero-based dates for every four-week block and 128 stratified draws."""
    edges = np.arange(29) * n_days // 28
    consecutive = np.arange(n_days - 27)[:, None] + np.arange(28)
    stratified = np.random.default_rng(281303).integers(
        edges[:-1], edges[1:], (128, 28)
    )
    return consecutive, stratified


def check_references(records):
    """Check the frozen target-to-donor lists, including the ICOS buffer."""
    for gas in np.unique(records[:, 0]):
        group, site, lat, lon = records[records[:, 0] == gas, 1:5].T
        lat, lon = np.radians(lat.astype(float)), np.radians(lon.astype(float))
        xyz = np.column_stack(
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        )
        km = 12742 * np.arcsin(np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1) / 2)
        for i, source in enumerate(records[records[:, 0] == gas, -1]):
            if not source:
                continue
            blocked = group == group[i]
            if gas != "NO2":
                blocked = blocked | (km[blocked].min(0) < 100)
            pool = np.flatnonzero(~blocked)
            if gas != "NO2":
                pool = pool[np.argsort(km[i, pool])[:5]]
            if set(site[pool]) != set(source.split("|")):
                raise ValueError(f"Unexpected {gas} references for {site[i]}")


def cohort():
    with (DATA / "primary" / "records.csv").open(encoding="utf-8", newline="") as file:
        rows = np.array(list(csv.reader(file))[1:])
    check_references(rows)
    candidates = rows[rows[:, 6] != ""]
    hours, months, days = candidates[:, 6:9].astype(int).T
    ok = (hours >= 0.75 * 8760) & (months >= 9) & (days >= 275)
    if (len(rows), len(candidates), len(set(candidates[:, 2])), ok.sum()) != (
        139,
        121,
        68,
        114,
    ):
        raise ValueError("Unexpected screening cohort")
    return candidates[:, :3], candidates[ok, :3]


def audit(candidates, records, panels):
    """Reconstruct counts from masks, before forming any performance contrast."""
    rows = []
    years = []
    for year, panel in panels.items():
        valid = np.isfinite(panel["level"][:, 0])
        pairs = valid[:, 1:] & valid[:, :-1]
        with np.load(
            DATA / "season" / f"panel_{year}.npz", allow_pickle=False
        ) as seasonal:
            np.testing.assert_array_equal(seasonal["ids"], records)
            np.testing.assert_array_equal(seasonal["present"], valid)
            retained = seasonal["common"].any(axis=1)
        planned = dates(panel["campaign_valid"].shape[1])
        usable = np.stack(
            [panel["campaign_valid"][:, d].sum(2).mean(1) for d in planned], axis=1
        )
        panel["usable_days"] = usable
        for gas in ("NO2", "CO2", "CH4", "N2O"):
            i = records[:, 0] == gas
            rows.append(
                (
                    year,
                    gas,
                    (candidates[:, 0] == gas).sum(),
                    i.sum(),
                    len(set(records[i, 1])),
                    valid[i].sum(),
                    pairs[i].sum(),
                    retained[i].sum(),
                )
            )
        years.append(
            (year, valid.sum(), pairs.sum(), *map(len, planned), *usable.mean(axis=0))
        )
    for file, head, values in (
        (
            "coverage",
            "year gas candidates eligible groups days adjacent_pairs seasonal_subset",
            rows,
        ),
        (
            "budget",
            "year days adjacent_pairs consecutive_schedules stratified_schedules consecutive_usable stratified_usable",
            years,
        ),
    ):
        with (OUT / f"{file}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(head.split())
            writer.writerows(values)
