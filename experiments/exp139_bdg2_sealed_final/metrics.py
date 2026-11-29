"""Independent error reductions for the fixed nested macro RMSE."""

from collections import defaultdict
from statistics import mean, stdev

import numpy as np

from artifact_audit import METRICS, require
from reference_metrics import independent as legacy_independent, prepare_groups as legacy_groups


def scores(prediction, part, groups, horizons):
    require(prediction.shape == part["y"].shape and np.isfinite(prediction).all(), "Invalid forecast array")
    error = prediction.astype(np.float64) - part["y"]
    sq = np.square(error)
    norm_sq = np.square(error / part["scale"][:, None])
    values = {}
    for h in horizons:
        denominator = h * groups["counts"]
        values[h] = {
            key: np.sqrt(np.bincount(groups["inverse"], weights=value[:, :h].sum(axis=1)) / denominator)
            for key, value in zip(METRICS, (sq, norm_sq), strict=True)
        }
    return values


def macro(scores_by_building, sites, mask=None):
    if mask is None:
        mask = np.ones(len(sites), dtype=bool)
    per_site = {
        site: {key: float(np.mean(value[mask & (sites == site)])) for key, value in scores_by_building.items()}
        for site in np.unique(sites[mask])
    }
    values = {key: mean(site[key] for site in per_site.values()) for key in METRICS}
    return values, per_site


def compare(a, b, config):
    tolerance = config["tolerances"]
    difference = max(abs(a[key] - b[key]) for key in METRICS)
    require(all(np.isclose(a[key], b[key], atol=tolerance["metric_atol"], rtol=tolerance["metric_rtol"])
                for key in METRICS), f"Archived and recomputed errors differ ({difference})")
    return difference


def independent(part, forecast, prepared):
    return legacy_independent(forecast, part, prepared)


def group_for_verification(part):
    return legacy_groups(part)


def verify_tables(grouped, computed, recorded, config):
    # Independent building slices have a different summation order from the vectorized reductions.
    sites = grouped["sites"]
    n = 0
    max_difference = 0.0
    for horizon in config["horizons"]:
        aggregate, per_site = macro(computed[horizon], sites)
        expected = recorded["horizons"][str(horizon)]
        max_difference = max(max_difference, compare(aggregate, expected, config))
        n += 1
        if horizon == 24:
            require(len(per_site) == len(recorded["sites"]), "Unexpected number of site records")
            for historical in recorded["sites"]:
                max_difference = max(max_difference, compare(per_site[historical["site_id"]], historical, config))
                n += 1
    return n, max_difference


def seed_summary(records, keys):
    grouped = defaultdict(list)
    for row in records:
        grouped[tuple(row[key] for key in keys)].append(row)
    rows = []
    for group, run in grouped.items():
        row = dict(zip(keys, group, strict=True))
        for key in METRICS:
            vals = [case[key] for case in run]
            row[key] = mean(vals)
            row[f"{key}_seed_sd"] = stdev(vals) if len(vals) > 1 else None
        row["n_runs"] = len(run)
        row["seeds"] = ",".join(str(case["seed"]) for case in run if case["seed"] is not None) or "deterministic"
        rows.append(row)
    return rows
