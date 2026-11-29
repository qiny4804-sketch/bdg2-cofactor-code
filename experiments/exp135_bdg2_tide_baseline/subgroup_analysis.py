"""Fit-only scale thresholds and descriptive building strata."""

import numpy as np

from artifact_audit import require
from metrics import macro
from role_data import usage


def building_scales(part, groups):
    order = np.argsort(groups["inverse"], kind="stable")
    ends = np.cumsum(groups["counts"])
    return np.array([np.median(part["scale"][rows]) for rows in np.split(order, ends[:-1])], dtype=np.float64)


def fit_thresholds(part, groups, config):
    spec = config["scale_groups"]
    cutoffs = np.quantile(building_scales(part, groups), spec["quantiles"], method=spec["method"])
    require(cutoffs[0] < cutoffs[1], "Scale tertiles are indistinguishable")
    return cutoffs.tolist()


def assignments(part, groups, metadata, thresholds, config, fit_usage):
    scales = building_scales(part, groups)
    bins = np.searchsorted(thresholds, scales, side="left")
    scale_labels = np.asarray(config["scale_groups"]["labels"])[bins]
    use_labels = np.asarray([usage(metadata[building]) or "Missing" for building in groups["buildings"]])
    levels = {"history_scale": config["scale_groups"]["labels"],
              "building_use": sorted(set(fit_usage) | set(use_labels.tolist()) | {"Missing"})}
    return scales, {"history_scale": scale_labels, "building_use": use_labels}, levels


def summarize_conditions(values, groups, group_labels, levels, config, common):
    result = []
    spec = config["scale_groups"]
    for key, labels in group_labels.items():
        for label in levels[key]:
            mask = labels == label
            n_buildings = int(mask.sum())
            n_sites = len(np.unique(groups["sites"][mask]))
            metrics = macro(values, groups["sites"], mask)[0] if n_buildings else {}
            result.append({
                **common, "stratum": key, "group": label, "n_buildings": n_buildings,
                "n_sites": n_sites, "n_origins": int(groups["counts"][mask].sum()),
                "interpretation_support": n_buildings >= spec["min_buildings"] and n_sites >= spec["min_sites"],
                **metrics,
            })
    return result


def example_indices(part, groups, config):
    examples = {}
    for site in config["sites_dev"]:
        index = np.flatnonzero(groups["sites"] == site)[0]
        eligible = np.flatnonzero(groups["inverse"] == index)
        ordered = eligible[np.argsort(part["origin_s"][eligible], kind="stable")]
        examples[site] = int(ordered[(len(ordered) - 1) // 2])
    return examples
