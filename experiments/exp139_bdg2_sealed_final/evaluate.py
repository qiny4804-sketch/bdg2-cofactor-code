"""Compute the prospective primary, diagnostic and transfer measurements."""

from collections import defaultdict
from statistics import mean

import numpy as np

from artifact_audit import METRICS, require
from metrics import macro, scores, seed_summary
from selection_analysis import RULES, dual, ordered_scores

CONTRASTS = (("fredf_context", "context_huber"), ("context_huber", "ridge_balanced"))
EXAMPLES = ("weekly_seasonal", "ridge_balanced", "context_huber", "fredf_context", "tide")


def anchor_metrics(part, group):
    array = part["baseline"].astype(np.float32)
    return macro(scores(array, part, group, [24])[24], group["sites"])[0]


def scales(part, group, cutoffs, config, site_ids):
    order = np.argsort(group["inverse"], kind="stable")
    ys = np.split(order, np.cumsum(group["counts"])[:-1])
    bins = np.searchsorted(cutoffs, [np.median(part["scale"][p]) for p in ys], side="left")
    return [(s, label, (group["sites"] == s) & (bins == i))
            for s in site_ids for i, label in enumerate(config["groups"]["labels"])]


def example_origins(part, group, sites):
    indices, examples = {}, {}
    for site in sites:
        b = int(np.flatnonzero(group["sites"] == site)[0])
        windows = np.flatnonzero(group["inverse"] == b)
        windows = windows[np.argsort(part["origin_s"][windows], kind="stable")]
        i = int(windows[(len(windows) - 1) // 2])
        indices[site] = i
        examples[site] = {"building_id": str(group["buildings"][b]),
                          "origin": str(np.datetime64(int(part["origin_s"][i]), "s")).replace("T", " "),
                          "observed_kwh": part["y"][i].tolist(), "methods": {name: [] for name in EXAMPLES}}
    return indices, examples


def floor_error(prediction, part, group, config):
    mse = ((prediction.astype(np.float64) - part["y"]) ** 2).mean(axis=1)
    result = {}
    for floor in config["floors_kwh"]:
        weighted = mse / np.maximum(part["scale"], floor) ** 2
        building = np.sqrt(np.bincount(group["inverse"], weights=weighted, minlength=len(group["counts"])) / group["counts"])
        result[floor] = building
    return result


def case_statistics(common, values, part, group, bins, config, anchor):
    cases, sites, slices, concentration, floors = [], [], [], [], []
    by_horizon = scores(values, part, group, config["horizons"])
    for h, vectors in by_horizon.items():
        overall, site_values = macro(vectors, group["sites"])
        cases.append({**common, "horizon": h, **overall, "dual_score": dual(overall, anchor) if h == 24 else None})
        sites.extend({**common, "horizon": h, "site_id": s, **v} for s, v in site_values.items())
    for location, label, valid in bins:
        n = int(valid.sum())
        keys = {k: float(row[valid].mean()) for k, row in by_horizon[24].items()} if n else dict.fromkeys(METRICS)
        slices.append({**common, "site_id": location, "scale_group": label, "n_buildings": n,
                       "direction_eligible": n >= config["groups"]["minimum_site_buildings"], **keys})
    n_sites = len(np.unique(group["sites"]))
    within_counts = np.array([np.count_nonzero(group["sites"] == p) for p in group["sites"]])
    for floor, vals in floor_error(values, part, group, config).items():
        _, means = macro({"normalized_rmse": vals, "kwh_rmse": vals}, group["sites"])
        overall = mean(v["normalized_rmse"] for v in means.values())
        floor_count = int(np.count_nonzero(part["scale"] <= floor))
        floors.append({**common, "floor_kwh": floor, "normalized_rmse": overall, "n_origins_at_or_below": floor_count})
        if floor == 1:
            weighted = vals / (n_sites * within_counts)
            for i, b in enumerate(group["buildings"]):
                concentration.append({**common, "site_id": str(group["sites"][i]), "building_id": str(b),
                                      "normalized_additive_contribution": float(weighted[i])})
    return cases, sites, slices, concentration, floors


def decisions(data, by_site, slice_rows, config, formal):
    p = config["primary_evaluation"]
    chosen, context = p["focus"], p["matched_reference"]
    horizon = [r for r in data if r["horizon"] == 24]
    case = {(r["method"], r["seed"]): r for r in horizon}
    method = {r["method"]: r for r in seed_summary(horizon, ("method",))}
    ranking = ordered_scores(horizon, RULES)
    raw = p["primary_metric"]
    site_summary = {(r["method"], r["site_id"]): r for r in seed_summary(
        [r for r in by_site if r["horizon"] == 24], ("method", "site_id"),
    )}
    s_ids = sorted({r["site_id"] for r in by_site})
    differences = [{"site_id": s, **{k + "_difference": site_summary[chosen, s][k] - site_summary[context, s][k] for k in METRICS}}
                   for s in s_ids]
    seed_diffs = [{"seed": seed, **{k + "_difference": case[chosen, seed][k] - case[context, seed][k] for k in METRICS}}
                  for seed in (58, 59, 60)]
    n_sites = sum(r[raw + "_difference"] < 0 for r in differences)
    n_seeds = sum(r[raw + "_difference"] < 0 for r in seed_diffs)
    aggregate_effect = 100 * (method[chosen][raw] / method[context][raw] - 1)
    verdict = aggregate_effect < 0 and n_sites >= 2 and n_seeds >= 2 if formal else None
    all_rankings = {"Overall": ranking}
    for s in s_ids:
        selection = [r for r in by_site if r["site_id"] == s and r["horizon"] == 24]
        a = next(r for r in selection if r["method"] == config["stability_anchor"])
        all_rankings[s] = ordered_scores([{**r, "dual_score": dual(r, a)} for r in selection])
    choices = []
    for scope, result in all_rankings.items():
        for metric, rows in result.items():
            i, record = next((i, r) for i, r in enumerate(rows, 1) if r["method"] == chosen)
            choices.append({"scope": scope, "metric": metric, "selected_method": chosen, "selected_score": record["score"],
                            "retrospective_rank": i, "retrospective_best": rows[0]["method"],
                            "retrospective_best_score": rows[0]["score"], "regret_pct": 100 * (record["score"] / rows[0]["score"] - 1)})
    by_group = {(r["method"], r["site_id"], r["scale_group"]): r for r in seed_summary(
        [r for r in slice_rows if r["n_buildings"]], ("method", "site_id", "scale_group"),
    )}
    support = {(r["site_id"], r["scale_group"]): r["n_buildings"] for r in slice_rows}
    cell_effects, slopes = [], []
    for a, b in CONTRASTS:
        effects = {}
        for (site, label), n in support.items():
            effect = {k + "_pct": 100 * (by_group[a, site, label][k] / by_group[b, site, label][k] - 1)
                      if n and by_group[b, site, label][k] > 0 else None for k in METRICS}
            eligible = n >= config["groups"]["minimum_site_buildings"]
            row = {"candidate": a, "reference": b, "site_id": site, "scale_group": label,
                   "n_buildings": n, "direction_eligible": eligible, **effect}
            effects[site, label] = row
            cell_effects.append(row)
        for s in s_ids:
            lo, hi = effects[s, "Low"], effects[s, "High"]
            a_norm, b_norm = lo["normalized_rmse_pct"], hi["normalized_rmse_pct"]
            valid = lo["direction_eligible"] and hi["direction_eligible"] and None not in (a_norm, b_norm)
            slopes.append({"candidate": a, "reference": b, "site_id": s, "eligible": valid,
                           "low_minus_high_normalized_pct_points": a_norm - b_norm if valid else None})
    return {"method_24h": method, "primary_aggregate_kwh_change_pct": aggregate_effect,
            "primary_supported": verdict, "site_improvements": n_sites, "paired_seed_improvements": n_seeds,
            "site_differences": differences, "seed_differences": seed_diffs, "selection_transfer": choices,
            "scale_effects": cell_effects, "scale_low_vs_high": slopes}
