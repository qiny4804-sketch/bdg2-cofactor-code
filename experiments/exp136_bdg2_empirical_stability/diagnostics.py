"""Finite perturbations of fixed forecasts and fixed selection rules."""

from itertools import combinations

import numpy as np

from artifact_audit import METRICS, now, require
from inputs import close
from selection_analysis import RULES, dual, ordered_scores


def metric_dict(values):
    return dict(zip(METRICS, map(float, values), strict=True))


def method_rows(values, cases, anchor):
    reference = metric_dict(anchor)
    require(min(reference.values()) > 0, "Dual score anchor has zero error")
    return [
        {"method": case["method"], **metric_dict(metrics), "dual_score": dual(metric_dict(metrics), reference)}
        for case, metrics in zip(cases, values, strict=True)
    ]


def anchor_index(cases, config):
    selected = [i for i, case in enumerate(cases) if case["method"] == config["stability_anchor"]]
    require(len(selected) == 1 and cases[selected[0]]["seed"] is None, "Expected one deterministic reference")
    return selected[0]


def check_ranks(computed, historical, config):
    largest = 0.0
    for rule in RULES:
        actual, past = computed[rule], historical[rule]
        require([r["method"] for r in actual] == [r["method"] for r in past], f"{rule} rank mismatch")
        largest = max(largest, close([r["score"] for r in actual], [r["score"] for r in past], config, rule))
    return largest


def monitor_lock(sites, cases, historical, config, source_sha, archive_sha):
    position = config["reported_horizons"].index(config["horizon"])
    matrix = sites["values"][position]
    anchor = anchor_index(cases, config)
    scenarios = []
    for size in config["primary_omissions"] + config["secondary_omissions"]:
        for omitted in combinations(sites["sites"], size):
            keep = [i for i, site in enumerate(sites["sites"]) if site not in omitted]
            means = matrix[:, keep, :].mean(axis=1)
            ranking = ordered_scores(method_rows(means, cases, means[anchor]))
            scenarios.append({
                "id": "full" if not omitted else "+".join(omitted),
                "omitted_sites": list(omitted),
                "n_retained_sites": len(keep),
                "n_retained_buildings": sum(sites["support"][sites["sites"][i]][2] for i in keep),
                "n_retained_origins": sum(sites["support"][sites["sites"][i]][1] for i in keep),
                "rankings": ranking, "choices": {rule: rows[0]["method"] for rule, rows in ranking.items()},
            })
    agreement = check_ranks(scenarios[0]["rankings"], historical["scores"], config)
    require(scenarios[0]["choices"] == historical["choices"], "Full monitor selection changed")
    return {"role": "monitor", "locked_at": now(), "development_loaded": False,
            "lineage_sha256": archive_sha, "source_manifest_sha256": source_sha,
            "cases": cases, "horizon": config["horizon"], "scenarios": scenarios,
            "full_monitor_max_delta": agreement}


def transfer_rows(lock, dev, cases, config):
    position = config["reported_horizons"].index(config["horizon"])
    base = dev["values"][position].mean(axis=1)
    ranks = ordered_scores(method_rows(base, cases, base[anchor_index(cases, config)]))
    positions = {rule: {r["method"]: (i + 1, r["score"]) for i, r in enumerate(items)}
                 for rule, items in ranks.items()}
    rows = []
    for scenario in lock["scenarios"]:
        common = {"scenario": scenario["id"], "omitted_sites": "+".join(scenario["omitted_sites"]),
                  "omissions": len(scenario["omitted_sites"]), "retained_sites": scenario["n_retained_sites"]}
        for rule, method in scenario["choices"].items():
            for metric in RULES:
                best, chosen = ranks[metric][0], positions[metric][method]
                rows.append({**common, "selector": rule, "selected_method": method,
                             "development_metric": metric, "development_rank": chosen[0],
                             "development_score": chosen[1], "retrospective_leader": best["method"],
                             "retrospective_score": best["score"], "absolute_regret": chosen[1] - best["score"],
                             "regret_pct": 100 * (chosen[1] / best["score"] - 1)})
    return rows


def method_mean(array, cases, methods):
    """Reduce the leading case axis with one mean per recorded method."""
    return np.stack([array[[i for i, c in enumerate(cases) if c["method"] == method]].mean(axis=0)
                     for method in methods])


def building_influence(buildings, cases, config):
    names = [m["id"] for m in config["methods"]]
    sites = config["dev_sites"]
    ids = buildings["ids"]
    masks = [buildings["sites"] == site for site in sites]
    site_index = np.array([sites.index(site) for site in buildings["sites"]])
    site_counts = np.array([int(mask.sum()) for mask in masks])
    contributions, concentration, rankings = [], [], []
    for h, cohort in zip(config["reported_horizons"], buildings["values"], strict=True):
        errors = method_mean(cohort, cases, names)
        site_means = np.stack([errors[:, mask, :].mean(axis=1) for mask in masks], axis=1)
        total = site_means.mean(axis=1)
        weight = (1 / (len(sites) * site_counts[site_index]))[None, :, None]
        weighted = errors * weight
        close(weighted.sum(axis=1), total, config, "Additive building shares")
        for j, method in enumerate(names):
            for i, building in enumerate(ids):
                contributions.append({"horizon": h, "method": method, "site_id": str(buildings["sites"][i]),
                                      "building_id": building, **metric_dict(weighted[j, i])})
            for k, metric in enumerate(METRICS):
                peak = int(weighted[j, :, k].argmax())
                top_site = sites[site_index[peak]]
                base = total[j, k]
                concentration.append({
                    "horizon": h, "method": method, "metric": metric, "building_id": ids[peak], "site_id": top_site,
                    "macro_rmse": float(base), "building_fraction": float(weighted[j, peak, k] / base),
                    "site_fraction": float(site_means[j, site_index[peak], k] / (len(sites) * base)),
                })
        if h != config["horizon"]:
            continue
        scenarios = [("all", "", "", total)]
        for j, site in enumerate(sites):
            scenarios.append(("site", site, "", (total * len(sites) - site_means[:, j, :]) / (len(sites) - 1)))
        for j, building in enumerate(ids):
            s = site_index[j]
            # Adjust the equally weighted site mean using a single building's error.
            adjustment = ((site_means[:, s, :] - errors[:, j, :]) / (site_counts[s] - 1)) / len(sites)
            scenarios.append(("building", sites[s], building, total + adjustment))
        for scope, site, building, values in scenarios:
            for k, metric in enumerate(METRICS):
                order = sorted(range(len(names)), key=lambda i: (values[i, k], names[i]))
                for place, j in enumerate(order, start=1):
                    rankings.append({"scope": scope, "omitted_site": site, "omitted_building": building,
                                     "method": names[j], "metric": metric, "rank": place, "score": float(values[j, k]),
                                     "delta_from_primary": float(values[j, k] - total[j, k])})
    return contributions, concentration, rankings


def scale_effects(buildings, cases, config, archived_conditions):
    position = config["reported_horizons"].index(config["horizon"])
    values = buildings["values"][position]
    group_cells = {}
    support = []
    labels = config["groups"]["labels"]
    sites = config["dev_sites"]
    for site in sites:
        for group in labels:
            mask = (buildings["sites"] == site) & (buildings["groups"] == group)
            n = int(mask.sum())
            eligible = n >= config["groups"]["minimum_site_buildings"]
            support.append({"site_id": site, "scale_group": group, "n_buildings": n, "eligible": eligible})
            if n:
                group_cells[site, group] = values[:, mask, :].mean(axis=1)
    positions = {case["case_id"]: i for i, case in enumerate(cases)}
    group_max = 0.0
    for row in archived_conditions:
        if row["stratum"] != "history_scale":
            continue
        group = row["group"]
        aggregates = [group_cells[site, group] for site in sites if (site, group) in group_cells]
        observed = np.mean(aggregates, axis=0)[positions[row["case_id"]]]
        group_max = max(group_max, close(observed, [float(row[key]) for key in METRICS], config, "Archived stratum macro"))
    effects, pairs = [], []
    for cell in support:
        site, group = cell["site_id"], cell["scale_group"]
        scores = group_cells.get((site, group))
        for contrast in config["contrasts"]:
            candidate, reference = contrast["candidate"], contrast["reference"]
            common = {**cell, "contrast": contrast["id"], "candidate": candidate, "reference": reference}
            if scores is None:
                effects.extend({**common, "metric": metric, "effect_pct": None} for metric in METRICS)
                continue
            seed_rows = {(item["method"], item["seed"]): pair for item, pair in zip(cases, scores, strict=True)}
            method = method_mean(scores, cases, [candidate, reference])
            for j, metric in enumerate(METRICS):
                a, b = float(method[0, j]), float(method[1, j])
                effects.append({**common, "metric": metric, "candidate_rmse": a, "reference_rmse": b,
                                "effect_pct": 100 * (a / b - 1) if b else None})
                for seed in contrast["paired_seeds"]:
                    delta = seed_rows[candidate, seed][j] - seed_rows[reference, seed][j]
                    pairs.append({**common, "metric": metric, "seed": seed, "paired_difference": float(delta)})
    return support, effects, pairs, group_max
