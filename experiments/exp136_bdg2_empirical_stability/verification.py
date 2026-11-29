"""Recompute ranking, scale effects and transfer using explicit Python reductions."""

from collections import defaultdict
from itertools import combinations
from math import sqrt
from statistics import fmean

from artifact_audit import METRICS, require
from inputs import close, csv_rows
from selection_analysis import RULES


def method_groups(cases):
    indices = defaultdict(list)
    for i, case in enumerate(cases):
        indices[case["method"]].append(i)
    return indices


def rank_cases(values, cases, config):
    groups = method_groups(cases)
    anchor = fmean(values[i][0] for i in groups[config["stability_anchor"]]), fmean(
        values[i][1] for i in groups[config["stability_anchor"]])
    matrix = {
        method: [fmean(values[i][0] for i in idx), fmean(values[i][1] for i in idx),
                 fmean(sqrt((values[i][0] / anchor[0]) * (values[i][1] / anchor[1])) for i in idx)]
        for method, idx in groups.items()
    }
    rankings = {}
    for j, rule in enumerate(RULES):
        rankings[rule] = sorted(((method, v[j]) for method, v in matrix.items()), key=lambda p: (p[1], p[0]))
    return rankings


def monitor_reduction(lock, monitor, config):
    sizes = config["primary_omissions"] + config["secondary_omissions"]
    omissions = [list(r) for count in sizes for r in combinations(monitor["sites"], count)]
    require(omissions == [s["omitted_sites"] for s in lock["scenarios"]], "Missing or extra monitor perturbations")
    values = monitor["values"][config["reported_horizons"].index(config["horizon"])].tolist()
    max_error, n = 0., 0
    for scenario, dropped in zip(lock["scenarios"], omissions, strict=True):
        retained = [i for i, site in enumerate(monitor["sites"]) if site not in dropped]
        pair = [[fmean(record[i][axis] for i in retained) for axis in range(len(METRICS))] for record in values]
        ranks = rank_cases(pair, lock["cases"], config)
        for rule, ranking in ranks.items():
            observed = scenario["rankings"][rule]
            require([m for m, _ in ranking] == [r["method"] for r in observed] and
                    ranking[0][0] == scenario["choices"][rule], "Monitor ranking recalc returned a different order")
            max_error = max(max_error, close([v for _, v in ranking], [r["score"] for r in observed], config, rule))
            n += len(ranking)
    return n, max_error


def building_reduction(out, building, cases, config):
    historical = csv_rows(out / "development_perturbations.csv")
    seen = defaultdict(dict)
    for row in historical:
        key = (row["scope"], row["omitted_site"], row["omitted_building"], row["metric"])
        require(row["method"] not in seen[key], "Duplicate development rank record")
        seen[key][row["method"]] = (int(row["rank"]), float(row["score"]))
    values = building["values"][config["reported_horizons"].index(config["horizon"])].tolist()
    names = build_cases(case_ids=cases, values=values, count=len(building["ids"]))
    ids = building["ids"]
    sites = config["dev_sites"]
    belongs = building["sites"].tolist()
    member = {s: [i for i, group in enumerate(belongs) if group == s] for s in sites}
    variants = [("all", "", ""), *(("site", s, "") for s in sites),
                *(("building", s, bid) for s, bid in zip(belongs, ids, strict=True))]
    positions = {key: pos for pos, key in enumerate(ids)}
    max_error, n = 0., 0
    for scope, site, bid in variants:
        kept = [s for s in sites if scope != "site" or s != site]
        ignore = positions.get(bid)
        for j, metric in enumerate(METRICS):
            scores = {
                name: fmean(fmean(series[i][j] for i in member[s] if i != ignore) for s in kept)
                for name, series in names.items()
            }
            order = sorted(scores, key=lambda m: (scores[m], m))
            expected = seen[scope, site, bid, metric]
            require([expected[m][0] for m in order] == list(range(1, len(order) + 1)), "Development rank order differs")
            max_error = max(max_error, close([scores[m] for m in order], [expected[m][1] for m in order], config, "Development reduction"))
            n += len(order)
    require(n == len(historical), "Unexpected extra development rows")
    return n, max_error


def build_cases(case_ids, values, count):
    return {
        name: [[fmean(values[idx][n][k] for idx in indices) for k in range(len(METRICS))] for n in range(count)]
        for name, indices in method_groups(case_ids).items()
    }


def scale_reduction(out, building, cases, config):
    rows = csv_rows(out / "site_scale_effects.csv")
    expected = {(r["contrast"], r["site_id"], r["scale_group"], r["metric"]): r for r in rows}
    pair_rows = csv_rows(out / "site_scale_pairs.csv")
    expected_pairs = {(r["contrast"], r["site_id"], r["scale_group"], r["metric"], int(r["seed"])): r for r in pair_rows}
    values = building["values"][config["reported_horizons"].index(config["horizon"])].tolist()
    n, delta, n_pairs, pair_delta = 0, 0., 0, 0.
    case_positions = {(c["method"], c["seed"]): i for i, c in enumerate(cases)}
    method = method_groups(cases)
    for site in config["dev_sites"]:
        for label in config["groups"]["labels"]:
            members = [i for i, (s, g) in enumerate(zip(building["sites"], building["groups"], strict=True))
                       if s == site and g == label]
            size = len(members)
            for profile in config["contrasts"]:
                candidate, reference = profile["candidate"], profile["reference"]
                for j, metric in enumerate(METRICS):
                    key = (profile["id"], site, label, metric)
                    row = expected[key]
                    eligible = size >= config["groups"]["minimum_site_buildings"]
                    require(int(row["n_buildings"]) == size and row["eligible"] == str(eligible), "Scale support differs")
                    n += 1
                    if not members:
                        require(not row["effect_pct"], "Empty cell has an invented effect")
                        continue
                    scores = [fmean(values[i][b][j] for b in members) for i in range(len(cases))]
                    after, before = (fmean(scores[i] for i in method[name]) for name in (candidate, reference))
                    expected_effect = [float(row["candidate_rmse"]), float(row["reference_rmse"])]
                    actual = [after, before]
                    if before:
                        expected_effect.append(float(row["effect_pct"]))
                        actual.append(100 * (after / before - 1))
                    delta = max(delta, close(actual, expected_effect, config, "Site/scale contrast"))
                    for seed in profile["paired_seeds"]:
                        value = scores[case_positions[candidate, seed]] - scores[case_positions[reference, seed]]
                        pair = expected_pairs[(*key, seed)]
                        pair_delta = max(pair_delta, close(value, float(pair["paired_difference"]), config, "Paired scale contrast"))
                        n_pairs += 1
    require(n == len(rows) and n_pairs == len(pair_rows), "Unexpected contrast coverage")
    return {"groups": n, "max_difference": delta, "paired_groups": n_pairs, "paired_max_difference": pair_delta}


def transfer_reduction(out, lock, development, config):
    aggregate = development["aggregate_rows"]
    metrics = {r["case_id"]: [float(r[key]) for key in METRICS]
               for r in aggregate if int(r["horizon"]) == config["horizon"]}
    ranking = rank_cases([metrics[c["case_id"]] for c in lock["cases"]], lock["cases"], config)
    scenarios = {s["id"]: s for s in lock["scenarios"]}
    rows = csv_rows(out / "monitor_transfer.csv")
    largest = 0.
    keys = set()
    for row in rows:
        scenario, rule, metric = row["scenario"], row["selector"], row["development_metric"]
        keys.add((scenario, rule, metric))
        selected = scenarios[scenario]["choices"][rule]
        best, minimum = ranking[metric][0]
        rank, value = next((i, score) for i, (m, score) in enumerate(ranking[metric], 1) if m == selected)
        require(row["selected_method"] == selected and row["retrospective_leader"] == best and
                int(row["development_rank"]) == rank, "Transfer rank differs")
        actual = [value, minimum, value - minimum, 100 * (value / minimum - 1)]
        expected = [float(row[key]) for key in ("development_score", "retrospective_score", "absolute_regret", "regret_pct")]
        largest = max(largest, close(actual, expected, config, "Transfer score"))
    require(len(keys) == len(rows) == len(scenarios) * len(RULES) ** 2, "Transfer rows missing or repeated")
    return len(rows), largest
