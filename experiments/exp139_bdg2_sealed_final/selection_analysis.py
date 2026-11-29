"""Choose a single global method per metric on the complete monitor."""

from collections import defaultdict
from math import sqrt
from statistics import mean

from artifact_audit import METRICS, now, require

RULES = (*METRICS, "dual_score")


def dual(values, anchor):
    return sqrt((values["kwh_rmse"] / anchor["kwh_rmse"]) *
                (values["normalized_rmse"] / anchor["normalized_rmse"]))


def ordered_scores(records, rules=RULES):
    methods = defaultdict(list)
    for row in records:
        methods[row["method"]].append(row)
    return {
        rule: sorted(
            ({"method": method, "score": mean(r[rule] for r in runs)} for method, runs in methods.items()),
            key=lambda item: (item["score"], item["method"]),
        )
        for rule in rules
    }


def build_lock(aggregate, cases, config, audit_sha, source_sha):
    require(len(aggregate) == len(cases), "Monitor result coverage incomplete")
    expected = {entry["id"]: len(entry["seeds"]) for entry in config["methods"]}
    actual = {method: sum(row["method"] == method for row in aggregate) for method in expected}
    require(actual == expected, "Different candidate set across selection rules")
    ranks = ordered_scores(aggregate)
    return {
        "role": "monitor", "locked_at": now(), "development_accessed": False,
        "audit_sha256": audit_sha, "source_manifest_sha256": source_sha,
        "tie_rule": "Full-precision score, then lexicographic method identifier",
        "dual_rule": "Mean across stored seeds of geometric mean of two same-role ratios to seven-day mean",
        "candidates": [
            {key: case[key] for key in ("case_id", "method", "seed", "selected_step", "weight", "monitor")}
            for case in cases
        ],
        "scores": ranks,
        "choices": {rule: values[0]["method"] for rule, values in ranks.items()},
    }


def transfer(lock, development, site_rows):
    ranks = ordered_scores(development)
    result = []
    for rule, method in lock["choices"].items():
        own = {"rule": rule, "choice": method, "monitor_choice_score": lock["scores"][rule][0]["score"]}
        for metric, ranking in ranks.items():
            best = ranking[0]
            position = next(i for i, value in enumerate(ranking) if value["method"] == method)
            score = ranking[position]["score"]
            result.append({
                **own, "development_metric": metric, "development_rank": position + 1, "development_score": score,
                "retrospective_best": best["method"], "retrospective_best_score": best["score"],
                "regret_absolute": score - best["score"], "regret_pct": 100 * (score / best["score"] - 1),
            })
    by_site = []
    for site in sorted({row["site_id"] for row in site_rows}):
        ranking = ordered_scores([r for r in site_rows if r["site_id"] == site], METRICS)
        for rule, method in lock["choices"].items():
            for metric, scores in ranking.items():
                used = next(row["score"] for row in scores if row["method"] == method)
                best = scores[0]
                by_site.append({"site_id": site, "rule": rule, "choice": method, "metric": metric, "score": used,
                                "retrospective_best": best["method"], "best_score": best["score"],
                                "regret_absolute": used - best["score"], "regret_pct": 100 * (used / best["score"] - 1)})
    return result, by_site


def leave_site_out(site_rows):
    sites = sorted({row["site_id"] for row in site_rows})
    result = []
    for dropped in sites:
        grouped = defaultdict(list)
        for row in site_rows:
            if row["site_id"] != dropped:
                grouped[row["case_id"]].append(row)
        retained = [
            {"method": rows[0]["method"], **{m: mean(r[m] for r in rows) for m in METRICS}}
            for rows in grouped.values()
        ]
        for metric, ranking in ordered_scores(retained, METRICS).items():
            result.extend({"omitted_site": dropped, "metric": metric, "rank": i + 1, **entry}
                          for i, entry in enumerate(ranking))
    return result
