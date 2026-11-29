"""Audit saved outputs and apply a fixed nonnegative projection on development only."""

import argparse
import csv
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from artifact_audit import HERE, METRICS, ROOT, check_hash, digest, inside, read, require, table, write
from metrics import macro, scores
from plots import figures_and_report
from reference_metrics import independent, prepare_groups

LOG = logging.getLogger("exp140")
TOL = 1e-11
SEEDS = (58, 59, 60)
RESULTS = HERE / "results"


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def admitted(spec):
    path = Path(spec["path"])
    if not path.is_absolute():
        path = inside(ROOT, str(path))
    check_hash(path, spec["sha256"])
    return path


def config():
    manifest = read(HERE / "source_manifest.json")
    for name, checksum in manifest["files"].items():
        check_hash(inside(HERE, name), checksum)
    plan = read(HERE / "config.json")
    for name, checksum in plan["inputs"].items():
        check_hash(inside(ROOT, name), checksum)
    identities = [tuple((r[k] for k in ("case_id", "method", "seed"))) for r in plan["development"]["cases"]]
    final_ids = {(r["case_id"], r["method"], r["seed"]) for r in plan["final"]["cases"]}
    require(len(identities) == len(final_ids) == 34 and set(identities) == final_ids, "Source matrices differ")
    return plan


def development_part(spec):
    with np.load(admitted(spec["cache"]), allow_pickle=False) as source:
        part = {k: source[k] for k in ("X", "y", "scale", "building_id", "site_id", "origin_s")}
    require(part["y"].shape == (137695, 24) and np.isfinite(part["y"]).all() and (part["y"] >= 0).all(), "Unexpected development targets")
    require((part["scale"] >= 1).all() and sorted(np.unique(part["site_id"])) == sorted(spec["sites"]), "Unexpected development partition")
    names, first, inverse, counts = np.unique(part["building_id"], return_index=True, return_inverse=True, return_counts=True)
    sites = part["site_id"][first]
    require(len(names) == 441 and np.array_equal(sites[inverse], part["site_id"]), "Inconsistent development buildings")
    return part, {"sites": sites, "inverse": inverse, "counts": counts}


def prediction(case, origins):
    array = np.load(admitted(case), mmap_mode="r", allow_pickle=False)
    require(array.shape == (origins, 24) and array.dtype == np.dtype("float32") and np.isfinite(array).all(), f"Unexpected forecast: {case['case_id']}")
    return array


def identify(case):
    return {k: case[k] for k in ("case_id", "method", "seed")}


def close(actual, expected, context):
    delta = max(abs(actual[k] - float(expected[k])) for k in METRICS)
    require(delta < TOL, f"{context}: score difference {delta}")
    return delta


def development_scores(array, part, grouping, direct):
    if direct is not None:
        return independent(array, part, direct)
    return macro(scores(array, part, grouping, [24])[24], grouping["sites"])[0]


def fixed_examples(part):
    examples = []
    for site in sorted(np.unique(part["site_id"])):
        building = min(part["building_id"][part["site_id"] == site])
        rows = np.flatnonzero(part["building_id"] == building)
        rows = rows[np.argsort(part["origin_s"][rows])]
        i = int(rows[(len(rows) - 1) // 2])
        origin = np.datetime64(int(part["origin_s"][i]), "s")
        examples.append({"site": str(site), "building": str(building), "index": i, "origin": str(origin),
                         "observed": part["y"][i].tolist(), "forecasts": []})
    return examples


def development(plan, verify=False):
    spec = plan["development"]
    part, grouping = development_part(spec)
    direct = prepare_groups(part) if verify else None
    original = {r["case_id"]: r for r in csv_rows(admitted(spec["metrics"])) if int(r["horizon"]) == 24}
    examples = [] if verify else fixed_examples(part)
    rows = []
    max_delta = 0.
    for case in spec["cases"]:
        array = prediction(case, len(part["y"]))
        clipped = np.maximum(array, np.float32(0))
        base = development_scores(array, part, grouping, direct)
        projected = development_scores(clipped, part, grouping, direct)
        max_delta = max(max_delta, close(base, original[case["case_id"]], "Archived development score"))
        require(all(projected[k] <= base[k] + TOL for k in METRICS), "Projection increased squared-error metric")
        rows.append({**identify(case), **{f"original_{k}": base[k] for k in METRICS},
                     **{f"projected_{k}": projected[k] for k in METRICS}})
        if case["method"] in (*plan["focus"], "weekly_seasonal"):
            for example in examples:
                i = example["index"]
                example["forecasts"].append({**identify(case), "original": array[i].tolist(), "projected": clipped[i].tolist()})
    return rows, examples, max_delta


def holdout_row_sites(spec):
    population = {r["site_id"]: (int(r["n_eligible"]), int(r["n_origins"])) for r in csv_rows(admitted(spec["population"]))}
    require(set(population) == {"Bobcat", "Lamb", "Peacock"}, "Unexpected archived sites")
    registered = sorted(csv_rows(admitted(spec["eligibility"])), key=lambda row: row["building_id"])
    eligible = [row for row in registered if row["eligible"].casefold() == "true"]
    require(len({r["building_id"] for r in eligible}) == len(eligible) == 182, "Unexpected archived buildings")
    sites = np.repeat([r["site_id"] for r in eligible], [int(r["valid_daily_windows"]) for r in eligible])
    require(all(population[s] == (sum(r["site_id"] == s for r in eligible), int(np.count_nonzero(sites == s)))
                for s in population) and len(sites) == 64231, "Archived forecast row order or population differs")
    return sites, population


def negative_counts(values, verify):
    if verify:
        origins = int(np.count_nonzero(np.min(values, axis=1) < 0))
        counts = [int(np.count_nonzero(values[:, lead] < t)) for t in (0., -1., -10.) for lead in range(values.shape[1])]
        below = [sum(counts[i:i + values.shape[1]]) for i in range(0, len(counts), values.shape[1])]
    else:
        below = [int(np.count_nonzero(values < t)) for t in (0., -1., -10.)]
        origins = int(np.count_nonzero(np.any(values < 0, axis=1)))
    return dict(points=int(values.size), negative_points=below[0], below_minus_1_kwh=below[1], below_minus_10_kwh=below[2],
                origins_with_negative=origins, min_prediction_kwh=float(values.min()), negative_point_pct=100 * below[0] / values.size)


def final_negatives(plan, verify=False):
    spec = plan["final"]
    sites, population = holdout_row_sites(spec)
    selectors = {site: np.flatnonzero(sites == site) for site in population}
    rows = []
    for case in spec["cases"]:
        array = prediction(case, len(sites))
        for site, values in [("Overall", array), *((site, array[indices]) for site, indices in selectors.items())]:
            rows.append({**identify(case), "site": site, **negative_counts(values, verify)})
    return rows, population


def weights_sensitivity(plan, population):
    sites = sorted(population)
    allowed = set(plan["focus"])
    table = [r for r in csv_rows(admitted(plan["final"]["metrics"])) if r["horizon"] == "24" and r["method"] in allowed]
    grid = {(r["site_id"], r["method"], int(r["seed"])): r for r in table}
    require(len(grid) == len(table) == 18, "Inconsistent pairing for site sensitivity")
    scales = {"Equal sites": [1] * len(sites), "Equal buildings": [population[s][0] for s in sites]}
    scales.update({f"Omit {site}": [int(s != site) for s in sites] for site in sites})
    reference, candidate = plan["focus"]
    output = []
    for name, weight in scales.items():
        for key in METRICS:
            values = [sum(w * mean(float(grid[s, method, seed][key]) for seed in SEEDS) for s, w in zip(sites, weight, strict=True)) / sum(weight)
                      for method in (reference, candidate)]
            output.append(dict(weighting=name, metric=key, context=values[0], fredf=values[1], relative_change_pct=100 * (values[1] / values[0] - 1)))
    return output


def summarize(plan, dev_rows, final_rows, weighting, max_delta):
    measures = [f"{mode}_{key}" for mode in ("original", "projected") for key in METRICS]
    table = {m["id"]: {key: mean(row[key] for row in dev_rows if row["method"] == m["id"]) for key in measures}
             for m in plan["methods"]}
    for key in measures:
        for rank, method in enumerate(sorted(table, key=lambda mode: (table[mode][key], mode)), 1):
            table[method][f"{key}_rank"] = rank
    first, second = plan["focus"]
    keys = {(r["method"], r["seed"]): r for r in dev_rows if r["method"] in (first, second)}
    pairs = [{"seed": seed, **{key: keys[second, seed][key] - keys[first, seed][key] for key in measures}} for seed in SEEDS]
    negatives = {}
    for method in (first, second):
        negatives[method] = {}
        for site in ("Overall", "Bobcat", "Lamb", "Peacock"):
            rates = [r["negative_point_pct"] for r in final_rows if r["site"] == site and r["method"] == method]
            negatives[method][site] = {"min_pct": min(rates), "max_pct": max(rates), "mean_pct": mean(rates)}
    return {"dev_method_24h": table, "dev_paired_differences": pairs, "archived_negative_rates": negatives,
            "archived_weighting": weighting, "development_archive_maximum_delta": max_delta,
            "new_optimizer_updates": 0, "new_predictions": 0, "final_targets_read": False, "final_projection_applied": False}


def audit(plan, out):
    dev_rows, examples, max_delta = development(plan)
    LOG.info("Scored %s archived development cases before and after zero projection", len(dev_rows))
    final_rows, population = final_negatives(plan)
    LOG.info("Inspected %s original held-out prediction/site groups", len(final_rows))
    weighting = weights_sensitivity(plan, population)
    summary = summarize(plan, dev_rows, final_rows, weighting, max_delta)
    table(out / "development_case_scores.csv", dev_rows)
    table(out / "development_method_scores.csv", [{"method": key, **values} for key, values in summary["dev_method_24h"].items()])
    table(out / "development_paired_differences.csv", summary["dev_paired_differences"])
    table(out / "heldout_negative_counts.csv", final_rows)
    table(out / "heldout_weight_sensitivity.csv", weighting)
    write(out / "representative_development_examples.json", examples)
    write(out / "summary.json", summary)
    figures_and_report(out, plan, summary, examples)


def verify(plan, out):
    completed = [p for p in RESULTS.glob("run_*") if (p / "output_manifest.json").is_file()]
    require(completed, "No complete EXP140 run")
    run = max(completed)
    manifest = read(run / "output_manifest.json")
    require(digest(HERE / "source_manifest.json") == manifest["source_manifest_sha256"], "Audit and verifier have different source")
    for file, sha in manifest["files"].items():
        check_hash(inside(run, file), sha)
    rows, _, _ = development(plan, verify=True)
    stored = csv_rows(run / "development_case_scores.csv")
    delta = 0.
    for actual, expected in zip(rows, stored, strict=True):
        require(actual["case_id"] == expected["case_id"], "Development case identity differs")
        for key, value in actual.items():
            if key.startswith(("original_", "projected_")):
                delta = max(delta, abs(value - float(expected[key])))
    require(delta < TOL, "Direct development rescore differs")
    negatives, population = final_negatives(plan, verify=True)
    for actual, expected in zip(negatives, csv_rows(run / "heldout_negative_counts.csv"), strict=True):
        require(all(str(value if value is not None else "") == expected[k] for k, value in actual.items()), "Archived negative counts differ")
    require(weights_sensitivity(plan, population) == read(run / "summary.json")["archived_weighting"], "Archived weighting differs")
    write(out / "verification.json", {"passed": True, "verified_run": str(run), "verified_files": len(manifest["files"]),
                                    "development_raw_projected_cases": len(rows), "archived_negative_groups": len(negatives),
                                    "max_direct_score_difference": delta, "final_targets_read": False})
    LOG.info("Verified %s original/projected case pairs and %s archived negative-count groups", len(rows), len(negatives))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    phase = parser.parse_args().phase
    out = RESULTS / f"{phase}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "console.log", encoding="utf-8"), logging.StreamHandler()])
    start = perf_counter()
    info = {"phase": phase, "pid": os.getpid(), "python": sys.executable, "pycharm_hosted": os.environ.get("PYCHARM_HOSTED") == "1"}
    write(out / "execution.json", info)
    LOG.info("EXP140 %s PID=%d OUTPUT=%s", phase, os.getpid(), out)
    try:
        plan = config()
        if phase == "run":
            audit(plan, out)
        else:
            verify(plan, out)
    except Exception:
        LOG.exception("EXP140 %s failed", phase)
        write(out / "status.json", {**info, "state": "failed", "elapsed_seconds": perf_counter() - start})
        raise
    LOG.info("EXP140 %s completed", phase)
    write(out / "status.json", {**info, "state": "completed", "elapsed_seconds": perf_counter() - start})
    write(out / "output_manifest.json", {"source_manifest_sha256": digest(HERE / "source_manifest.json"),
                                        "files": {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    main()
