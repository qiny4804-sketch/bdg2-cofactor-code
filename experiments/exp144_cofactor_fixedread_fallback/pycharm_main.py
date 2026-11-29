"""Run and verify the 2018 FixedRead fallback experiment in PyCharm."""

import argparse
import csv
from datetime import datetime
import logging
import os
import sys
from time import perf_counter

import numpy as np

from artifact_audit import HERE, ROOT, check_hash, digest, inside, now, read, require, table, write
from data_and_metrics import FIELDS, materialize
from frozen_source import archive, batch_size, prediction
from inference import environment, restore
from policy import replay, scores
from reporting import LEGACY_SELECTOR, SELECTOR, describe, publish
from role_data import array_digest

LOG = logging.getLogger("exp143")
RESULTS = HERE / "results"
PARENT = HERE.parent / "exp142_cofactor_external_transfer"
PARENT_RESULT = PARENT / "results/run_20261124_215339_528296"
EXP143 = HERE.parent / "exp143_cofactor_weekly_selection"
CSV_OUTPUTS = ("asset_admission.csv", "method_metrics.csv", "asset_metrics.csv", "weekly_decisions.csv")
NUMERIC = {"rmse_kwh", "normalized_rmse", "mae_kwh", "valid_fraction", "positive_fraction"}


def load_plan():
    path = HERE / "source_manifest.json"
    manifest = read(path)
    require(manifest["experiment"] == "EXP144", "Wrong experiment source")
    for name, sha in manifest["files"].items():
        check_hash(inside(HERE, name), sha)
    for name, sha in manifest["pycharm"].items():
        check_hash(inside(ROOT, name), sha)
    plan = read(HERE / "config.json")
    check_hash(EXP143 / "source_manifest.json", plan["exp143_source_sha256"])
    baseline_meta = read(EXP143 / "source_manifest.json")
    for name in manifest["copied_exactly_from_exp143"]:
        check_hash(EXP143 / name, baseline_meta["files"][name])
        require(manifest["files"][name] == baseline_meta["files"][name], f"EXP143 snapshot identity differs: {name}")
    for mode, run_id in (("run", "run_20261125_140315_080390"), ("verify", "verify_20261125_140403_840163")):
        check_hash(EXP143 / "results" / run_id / "output_manifest.json", plan[f"exp143_{mode}_manifest_sha256"])
    check_hash(EXP143 / "config.json", baseline_meta["files"]["config.json"])
    parent_plan = read(EXP143 / "config.json")
    old_policy = parent_plan["policy"]
    require(plan["policy"] == {**old_policy, "fallback_method": "fixed_clean", "tie_priority_method": old_policy["fallback_method"]},
            "The new policy must change only cold-start forecasts")
    for key in ("archive", "methods", "benchmark", "source_choice", "origin_hours", "primary_issue"):
        require(plan[key] == parent_plan[key], f"EXP143 protocol differs: {key}")
    check_hash(PARENT_RESULT / "output_manifest.json", plan["exp142_output_sha256"])
    check_hash(PARENT / "source_manifest.json", plan["exp142_source_sha256"])
    historical = read(PARENT / "source_manifest.json")["files"]
    for name in manifest["copied_exactly_from_exp142"]:
        check_hash(PARENT / name, historical[name])
        require(manifest["files"][name] == historical[name], f"Snapshot identity differs: {name}")
    check_hash(PARENT / "pycharm_main.py", historical["pycharm_main.py"])
    require(plan["years"] == [2018] and plan["primary_issue"] == 0, "Unexpected target split")
    require(plan["benchmark"] in plan["methods"] and plan["source_choice"] in plan["methods"], "Missing fixed references")
    return plan, digest(path)


def target(plan, year, spec, source, cases):
    all_issues, admission = materialize({**plan, "year": year}, spec)
    primary = all_issues["issue"] == plan["primary_issue"]
    part = {key: all_issues[key][primary] for key in FIELDS}
    del all_issues
    require(np.all(part["origin"] % 86400 == 0), "Non-midnight origin in schedule")
    all_forecasts = {method: [] for method in plan["methods"]}
    arrays = {}
    runtime = []
    for case in cases:
        model = restore(case, part["calendar"].shape[-1] - 7)
        start = perf_counter()
        result = prediction(case, model, part, batch_size(case, source))
        elapsed = perf_counter() - start
        del model
        require(result.shape == part["y"].shape and np.isfinite(result).all(), f"Invalid forecast: {case['case_id']}")
        arrays[case["case_id"]] = array_digest(result)
        runtime.append({"case_id": case["case_id"], "seconds": elapsed})
        all_forecasts[case["method"]].append(result)
    forecasts = {method: np.maximum(np.mean(values, axis=0, dtype=np.float64), 0).astype(np.float32)
                 for method, values in all_forecasts.items()}
    return part, admission, forecasts, arrays, runtime


def annual(plan, year, cases, spec, source, independently=False):
    part, admission, forecasts, hashes, runtime = target(plan, year, spec, source, cases)
    spec = plan["policy"]
    selected, choices = replay(part, forecasts, spec, independent=independently)
    original, old_choices = replay(part, forecasts, {**spec, "fallback_method": spec["tie_priority_method"]},
                                   independent=independently)
    forecasts[SELECTOR], forecasts[LEGACY_SELECTOR] = selected, original
    for new, old in zip(choices, old_choices, strict=True):
        fields = ("asset", "refresh_day", "available_days", "fallback", "scored_origins")
        require(all(new[key] == old[key] for key in fields), "Refresh support changed")
        if not new["fallback"]:
            require(new["selected_method"] == old["selected_method"], "A mature selection changed")
    cold_keys = {(r["asset"], r["refresh_day"]) for r in choices if r["fallback"]}
    days = part["origin"] // 86400
    cutoffs = days - (days - spec["epoch_anchor_day"]) % spec["refresh_days"]
    cold = np.fromiter(((asset, cutoff) in cold_keys for asset, cutoff in zip(part["building"], cutoffs, strict=True)),
                       dtype=bool, count=len(days))
    require(int(cold.sum()) == sum(x["scored_origins"] for x in choices if x["fallback"]), "Cold-start mask differs")
    require(np.array_equal(selected[cold], forecasts[plan["benchmark"]][cold]), "Cold-start FixedRead output differs")
    require(np.array_equal(selected[~cold], original[~cold]), "Mature forecast differs")
    part["cold"] = cold
    case_rows, asset_rows = scores(part, forecasts, independent=independently)
    mature_part = {key: part[key][~cold] for key in ("building", "y", "scale")}
    mature_forecasts = {key: forecasts[key][~cold] for key in (plan["benchmark"], SELECTOR, LEGACY_SELECTOR)}
    mature_cases, mature_assets = scores(mature_part, mature_forecasts, independent=independently)
    for rows in (case_rows, asset_rows):
        for row in rows:
            row["cohort"] = "all"
    for rows in (mature_cases, mature_assets):
        for row in rows:
            row["cohort"] = "mature"
    decisions = [{"policy": label, **row} for label, entries in ((SELECTOR, choices), (LEGACY_SELECTOR, old_choices))
                 for row in entries]
    fields = (admission, case_rows + mature_cases, asset_rows + mature_assets, decisions)
    tables = [[{"year": year, **row} for row in rows] for rows in fields]
    fingerprints = {"inputs": {key: array_digest(value) for key, value in part.items()}, "raw_by_case": hashes,
                    "evaluated_predictions": {key: array_digest(value) for key, value in forecasts.items()}}
    return part, forecasts, tables, fingerprints, runtime


def example(part, forecasts, benchmark, source_choice):
    assets = np.unique(part["building"])
    asset = assets[len(assets) // 2]
    asset_mask = part["building"] == asset
    indices = np.flatnonzero(asset_mask & ~part["cold"])
    if not len(indices):
        indices = np.flatnonzero(asset_mask)
    indices = indices[np.argsort(part["origin"][indices])]
    index = indices[len(indices) // 2]
    return {"asset": str(asset), "issue": str(np.datetime64(int(part["origin"][index]), "s")),
            "observed": part["y"][index].tolist(),
            "predicted": {key: forecasts[key][index].tolist() for key in (benchmark, SELECTOR, LEGACY_SELECTOR, source_choice)}}


def seal(out, source_sha):
    files = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*"))
             if p.is_file() and p.name not in {"console.log", "execution.json", "output_manifest.json"}}
    write(out / "output_manifest.json", {"source_manifest_sha256": source_sha, "files": files})


def analytical_pass(out, plan, source_sha, independently):
    platform = environment()
    cases, _, spec, source, _ = archive(plan)
    write(out / "access.json", {
        "source_manifest_sha256": source_sha, "numeric_access_started_at": now(),
        "years": plan["years"], "official_md5": plan["official_md5"], "archive_sha256": plan["archive_sha256"],
        "new_optimizer_updates": 0, "history_selection_role": "monitor", "mode": "verify" if independently else "run",
    })
    combined = ([], [], [], [])
    fingerprints, elapsed = {}, {}
    chosen_example = None
    for year in plan["years"]:
        tick = perf_counter()
        part, forecasts, tables, hashes, timing = annual(plan, year, cases, spec, source, independently)
        fingerprints[str(year)] = hashes
        elapsed[str(year)] = {"total_seconds": perf_counter() - tick, "inference_by_case": timing}
        for destination, rows in zip(combined, tables, strict=True):
            destination.extend(rows)
        if not independently:
            np.savez_compressed(out / f"replay_{year}.npz", observed=part["y"], asset=part["building"],
                                origin=part["origin"], scale=part["scale"], cold=part["cold"], **forecasts)
            if year == plan["years"][0]:
                chosen_example = example(part, forecasts, plan["benchmark"], plan["source_choice"])
        selected_case = next(row for row in tables[1] if row["method"] == SELECTOR)
        LOG.info("%s | %s assets | %s origins | weekly RMSE %.6f kWh",
                 year, selected_case["assets"], selected_case["origins"], selected_case["rmse_kwh"])
    timings = {**platform, "new_optimizer_updates": 0, "years": elapsed}
    return combined, fingerprints, chosen_example, timings


def run(out, plan, source_sha):
    tables, fingerprints, chosen_example, timings = analytical_pass(out, plan, source_sha, False)
    for file, rows in zip(CSV_OUTPUTS, tables, strict=True):
        table(out / file, rows)
    write(out / "fingerprints.json", fingerprints)
    write(out / "example.json", chosen_example)
    write(out / "runtime.json", timings)
    summary = describe(plan, tables)
    write(out / "summary.json", summary)
    publish(out, plan, summary, chosen_example)
    seal(out, source_sha)
    LOG.info("Weekly deployment threshold passed: %s", summary["promote_weekly"])


def compare_csv(path, expected):
    maximum = 0.0
    with path.open(encoding="utf-8", newline="") as stream:
        for row_index, (row, fresh) in enumerate(zip(csv.DictReader(stream), expected, strict=True), start=2):
            for key, value in fresh.items():
                if key in NUMERIC and value != "":
                    old = float(row[key])
                    maximum = max(maximum, abs(old - value))
                    require(np.isclose(old, value, rtol=1e-12, atol=1e-9), f"{path.name}:{row_index} {key}")
                else:
                    require(row[key] == str(value), f"{path.name}:{row_index} {key}")
    return maximum


def verify(out, plan, source_sha):
    runs = [p for p in RESULTS.glob("run_*") if (p / "execution.json").exists()
            and read(p / "execution.json")["state"] == "completed"]
    require(len(runs) == 1, "Verify requires exactly one completed Run")
    prior = runs[0]
    status = read(prior / "execution.json")
    require(status["pycharm_hosted"] and status["exit_code"] == 0, "Source Run did not complete in PyCharm")
    manifest = read(prior / "output_manifest.json")
    require(manifest["source_manifest_sha256"] == source_sha, "Source revision differs")
    for file, sha in manifest["files"].items():
        check_hash(inside(prior, file), sha)
    tables, fingerprints, _, timings = analytical_pass(out, plan, source_sha, True)
    require(fingerprints == read(prior / "fingerprints.json"), "Target inputs, predictions or policy replay differ")
    errors = [compare_csv(prior / file, rows) for file, rows in zip(CSV_OUTPUTS, tables, strict=True)]
    decision = describe(plan, tables)["promote_weekly"]
    require(decision == read(prior / "summary.json")["promote_weekly"], "Decision differs")
    write(out / "verification.json", {
        "passed": True, "run_id": prior.name, "run_output_sha256": digest(prior / "output_manifest.json"),
        "verified_files": len(manifest["files"]), "replayed_years": plan["years"],
        "regenerated_frozen_cases": sum(len(y["raw_by_case"]) for y in fingerprints.values()),
        "num_rows": dict(zip(CSV_OUTPUTS, map(len, tables), strict=True)),
        "max_numeric_difference": max(errors), "promote_weekly": decision,
    })
    write(out / "runtime.json", timings)
    seal(out, source_sha)
    LOG.info("VERIFY PASS | %s files | %s weekly decisions | maximum discrepancy %.3g",
             len(manifest["files"]), len(tables[3]), max(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "verify"))
    args = parser.parse_args()
    hosted = os.environ.get("PYCHARM_HOSTED") == "1"
    require(hosted, "Use the project's PyCharm configuration")
    out = RESULTS / f"{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(sys.stdout), logging.FileHandler(out / "console.log", encoding="utf-8"),
    ])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    initial = {"mode": args.mode, "started_at": now(), "state": "running", "pycharm_hosted": hosted,
               "python": sys.executable, "pid": os.getpid(), "parent_pid": os.getppid()}
    write(out / "execution.json", initial)
    LOG.info("PyCharm %s | %s", args.mode, out)
    try:
        plan, source_sha = load_plan()
        if args.mode == "run":
            require(not any((p / "output_manifest.json").exists() for p in RESULTS.glob("run_*") if p != out),
                    "Completed Run already exists")
            run(out, plan, source_sha)
        else:
            verify(out, plan, source_sha)
    except Exception:
        LOG.exception("%s failed", args.mode)
        write(out / "execution.json", {**initial, "state": "failed", "finished_at": now(), "exit_code": 1})
        return 1
    LOG.info("EXP144 %s completed", args.mode)
    write(out / "execution.json", {**initial, "state": "completed", "finished_at": now(), "exit_code": 0})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
