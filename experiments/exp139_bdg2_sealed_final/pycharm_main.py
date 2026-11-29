"""Admit the exact BDG2 task, run the authorized final test once, and verify it."""

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from artifact_audit import DEV, HERE, METRICS, ROOT, check_hash, digest, inside, now, read, require, source_check, table, write
from evaluate import EXAMPLES, anchor_metrics, case_statistics, decisions, example_origins, scales
from final_data import augment, build_windows, groups, verify_sources
from inference import environment
from inputs import csv_rows
from metrics import compare, group_for_verification, independent
from replay import compare_forecast, expected_forecasts, forecast, open_development, prepare, restore_for_rehearsal, write_precommit
from reporting import figures, write_report
from role_data import FIELDS, array_digest

RESULTS = HERE / "results"
ATTEMPT = RESULTS / "FINAL_ATTEMPT.json"
LOG = logging.getLogger("exp139")


def original_rehearsal(config, cases):
    previous = config["frozen_rehearsal"]
    pin = Path(previous["path"])
    require(pin.resolve().is_relative_to(ROOT), "Rehearsal provenance escaped workspace")
    check_hash(pin, previous["sha256"])
    receipt = read(pin)
    require(receipt["runs"]["run"] == previous["run"] and receipt["verification"]["passed"]
            and not receipt["final_test_loaded"], "The independent rehearsal provenance differs")
    check_hash(HERE / "FINAL_VALIDATION_PLAN.md", previous["plan_sha256"])
    base = inside(ROOT, previous["run"]["path"])
    check_hash(base / "output_manifest.json", previous["run"]["output_manifest_sha256"])
    manifest = read(base / "output_manifest.json")["files"]
    check_hash(base / "selection_lock.json", manifest["selection_lock.json"])
    lock = read(base / "selection_lock.json")
    require(lock["cases"] == cases and lock["plan_sha256"] == previous["plan_sha256"], "Forecast identities changed since EXP138")
    return digest(base / "selection_lock.json")


def output_hashes(directory):
    return {p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name != "output_manifest.json"}


def latest_preflight():
    for p in sorted(RESULTS.glob("preflight_*"), reverse=True):
        if (p / "output_manifest.json").is_file() and read(p / "status.json")["state"] == "completed":
            manifest = read(p / "output_manifest.json")["files"]
            check_hash(p / "preflight.json", manifest["preflight.json"])
            return p, read(p / "preflight.json")
    raise FileNotFoundError("No completed exposed-development preflight")


def final_declaration(config, cases, choices, rehearsal_sha, preflight_dir, preflight):
    auth = config["authorization"]
    require(auth["from"] == "user" and auth["maximum_formal_launches"] == 1
            and sorted(auth["sites"]) == sorted(config["sealed_sites"])
            and auth["reply"] == "明确授权读取三个封存站并进行一次正式终测", "Final sites are sealed")
    require(preflight["source_manifest_sha256"] == digest(HERE / "source_manifest.json")
            and preflight["all_development_arrays_bit_exact"] and preflight["replayed_cases_bit_exact"] == len(cases)
            and not preflight["final_test_loaded"], "Preflight did not prove the locked evaluation path")
    require(set(choices.values()) == {config["primary_evaluation"]["focus"]}, "Historical monitor selections differ")
    return {"experiment": config["experiment"], "role": "monitor", "locked_at": now(), "authorized_for": config["target_role"],
            "sites": sorted(config["sealed_sites"]), "cases": cases, "choices": choices,
            "plan_sha256": config["frozen_rehearsal"]["plan_sha256"], "rehearsal_lock_sha256": rehearsal_sha,
            "source_manifest_sha256": digest(HERE / "source_manifest.json"),
            "authority": auth, "official": config["official"], "historical_window_policy": config["window"],
            "preflight_sha256": digest(preflight_dir / "preflight.json")}


def begin_final(*, config, out, cases, choices, rehearsal_sha, preflight_dir, preflight):
    lock = final_declaration(config, cases, choices, rehearsal_sha, preflight_dir, preflight)
    auth = lock["authority"]
    write(out / "selection_lock.json", lock)
    marker = {"run": out.name, "opened_at": now(), "selection_lock_sha256": digest(out / "selection_lock.json"),
              "authorization": auth}
    import json

    with ATTEMPT.open("x", encoding="utf-8", newline="\n") as destination:
        json.dump(marker, destination, indent=2, ensure_ascii=False, allow_nan=False)
        destination.write("\n")
        destination.flush()
        os.fsync(destination.fileno())
    LOG.info("Committed one authorized final launch at %s", marker["opened_at"])
    return digest(out / "selection_lock.json")


def compare_development(part, config):
    spec = config["inputs"]["caches"][DEV]
    check_hash(spec["path"], spec["sha256"])
    result = {}
    with np.load(spec["path"], allow_pickle=False) as old:
        for name in FIELDS:
            value = old[name]
            # Unicode width may differ between equal string arrays. All numeric fields also match their byte hashes.
            equal = np.array_equal(part[name], value)
            if value.dtype.kind != "U":
                equal = equal and array_digest(part[name]) == array_digest(value)
            result[name] = bool(equal)
    require(all(result.values()), f"New raw-data preparation differs from the archival development cache: {result}")
    return result


def analyze(config, out, formal):
    started = perf_counter()
    platform = environment()
    source = verify_sources(config)
    archive, cases, choices, previous = prepare(config)
    rehearsal_sha = original_rehearsal(config, cases)
    if formal:
        require(not ATTEMPT.exists(), "The one-time authorized final attempt is already recorded")
        preflight_dir, preflight = latest_preflight()
        lock_sha = begin_final(config=config, out=out, cases=cases, choices=choices, rehearsal_sha=rehearsal_sha,
                               preflight_dir=preflight_dir, preflight=preflight)
        part, quality, support, access = build_windows(config, config["target_role"], opened=True)
        archived_paths = None
    else:
        _, lock_sha = write_precommit(out, config, cases, choices, previous)
        open_development(archive, out, lock_sha)
        part, quality, support, access = build_windows(config, "validation")
        membership = compare_development(part, config)
        archived_paths = expected_forecasts(archive, cases)
    require(all(s["n_eligible"] and s["n_origins"] for s in support), "An assigned site has insufficient eligible buildings")
    require(len(support) == (3 if formal else 5), "Unexpected number of sites")
    write(out / "numeric_access.json", {**access, "read_completed_at": now(), "selection_lock_sha256": lock_sha,
                                      "final_test_loaded": formal})
    table(out / "building_eligibility.csv", quality)
    table(out / "population.csv", support)
    group = groups(part)
    if formal:
        np.savez_compressed(out / "admitted_final_windows.npz", **part)
    encoding = archive.audit["fit_features"]
    feature_sha = augment(config, part, group, encoding)
    if not formal:
        spec = config["inputs"]["caches"][DEV]
        require(feature_sha == {"base_feature_sha256": spec["feature_sha256"], "augmented_feature_sha256": spec["augmented_sha256"]},
                "Raw developer reconstruction features differ")
    else:
        write(out / "final_input_manifest.json", {"files": {
            "admitted_final_windows.npz": digest(out / "admitted_final_windows.npz"),
            "numeric_access.json": digest(out / "numeric_access.json"), "building_eligibility.csv": digest(out / "building_eligibility.csv"),
            "population.csv": digest(out / "population.csv"),
        }, "source": source, "features": feature_sha, "locked_at": now(), "selection_lock_sha256": lock_sha})
        (out / "predictions").mkdir()
    LOG.info("Admitted %s sites, %s buildings and %s windows", len(support), len(group["buildings"]), len(part["X"]))
    anchor = anchor_metrics(part, group)
    site_ids = [s["site_id"] for s in support]
    selected, examples = example_origins(part, group, site_ids)
    bins = scales(part, group, archive.audit["scale_cutoffs_kwh"], config, site_ids)
    counts = [[], [], [], [], []]
    forecasts = []
    width = len(encoding["categories"]) + 3
    for j, case in enumerate(cases, start=1):
        model = restore_for_rehearsal(case, width, config)
        common = {name: case[name] for name in ("case_id", "method", "seed")}
        if formal:
            tick = perf_counter()
            values = forecast(case, model, part, config)
            elapsed = perf_counter() - tick
            require(values.shape == part["y"].shape and np.isfinite(values).all(), "Prediction geometry or values differ")
            path = out / "predictions" / (case["case_id"] + ".npy")
            np.save(path, values, allow_pickle=False)
            proof = {**common, "file": path.relative_to(out).as_posix(), "sha256": digest(path), "array_sha256": array_digest(values),
                     "n_origins": len(values), "inference_seconds": elapsed, "weight": case["weight"]}
        else:
            values, proof = compare_forecast(case, model, part, *archived_paths[case["case_id"]], config)
        del model
        for destination, records in zip(counts, case_statistics(common, values, part, group, bins, config, anchor), strict=True):
            destination.extend(records)
        if common["method"] in EXAMPLES:
            for s, i in selected.items():
                examples[s]["methods"][common["method"]].append(values[i].tolist())
        forecasts.append(proof)
        LOG.info("Forecasted and scored %s/%s %s", j, len(cases), case["case_id"])
    measurements = decisions(counts[0], counts[1], counts[2], config, formal)
    for name, rows in zip(("case_metrics.csv", "site_metrics.csv", "scale_slices.csv", "building_contributions.csv",
                           "floor_sensitivity.csv"), counts, strict=True):
        table(out / name, rows)
    for name in ("site_differences", "seed_differences", "selection_transfer", "scale_effects", "scale_low_vs_high"):
        table(out / (name + ".csv"), measurements[name])
    write(out / "forecast_manifest.json", forecasts)
    write(out / "representative_examples.json", examples)
    summary = {"role": config["target_role"] if formal else DEV, "support": support, "results": measurements,
               "origins": len(part["X"]), "buildings": len(group["buildings"]), "cases": len(cases), "source_sha256": source,
               "forecast_input_features": feature_sha, "runtime": platform, "selection_lock_sha256": lock_sha,
               "new_optimizer_updates": 0, "final_test_loaded": formal}
    # The original curve contains already exposed training and development evidence only.
    archive.passed_monitor_lock = True
    curves = archive.file("baseline", "figures/06_training_validation.png")
    figures(config, out, measurements, examples, counts[-1], formal)
    write_report(config, out, summary, curves, formal)
    write(out / "summary.json", {**summary, "elapsed_seconds": perf_counter() - started})
    if not formal:
        proof = {"passed": True, "source_manifest_sha256": digest(HERE / "source_manifest.json"),
                 "all_development_arrays_bit_exact": all(membership.values()), "field_matches": membership,
                 "replayed_cases_bit_exact": sum(r["bit_exact"] for r in forecasts),
                 "features": feature_sha, "final_test_loaded": False}
        write(out / "preflight.json", proof)
        draft = final_declaration(config, cases, choices, rehearsal_sha, out, proof)
        write(out / "authorization_preflight.json", {"final_precommit_constructed": True, "sites": draft["sites"],
                                                      "plan_sha256": draft["plan_sha256"], "final_test_loaded": False})


def verify(config, out):
    start = perf_counter()
    attempt = read(ATTEMPT)
    original = inside(RESULTS, attempt["run"])
    require(read(original / "status.json")["state"] == "completed", "The single authorized run has not completed")
    stored = read(original / "output_manifest.json")["files"]
    require(output_hashes(original) == stored, "Final output identity differs")
    lock_path = original / "selection_lock.json"
    source = read(original / "numeric_access.json")
    lock = read(lock_path)
    lock_sha = check_hash(lock_path, attempt["selection_lock_sha256"])
    require(lock["source_manifest_sha256"] == digest(HERE / "source_manifest.json")
            and lock["plan_sha256"] == digest(HERE / "FINAL_VALIDATION_PLAN.md")
            and lock_sha == source["selection_lock_sha256"] and lock["locked_at"] < attempt["opened_at"] < source["read_completed_at"],
            "Different lock or opened out of order")
    cache = original / "admitted_final_windows.npz"
    final_input = read(original / "final_input_manifest.json")
    check_hash(cache, final_input["files"][cache.name])
    with np.load(cache, allow_pickle=False) as npz:
        part = {field: npz[field] for field in FIELDS}
    require(sorted(set(part["site_id"].tolist())) == sorted(config["sealed_sites"]), "Different final role")
    indexed = group_for_verification(part)
    saved = {(r["case_id"], int(r["horizon"])): {k: float(r[k]) for k in METRICS}
              for r in csv_rows(original / "case_metrics.csv")}
    floor_reference = {(r["case_id"], int(r["floor_kwh"])): float(r["normalized_rmse"])
                       for r in csv_rows(original / "floor_sensitivity.csv")}
    n, n_floor, largest = 0, 0, 0.
    metric_tol = config["tolerances"]
    for c, row in zip(lock["cases"], read(original / "forecast_manifest.json"), strict=True):
        require(c["case_id"] == row["case_id"] and c["weight"] == row["weight"], "Archived forecast identity changed")
        path = inside(original, row["file"])
        check_hash(path, row["sha256"])
        prediction = np.load(path, allow_pickle=False, mmap_mode="r")
        require(array_digest(prediction) == row["array_sha256"], "Forecast values differ")
        for horizon in config["horizons"]:
            actual = independent({**part, "y": part["y"][:, :horizon]}, prediction[:, :horizon], indexed)
            largest = max(largest, compare(actual, saved[row["case_id"], horizon], config))
            n += 1
        for floor in config["floors_kwh"]:
            actual = independent({**part, "scale": np.maximum(part["scale"], floor)}, prediction, indexed)["normalized_rmse"]
            expected = floor_reference[row["case_id"], floor]
            require(np.isclose(actual, expected, rtol=metric_tol["metric_rtol"], atol=metric_tol["metric_atol"]), "Floor score differs")
            largest = max(largest, abs(expected - actual))
            n_floor += 1
    qualitative = decisions(
        [dict(r, seed=int(r["seed"]) if r["seed"] else None, horizon=int(r["horizon"]),
              kwh_rmse=float(r["kwh_rmse"]), normalized_rmse=float(r["normalized_rmse"]),
              dual_score=float(r["dual_score"]) if r["dual_score"] else None) for r in csv_rows(original / "case_metrics.csv")],
        [dict(r, seed=int(r["seed"]) if r["seed"] else None, horizon=int(r["horizon"]),
              kwh_rmse=float(r["kwh_rmse"]), normalized_rmse=float(r["normalized_rmse"])) for r in csv_rows(original / "site_metrics.csv")],
        [dict(r, seed=int(r["seed"]) if r["seed"] else None, n_buildings=int(r["n_buildings"]),
              kwh_rmse=float(r["kwh_rmse"]) if r["kwh_rmse"] else None,
              normalized_rmse=float(r["normalized_rmse"]) if r["normalized_rmse"] else None)
         for r in csv_rows(original / "scale_slices.csv")], config, True,
    )
    require(qualitative == read(original / "summary.json")["results"], "Prespecified conclusion or subgroup results differ")
    write(out / "verification.json", {"passed": True, "run": str(original), "verified_files": len(stored),
                                      "independent_horizon_groups": n, "independent_floor_groups": n_floor,
                                      "max_score_difference": largest, "primary_decision_verified": True,
                                      "source_reopened": False, "elapsed_seconds": perf_counter() - start})
    LOG.info("Verified %s cases across %s independent score groups", len(lock["cases"]), n + n_floor)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    stages = arg.add_mutually_exclusive_group(required=True)
    stages.add_argument("--preflight", action="store_true")
    stages.add_argument("--final", action="store_true")
    stages.add_argument("--verify", action="store_true")
    args = arg.parse_args()
    config = source_check()
    require(os.getenv("PYCHARM_HOSTED") == "1", "Use the frozen PyCharm run configurations")
    phase = "preflight" if args.preflight else "final" if args.final else "verify"
    out = RESULTS / f"{phase}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    shutil.copyfile(HERE / "source_manifest.json", out / "source_manifest.json")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "console.log", encoding="utf-8")])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    execution = {"started_at": now(), "phase": phase, "pid": os.getpid(), "pycharm_hosted": True,
                 "python": sys.executable, "path": str(out)}
    write(out / "execution.json", execution)
    write(out / "status.json", {**execution, "state": "running"})
    LOG.info("EXP139 %s PID=%s OUTPUT=%s", phase, os.getpid(), out)
    try:
        if args.verify:
            verify(config, out)
        else:
            analyze(config, out, args.final)
    except BaseException:
        LOG.exception("EXP139 %s failed", phase)
        write(out / "status.json", {**execution, "ended_at": now(), "state": "failed"})
        raise
    else:
        write(out / "status.json", {**execution, "ended_at": now(), "state": "completed"})
        LOG.info("EXP139 %s completed", phase)
        logging.shutdown()
        write(out / "output_manifest.json", {"files": output_hashes(out)})


if __name__ == "__main__":
    main()
