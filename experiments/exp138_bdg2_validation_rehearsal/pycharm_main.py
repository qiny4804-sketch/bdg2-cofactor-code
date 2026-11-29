"""Run the full locked development replay and independently verify its outputs."""

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from artifact_audit import DEV, HERE, METRICS, check_hash, digest, inside, now, read, require, source_check, table, write
from inference import environment
from inputs import csv_rows, site_inputs
from metrics import compare, group_for_verification, independent, macro, scores
from replay import compare_forecast, expected_forecasts, open_development, prepare, restore_for_rehearsal, write_precommit
from report import METHODS_TO_PLOT, evidence, figures, plotting, write_report
from role_data import add_features, array_digest, load_role

RESULTS = HERE / "results"
LOG = logging.getLogger("exp138")


def audit_config(config):
    require(set(config["inputs"]["caches"]) == {DEV} and config["horizons"] == [6, 12, 24],
            "Unexpected rehearsal cache or horizon")
    require(not set(config["sites_dev"]).intersection(config["sealed_sites"]), "Development contains a sealed site")
    require(config["primary_evaluation"]["roles_approved_here"] == [DEV], "Different role approval")


def preflight(config, out):
    plotting(config)
    runtime = environment()
    archive, cases, choices, inherited = prepare(config)
    tiny = {"y": np.array([[1.], [2.]]), "scale": np.array([1., 2.])}
    groups = {"counts": np.array([1, 1]), "inverse": np.array([0, 1]), "sites": np.array(["a", "b"])}
    result, _ = macro(scores(np.array([[3.], [6.]]), tiny, groups, [1])[1], groups["sites"])
    compare(result, {"kwh_rmse": 3., "normalized_rmse": 2.}, config)
    require(not archive.passed_monitor_lock, "Preflight accessed development")
    write(out / "preflight.json", {"passed": True, "checked_cases": len(cases), "choices": choices,
                                  "prior_selection_sha256": inherited, "development_cache_loaded": False, "cuda": runtime})
    LOG.info("Preflight passed for %s cases; no role cache opened", len(cases))


def demo_origins(part, groups, config):
    chosen, cases = {}, {}
    for site in config["sites_dev"]:
        index = np.flatnonzero(groups["sites"] == site)[0]
        window = np.flatnonzero(groups["inverse"] == index)
        ordered = window[np.argsort(part["origin_s"][window], kind="stable")]
        pick = int(ordered[(len(ordered) - 1) // 2])
        chosen[site] = pick
        cases[site] = {"building_id": str(groups["buildings"][index]),
                       "origin": str(np.datetime64(int(part["origin_s"][pick]), "s")).replace("T", " "),
                       "observed_kwh": part["y"][pick].tolist(), "cases": {m: [] for m in METHODS_TO_PLOT}}
    return chosen, cases


def scale_groups(part, groups, archive, config):
    order = np.argsort(groups["inverse"], kind="stable")
    segments = np.split(order, np.cumsum(groups["counts"])[:-1])
    median = [np.median(part["scale"][idx]) for idx in segments]
    assignment = np.searchsorted(archive.audit["scale_cutoffs_kwh"], median, side="left")
    for s in config["sites_dev"]:
        for i, label in enumerate(config["groups"]["labels"]):
            mask = (groups["sites"] == s) & (assignment == i)
            yield s, label, mask


def run(config, out):
    start = perf_counter()
    runtime = environment()
    archive, cases, choices, upstream = prepare(config)
    _, lock_sha = write_precommit(out, config, cases, choices, upstream)
    LOG.info("Precommit saved with digest %s", lock_sha)
    open_development(archive, out, lock_sha)
    part, groups, access = load_role(config, DEV, (out, lock_sha))
    access["selection_sha256"] = lock_sha
    write(out / "development_access.json", access)
    encoding = archive.audit["fit_features"]
    add_features(config, DEV, part, groups, encoding)
    expected = expected_forecasts(archive, cases)
    panel = site_inputs(archive, DEV, cases, config)
    historical = {(r["case_id"], int(r["horizon"])): {key: float(r[key]) for key in METRICS}
                  for r in panel["aggregate_rows"]}
    width = len(encoding["categories"]) + 3
    selected, examples = demo_origins(part, groups, config)
    labels = list(scale_groups(part, groups, archive, config))
    replay, measures, sites, slices = [], [], [], []
    largest = 0.
    for index, case in enumerate(cases):
        model = restore_for_rehearsal(case, width, config)
        path, checksum = expected[case["case_id"]]
        values, proof = compare_forecast(case, model, part, path, checksum, config)
        del model
        replay.append(proof)
        LOG.info("Replayed %s/%s %s exact=%s", index + 1, len(cases), case["case_id"], proof["bit_exact"])
        by_horizon = scores(values, part, groups, config["horizons"])
        common = {key: case[key] for key in ("case_id", "method", "seed")}
        for h, error in by_horizon.items():
            overall, at_site = macro(error, groups["sites"])
            largest = max(largest, compare(overall, historical[case["case_id"], h], config))
            measures.append({**common, "horizon": h, **overall})
            for site, r in at_site.items():
                j = panel["sites"].index(site)
                expected_values = dict(zip(METRICS, panel["values"][config["horizons"].index(h), index, j], strict=True))
                largest = max(largest, compare(r, expected_values, config))
                sites.append({**common, "horizon": h, "site_id": site, **r})
        end = by_horizon[24]
        for site, group, mask in labels:
            n = int(mask.sum())
            stats = {key: float(vector[mask].mean()) for key, vector in end.items()} if n else dict.fromkeys(METRICS)
            slices.append({**common, "site_id": site, "scale_group": group, "n_buildings": n,
                           "enough_buildings": n >= config["groups"]["minimum_site_buildings"], **stats})
        if case["method"] in METHODS_TO_PLOT:
            for site, item in selected.items():
                examples[site]["cases"][case["method"]].append(values[item].tolist())
    write(out / "replay_receipts.json", replay)
    write(out / "representative_examples.json", examples)
    table(out / "case_metrics.csv", measures)
    table(out / "site_metrics.csv", sites)
    table(out / "scale_slices.csv", slices)
    summary = {
        "cases": len(replay), "origins": len(part["y"]), "methods": len(config["methods"]),
        "hourly_values": sum(r["n_hourly_predictions"] for r in replay), "bit_exact_cases": sum(r["bit_exact"] for r in replay),
        "max_difference_kwh": max(r["max_difference_kwh"] for r in replay),
        "largest_score_delta_from_archive": largest, "selection_lock_sha256": lock_sha,
        "diagnostic_on_exposed_development": evidence(config, measures, sites), "runtime": runtime,
        "new_training": 0, "final_test_loaded": False,
    }
    figures(config, out, measures, examples)
    write_report(config, out, summary, archive.file("baseline", "figures/06_training_validation.png"))
    write(out / "summary.json", {**summary, "elapsed_seconds": perf_counter() - start})
    LOG.info("%s/%s full cases bit-exact; %s hourly values checked", summary["bit_exact_cases"], len(replay), summary["hourly_values"])


def file_hashes(path):
    return {item.relative_to(path).as_posix(): digest(item) for item in sorted(path.rglob("*"))
            if item.is_file() and item.name != "output_manifest.json"}


def verify(config, run_dir, out):
    start = perf_counter()
    require(read(run_dir / "status.json")["state"] == "completed", "No completed rehearsal")
    declared = read(run_dir / "output_manifest.json")["files"]
    require(file_hashes(run_dir) == declared, "Rehearsal outputs changed")
    lock_file = run_dir / "selection_lock.json"
    lock = read(lock_file)
    sha = digest(lock_file)
    access = read(run_dir / "development_access.json")
    require(access["selection_sha256"] == sha and lock["locked_at"] < access["loaded_at"], "Invalid role-opening order")
    archive, cases, choices, previous = prepare(config)
    require(lock["prior_selection_sha256"] == previous and lock["plan_sha256"] == digest(HERE / "FINAL_VALIDATION_PLAN.md")
            and lock["source_manifest_sha256"] == digest(HERE / "source_manifest.json")
            and lock["cases"] == cases and lock["choices"] == choices, "Different analysis lock")
    open_development(archive, run_dir, sha)
    part, _, _ = load_role(config, DEV, (run_dir, sha))
    sources = expected_forecasts(archive, cases)
    prepared = group_for_verification(part)
    expected = {(r["case_id"], int(r["horizon"])): r for r in csv_rows(run_dir / "case_metrics.csv")}
    replay = read(run_dir / "replay_receipts.json")
    n, largest = 0, 0.
    for model, recorded in zip(cases, replay, strict=True):
        key = model["case_id"]
        p, checksum = sources[key]
        check_hash(p, checksum)
        y = np.load(p, allow_pickle=False, mmap_mode="r")
        require(recorded["case_id"] == key and recorded["prediction_archive_sha256"] == checksum
                and array_digest(y) == recorded["original_array_sha256"] and int(y.size) == recorded["n_hourly_predictions"],
                "Archived forecast identity differs")
        if recorded["bit_exact"]:
            require(recorded["replayed_array_sha256"] == recorded["original_array_sha256"], "Replay digest differs")
        else:
            require(model["kind"] == "ridge", "Non-exact neural replay")
        for h in config["horizons"]:
            independent_score = independent({**part, "y": part["y"][:, :h]}, y[:, :h], prepared)
            largest = max(largest, compare(independent_score, {k: float(expected[key, h][k]) for k in METRICS}, config))
            n += 1
    write(out / "verification.json", {
        "passed": True, "verified_output_files": len(declared), "verified_forecast_receipts": len(replay),
        "independent_score_groups": n, "independent_max_score_delta": largest,
        "verified_plan_sha256": lock["plan_sha256"], "selection_sha256": sha,
        "elapsed_seconds": perf_counter() - start, "final_test_loaded": False,
    })
    LOG.info("Verified %s forecast matrices and %s independent error groups", len(replay), n)


def latest():
    for path in sorted(RESULTS.glob("rehearsal_*"), reverse=True):
        if (path / "output_manifest.json").is_file() and read(path / "status.json")["state"] == "completed":
            return path
    raise FileNotFoundError("No completed rehearsal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--verify", action="store_true")
    parser.add_argument("--run-dir")
    args = parser.parse_args()
    config = source_check()
    audit_config(config)
    phase = "preflight" if args.preflight else "verify" if args.verify else "rehearsal"
    out = RESULTS / f"{phase}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    shutil.copyfile(HERE / "source_manifest.json", out / "source_manifest.json")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "console.log", encoding="utf-8")])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    execution = {"started_at": now(), "pycharm_hosted": os.getenv("PYCHARM_HOSTED") == "1", "phase": phase,
                 "pid": os.getpid(), "python": sys.executable, "path": str(out)}
    write(out / "execution.json", execution)
    write(out / "status.json", {**execution, "state": "running"})
    LOG.info("EXP138 %s PID=%s OUTPUT=%s", phase, os.getpid(), out)
    try:
        if args.preflight:
            preflight(config, out)
        elif args.verify:
            verify(config, inside(RESULTS, args.run_dir) if args.run_dir else latest(), out)
        else:
            run(config, out)
    except BaseException:
        LOG.exception("EXP138 %s failed", phase)
        write(out / "status.json", {**execution, "ended_at": now(), "state": "failed"})
        raise
    else:
        write(out / "status.json", {**execution, "ended_at": now(), "state": "completed"})
        LOG.info("EXP138 %s completed", phase)
        logging.shutdown()
        write(out / "output_manifest.json", {"files": file_hashes(out)})


if __name__ == "__main__":
    main()
