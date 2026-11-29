"""Run the fixed normalization diagnostic and audit source equality."""

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime
from io import BytesIO
from time import perf_counter

import numpy as np

from artifact_audit import DEV, HERE, digest, inside, now, read, require, source_check, table, write
from inputs import Archives, close, csv_rows, site_inputs, validate_case_matrix
from report import graphics, render, summarize
from score import build_reducer, evaluate, forecast_paths, transfer
from source_trace import audit, historical_window, selected_column

RESULTS = HERE / "results"
LOG = logging.getLogger("exp137")


def inputs(config):
    archive = Archives(config)
    inherited = read(archive.file("baseline", "selection_lock.json"))
    require(inherited["role"] == "monitor" and not inherited["development_accessed"], "Incompatible previous lock")
    require(config["floors_kwh"] == [1, 5, 10, 25, 50, 100]
            and tuple(config["caches"]) == ("monitor", DEV), "Incompatible diagnostic scope")
    cases = validate_case_matrix(inherited, config)
    return archive, inherited, cases


def rankings_close(actual, target, config):
    max_delta = 0.
    for metric, expected in target.items():
        order = actual[metric]
        require([r["method"] for r in order] == [r["method"] for r in expected], "Ranking differs")
        max_delta = max(max_delta, close([r["score"] for r in order], [r["score"] for r in expected], config, "Rank score"))
    return max_delta


def preflight(config, out):
    graphics(config)
    archive, _, cases = inputs(config)
    site_inputs(archive, "monitor", cases, config)
    paths = forecast_paths(archive, cases, "monitor")
    require(all(path.is_file() for path, _ in paths), "Monitor archive incomplete")
    sample = BytesIO(b"timestamp,other,selected,withheld\n2017-01-01 15:00:00,1,53,unused\n")
    require(selected_column(sample, "selected", {b"2017-01-01 15:00:00"}) == {b"2017-01-01 15:00:00": 53.},
            "Selected-column fixture did not reproduce")
    mse = np.array([4., 25., 16.])
    for independent in (False, True):
        close(build_reducer(np.array([0, 1, 0]), np.array([2, 1]), independent)(mse), [10 ** .5, 5.], config, "Synthetic RMSE")
    write(out / "preflight.json", {"passed": True, "archived_cases": len(cases), "scoring_cache_loaded": False,
                                  "development_accessed": False, "final_test_loaded": False})
    LOG.info("Preflight passed for %s archived forecasts and the selected-column parser", len(cases))


def run(config, out):
    start = perf_counter()
    archive, inherited, cases = inputs(config)
    mon_panel = site_inputs(archive, "monitor", cases, config)
    monitor, mon_rows, mon_receipt = evaluate(archive, config, "monitor", cases, mon_panel, None)
    rankings_close(monitor["1"], inherited["scores"], config)
    choices = {k: {rule: ranking[0]["method"] for rule, ranking in value.items()} for k, value in monitor.items()}
    lock = {"role": "monitor", "locked_at": now(), "development_loaded": False, "choices": choices,
            "rankings": monitor, "cases": cases, "source_manifest_sha256": digest(HERE / "source_manifest.json"),
            "parent_delivery_sha256": config["parents"]["baseline"]["sha256"]}
    path = out / "composition_lock.json"
    write(path, lock)
    lock_sha = digest(path)
    LOG.info("Monitor selections locked for %s floors, digest %s", len(choices), lock_sha)
    archive.open_development(out, lock_sha, out / "development_access.json")
    window = historical_window(config)
    dev_panel = site_inputs(archive, DEV, cases, config)
    dev, dev_rows, dev_receipt = evaluate(archive, config, DEV, cases, dev_panel, window["building_id"])
    trace, source = audit(archive, config, window)
    transfers = transfer(choices, dev)
    table(out / "source_trace.csv", trace)
    table(out / "floor_scores.csv", mon_rows + dev_rows)
    table(out / "selection_transfer.csv", transfers)
    write(out / "source_trace.json", source)
    write(out / "input_receipt.json", {**archive.receipts, "monitor": mon_receipt, "development": dev_receipt,
                                      "official_source_sha256": source["official_sha256"]})
    rows = summarize(config["floors_kwh"], monitor, dev, dev_rows, choices, transfers, config)
    render(config, out, monitor, dev, dev_rows, trace, source, rows)
    write(out / "summary.json", {"floors": rows, "source": source, "cases": len(cases), "methods": len(config["methods"]),
                                 "elapsed_seconds": perf_counter() - start, "new_training": 0, "final_test_loaded": False})
    LOG.info("Completed source trace and %s monitor/development case-floor rows", len(mon_rows) + len(dev_rows))


def output_files(directory):
    return {p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name != "output_manifest.json"}


def verify(config, source, out):
    start = perf_counter()
    require(read(source / "status.json")["state"] == "completed", "No completed run")
    declared = read(source / "output_manifest.json")["files"]
    require(output_files(source) == declared, "Run output hash mismatch")
    lock = read(source / "composition_lock.json")
    access = read(source / "development_access.json")
    checksum = digest(source / "composition_lock.json")
    require(lock["locked_at"] < access["opened_at"] and checksum == access["selection_sha256"] and not access["final_test_loaded"],
            "Missing development access ordering")
    require(lock["source_manifest_sha256"] == digest(HERE / "source_manifest.json")
            and lock["parent_delivery_sha256"] == config["parents"]["baseline"]["sha256"], "Different source lock")
    archive, _, cases = inputs(config)
    require(cases == lock["cases"], "Inherited case identity changed")
    mon_panel = site_inputs(archive, "monitor", cases, config)
    mon_rank, mon, _ = evaluate(archive, config, "monitor", cases, mon_panel, None, independent=True)
    for floor, value in mon_rank.items():
        rankings_close(value, lock["rankings"][floor], config)
        require({rule: rows[0]["method"] for rule, rows in value.items()} == lock["choices"][floor], "Monitor choice changed")
    archive.open_development(source, checksum)
    window = historical_window(config)
    dev_panel = site_inputs(archive, DEV, cases, config)
    dev_rank, dev, _ = evaluate(archive, config, DEV, cases, dev_panel, window["building_id"], independent=True)
    observed = csv_rows(source / "floor_scores.csv")
    require(len(observed) == len(mon) + len(dev), "Saved score matrix coverage differs")
    delta = 0.
    for previous, actual in zip(observed, mon + dev, strict=True):
        keys = ["normalized_rmse", "kwh_rmse", "dual_score", "n_windows_at_or_below_floor"]
        if actual["role"] == DEV:
            keys.append("focus_normalized_fraction")
        require(previous["case_id"] == actual["case_id"] and int(previous["floor_kwh"]) == actual["floor_kwh"]
                and previous["role"] == actual["role"], "Mismatched row identity")
        delta = max(delta, close([actual[k] for k in keys], [float(previous[k]) for k in keys], config, "Independent score"))
    actual_transfer = transfer(lock["choices"], dev_rank)
    for previous, actual in zip(csv_rows(source / "selection_transfer.csv"), actual_transfer, strict=True):
        require(previous["retrospective_best"] == actual["retrospective_best"]
                and int(previous["development_rank"]) == actual["development_rank"], "Transfer decision differs")
        close(actual["regret_pct"], float(previous["regret_pct"]), config, "Independent transfer regret")
    trace, info = audit(archive, config, window)
    require(info == read(source / "source_trace.json"), "Source trace summary differs")
    cached_trace = csv_rows(source / "source_trace.csv")
    for previous, actual in zip(cached_trace, trace, strict=True):
        require(all(previous[k] == ("" if v is None else str(v)) for k, v in actual.items()), "Source trace row differs")
    write(out / "verification.json", {"passed": True, "files_rehashed": len(declared), "independent_score_rows": len(observed),
                                      "independent_transfer_rows": len(actual_transfer), "source_hours_replayed": len(trace),
                                      "max_score_difference": delta, "selection_lock_sha256": checksum,
                                      "new_training": 0, "final_test_loaded": False, "elapsed_seconds": perf_counter() - start})
    LOG.info("Verified %s score rows, %s source hours and %s files", len(observed), len(trace), len(declared))


def latest():
    for path in sorted(RESULTS.glob("scale_floor_*"), reverse=True):
        if (path / "output_manifest.json").is_file() and read(path / "status.json")["state"] == "completed":
            return path
    raise FileNotFoundError("No completed EXP137 analysis")


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    mode = arg.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--verify", action="store_true")
    arg.add_argument("--run-dir")
    args = arg.parse_args()
    config = source_check()
    phase = "preflight" if args.preflight else "verify" if args.verify else "scale_floor"
    out = RESULTS / f"{phase}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    shutil.copyfile(HERE / "source_manifest.json", out / "source_manifest.json")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "console.log", encoding="utf-8")])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    receipt = {"started_at": now(), "pycharm_hosted": os.getenv("PYCHARM_HOSTED") == "1", "phase": phase,
               "pid": os.getpid(), "path": str(out), "python": sys.executable}
    write(out / "execution.json", receipt)
    write(out / "status.json", {**receipt, "state": "running"})
    LOG.info("EXP137 %s PID=%s OUTPUT=%s", phase, os.getpid(), out)
    try:
        if args.preflight:
            preflight(config, out)
        elif args.verify:
            verify(config, inside(RESULTS, args.run_dir) if args.run_dir else latest(), out)
        else:
            run(config, out)
    except BaseException:
        LOG.exception("EXP137 %s failed", phase)
        write(out / "status.json", {**receipt, "ended_at": now(), "state": "failed"})
        raise
    else:
        write(out / "status.json", {**receipt, "ended_at": now(), "state": "completed"})
        LOG.info("EXP137 %s completed", phase)
        logging.shutdown()
        write(out / "output_manifest.json", {"files": output_files(out)})


if __name__ == "__main__":
    main()
