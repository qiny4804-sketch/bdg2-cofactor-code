"""Reproduce the locked BDG2 building and monitor sensitivity analysis."""

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime
from time import perf_counter

from artifact_audit import DEV, HERE, METRICS, check_hash, digest, inside, now, read, require, source_check, table, write
from diagnostics import building_influence, monitor_lock, scale_effects, transfer_rows
from inputs import Archives, buildings, close, csv_rows, site_inputs, validate_case_matrix
from reporting import draw_figures, graphics, publication_summary, report
from verification import building_reduction, monitor_reduction, rank_cases, scale_reduction, transfer_reduction
from window_diagnostic import audit_focus_window

RESULTS = HERE / "results"
LOG = logging.getLogger("exp136")


def load_monitor(config):
    archive = Archives(config)
    historical = read(archive.file("baseline", "selection_lock.json"))
    require(historical["role"] == "monitor" and not historical["development_accessed"], "Invalid historical role receipt")
    cases = validate_case_matrix(historical, config)
    monitor = site_inputs(archive, "monitor", cases, config)
    return archive, historical, cases, monitor


def preflight(config, out):
    graphics(config)
    import matplotlib

    archive, historical, cases, monitor = load_monitor(config)
    tiny = [{"method": "seven_day_mean"}, {"method": "example"}]
    triangle = rank_cases([[2., 8.], [4., 2.]], tiny, config)
    require(triangle["kwh_rmse"][0][0] == "seven_day_mean" and triangle["normalized_rmse"][0][0] == "example",
            "Unexpected benchmark objective ordering")
    close(triangle["dual_score"][0][1], 2 ** -.5, config, "Synthetic dual calculation")
    require(not archive.passed_monitor_lock and len(config["dev_sites"]) == 5 and len(config["monitor_sites"]) == 9,
            "Unexpected role access or population")
    receipt = {"passed": True, "matplotlib": matplotlib.__version__, "case_count": len(cases),
               "monitor_aggregate_delta": monitor["max_aggregate_difference"], "input_receipts": archive.receipts,
               "opened_roles": ["monitor"], "raw_caches_opened": []}
    write(out / "preflight.json", receipt)
    LOG.info("Preflight passed for %s locked cases and %s monitor sites", len(cases), len(monitor["sites"]))


def analyze(config, out):
    started = perf_counter()
    archive, historical, cases, monitor = load_monitor(config)
    source = digest(HERE / "source_manifest.json")
    lock = monitor_lock(monitor, cases, historical, config, source, config["parents"]["baseline"]["sha256"])
    write(out / "composition_lock.json", lock)
    lock_sha = digest(out / "composition_lock.json")
    LOG.info("Locked %s monitor site configurations with digest %s", len(lock["scenarios"]), lock_sha)
    monitor_seconds = perf_counter() - started
    archive.open_development(out, lock_sha, out / "development_access.json")
    dev = site_inputs(archive, DEV, cases, config)
    building = buildings(archive, cases, dev, config)
    archived = csv_rows(archive.file("baseline", "development_conditions.csv"))
    support, conditions, pairs, delta = scale_effects(building, cases, config, archived)
    contributions, concentration, perturbations = building_influence(building, cases, config)
    transfer = transfer_rows(lock, dev, cases, config)
    focus = next(r for r in concentration if r["metric"] == "normalized_rmse" and r["method"] == config["focus_method"]
                 and r["horizon"] == config["horizon"])
    window = audit_focus_window(archive, config, building, focus, cases)
    write(out / "window_diagnostic.json", window)
    summary = publication_summary(concentration, perturbations, conditions, pairs, transfer, config)
    summary["window_diagnostic"] = window
    datasets = {
        "site_scale_support.csv": support, "site_scale_effects.csv": conditions, "site_scale_pairs.csv": pairs,
        "building_contributions.csv": contributions, "error_concentration.csv": concentration,
        "development_perturbations.csv": perturbations, "monitor_transfer.csv": transfer,
    }
    for name, rows in datasets.items():
        table(out / name, rows)
    data_seconds = perf_counter() - started - monitor_seconds
    inherited_figures = [
        ("历史训练和验证曲线", archive.file("baseline", "figures/06_training_validation.png")),
        ("固定站点真值和预测曲线", archive.file("baseline", "figures/08_fixed_forecasts.png")),
    ]
    write(out / "input_receipt.json", {
        **archive.receipts, "checked_prediction_sha256": {r["case_id"]: r["sha256"] for r in window["seeds"]},
        "development_cache_sha256": window["cache_sha256"], "max_building_to_site_difference": building["max_site_difference"],
        "max_site_to_development_difference": dev["max_aggregate_difference"], "max_subgroup_difference": delta,
        "training_and_checkpoint_reload": "Inherited EXP134 and EXP135 verification",
    })
    plt = graphics(config)
    draw_figures(plt, out / "figures", {m["id"]: m["label"] for m in config["methods"]}, concentration,
                 conditions, summary, config)
    report(config, out, summary, archive.audit["scale_cutoffs_kwh"], inherited_figures)
    summary.update({
        "cases": len(cases), "methods": len(config["methods"]), "monitor_configurations": len(lock["scenarios"]),
        "development_rank_configurations": 1 + len(config["dev_sites"]) + len(building["ids"]),
        "composition_lock_sha256": lock_sha, "buildings": len(building["ids"]), "figure_count": 4,
        "timing_seconds": {"monitor_and_lock": monitor_seconds, "development_and_tables": data_seconds,
                           "figures_and_report": perf_counter() - started - monitor_seconds - data_seconds,
                           "total": perf_counter() - started}, "new_predictions": 0,
    })
    write(out / "summary.json", summary)
    LOG.info("Analyzed %s buildings, %s site configurations and %s matched forecasts",
             len(building["ids"]), len(lock["scenarios"]), len(cases))


def output_files(directory):
    return {file.relative_to(directory).as_posix(): digest(file)
            for file in sorted(directory.rglob("*")) if file.is_file() and file.name != "output_manifest.json"}


def verify(config, run, out):
    started = perf_counter()
    require(read(run / "status.json")["state"] == "completed", "Analysis has not completed")
    declared = read(run / "output_manifest.json")["files"]
    require(output_files(run) == declared, "Analysis outputs changed")
    lock = read(run / "composition_lock.json")
    lock_sha = digest(run / "composition_lock.json")
    access = read(run / "development_access.json")
    require(lock_sha == access["selection_sha256"] and lock["locked_at"] < access["opened_at"]
            and not access["final_test_loaded"], "Development accessed without its monitor commit")
    require(lock["source_manifest_sha256"] == digest(HERE / "source_manifest.json")
            and lock["lineage_sha256"] == config["parents"]["baseline"]["sha256"], "Different protocol or lineage lock")
    archive, historical, cases, monitor = load_monitor(config)
    require(lock["cases"] == cases and lock["scenarios"][0]["choices"] == historical["choices"], "Initial lock differs")
    n_monitor, difference_monitor = monitor_reduction(lock, monitor, config)
    archive.open_development(run, lock_sha)
    dev = site_inputs(archive, DEV, cases, config)
    b = buildings(archive, cases, dev, config)
    n_rank, difference_rank = building_reduction(run, b, cases, config)
    scales = scale_reduction(run, b, cases, config)
    n_transfer, difference_transfer = transfer_reduction(run, lock, dev, config)
    observed = read(run / "window_diagnostic.json")
    h = config["horizon"]
    building_contrib = [r for r in csv_rows(run / "building_contributions.csv")
                        if r["method"] == config["focus_method"] and int(r["horizon"]) == h]
    largest = max(building_contrib, key=lambda r: float(r["normalized_rmse"]))
    fraction = float(largest["normalized_rmse"]) / sum(float(r["normalized_rmse"]) for r in building_contrib)
    close(fraction, observed["macro_building_fraction"], config, "Diagnostic focus contribution")
    rebuilt = audit_focus_window(archive, config, b, {"building_id": largest["building_id"], "site_id": largest["site_id"],
                                                      "building_fraction": observed["macro_building_fraction"]}, cases)
    require(rebuilt == observed, "The cached window diagnostic did not replay")
    write(out / "verification.json", {
        "passed": True, "run": str(run), "output_files_hashed": len(declared),
        "independent_monitor_rank_groups": n_monitor, "independent_development_rank_groups": n_rank,
        "independent_transfer_groups": n_transfer, "scale_reduction": scales,
        "maximum_absolute_difference": max(difference_monitor, difference_rank, difference_transfer,
                                           scales["max_difference"], scales["paired_max_difference"]),
        "focus_window_replayed": True, "diagnostic_forecasts_checked": len(rebuilt["seeds"]),
        "selection_lock_sha256": lock_sha, "old_weights_reused": True, "final_test_loaded": False,
        "seconds": perf_counter() - started,
    })
    LOG.info("Verify passed for %s artifacts and %s ranking rows", len(declared), n_monitor + n_rank)


def most_recent_result():
    for path in sorted(RESULTS.glob("stability_*"), reverse=True):
        if (path / "output_manifest.json").is_file() and read(path / "status.json")["state"] == "completed":
            return path
    raise FileNotFoundError("No completed EXP136 result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--run-dir", help="Completed result directory for verification")
    args = parser.parse_args()
    config = source_check()
    phase = "preflight" if args.preflight else "verify" if args.verify else "stability"
    out = RESULTS / f"{phase}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    shutil.copyfile(HERE / "source_manifest.json", out / "source_manifest.json")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "console.log", encoding="utf-8")])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    receipt = {"phase": phase, "started_at": now(), "pid": os.getpid(), "pycharm_hosted": os.getenv("PYCHARM_HOSTED") == "1",
               "python": sys.executable, "path": str(out)}
    write(out / "execution.json", receipt)
    write(out / "status.json", {**receipt, "state": "running"})
    LOG.info("EXP136 %s PID=%s OUTPUT=%s", phase, os.getpid(), out)
    try:
        if args.preflight:
            preflight(config, out)
        elif args.verify:
            verify(config, inside(RESULTS, args.run_dir) if args.run_dir else most_recent_result(), out)
        else:
            analyze(config, out)
    except BaseException:
        LOG.exception("EXP136 %s failed", phase)
        write(out / "status.json", {**receipt, "state": "failed", "ended_at": now()})
        raise
    else:
        write(out / "status.json", {**receipt, "state": "completed", "ended_at": now()})
        LOG.info("EXP136 %s completed", phase)
        logging.shutdown()
        write(out / "output_manifest.json", {"files": output_files(out)})


if __name__ == "__main__":
    main()
