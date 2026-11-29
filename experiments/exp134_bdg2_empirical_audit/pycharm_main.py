"""PyCharm entry point for the audited historical BDG2 empirical study."""

import argparse
import csv
import logging
import os
import shutil
import sys
from datetime import datetime
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from artifact_audit import (
    DEV, HERE, METRICS, admitted_cases, check_hash, development_index, development_prediction,
    digest, history, inside, now, read, require, source_check, table, verify_official, write,
)
from metrics import compare, group_for_verification, independent, macro, scores
from role_data import add_features, anchor_forecast, fit_features, load_role, role_isolation
from selection_analysis import dual, ordered_scores
from subgroup_analysis import fit_thresholds

LOG = logging.getLogger("exp134")
RESULTS = HERE / "results"


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def selected_path(name, prefix):
    if name:
        return inside(RESULTS, name)
    paths = sorted(RESULTS.glob(f"{prefix}_*"), reverse=True)
    for candidate in paths:
        status = candidate / "status.json"
        if status.is_file() and read(status)["state"] == "completed":
            return candidate
    raise FileNotFoundError(f"No completed {prefix} run")


def checkpoint(config, out):
    from inference import environment
    from plotting import matplotlib

    part = {
        "X": np.zeros((4, 168)), "y": np.zeros((4, 24)), "scale": np.array([1, 1, 2, 4]),
        "building_id": np.array(["a", "a", "b", "c"]), "site_id": np.array(["s", "s", "s", "t"]),
    }
    grouped = {"sites": np.array(["s", "s", "t"]), "counts": np.array([2, 1, 1]), "inverse": np.array([0, 0, 1, 2])}
    prediction = np.repeat(np.array([0., 4., 8., 20.])[:, None], 24, axis=1)
    result, _ = macro(scores(prediction, part, grouped, config["horizons"])[24], grouped["sites"])
    expected = {"kwh_rmse": ((8 + np.sqrt(8)) / 2 + 20) / 2,
                "normalized_rmse": ((4 + np.sqrt(8)) / 2 + 5) / 2}
    compare(result, expected, config)
    compare(result, independent(part, prediction, group_for_verification(part)), config)
    probe = np.array([[.1]], dtype=np.float64)
    require(anchor_forecast(probe).dtype == np.float32, "Historical anchor must use float32 forecasts")
    require(tuple(config["inputs"]["caches"]) == ("fit", "monitor", DEV), "Unexpected cache role in configuration")
    for phase in ("preflight", "audit", "analyze", "verify"):
        require(f"134_BDG2_Empirical_{phase.title()}" in (HERE / f"pycharm_{phase}.run.xml").read_text(encoding="utf-8"),
                f"Missing PyCharm phase: {phase}")
    result = {"passed": True, "runtime": environment(), "numpy": np.__version__,
              "matplotlib": {"version": matplotlib.__version__, "path": matplotlib.__file__},
              "formula_example": result, "opened_role_caches": []}
    write(out / "preflight.json", result)
    LOG.info("Preflight passed with %s", result["runtime"])


def run_audit(config, out):
    started = perf_counter()
    LOG.info("Checking pinned official artifacts and historical run/selection receipts")
    official = verify_official(config)
    runs, checks = history(config)
    cases = admitted_cases(config, runs)
    LOG.info("Admitted %s immutable forecasts for %s methods", len(cases), len(config["methods"]))
    LOG.info("Rebuilding fit-only thresholds and feature encodings")
    fit, groups, fit_receipt = load_role(config, "fit")
    cutoffs = fit_thresholds(fit, groups, config)
    features = fit_features(config, fit, groups["buildings"])
    fit_usage = add_features(config, "fit", fit, groups, features)
    fit_receipt["building_ids"] = groups["buildings"].tolist()
    fit_usage = sorted({row["primaryspaceusage"].strip().casefold() for row in fit_usage.values()} - {""})
    del fit, groups
    monitor, groups, monitor_receipt = load_role(config, "monitor")
    add_features(config, "monitor", monitor, groups, features)
    monitor_receipt["building_ids"] = groups["buildings"].tolist()
    role_isolation(fit_receipt, monitor_receipt)
    require(set(monitor_receipt["building_ids"]) <= set(fit_receipt["building_ids"]),
            "Monitor buildings differ from the training-site protocol")
    del monitor, groups
    total = {
        "historical_neural_trajectories": sum(case["kind"] == "neural" for case in cases),
        "historical_neural_updates": sum(case["budget"] for case in cases if case["kind"] == "neural"),
        "historical_ridge_fits": sum(case["kind"] == "ridge" for case in cases),
        "historical_neural_sampled_exposures": sum(case["sampled_exposures"] for case in cases if case["kind"] == "neural"),
        "historical_ridge_sampled_exposures_across_fits": sum(case["sampled_exposures"] for case in cases if case["kind"] == "ridge"),
        "historical_fit_seconds_sum": sum(case["history_fit_seconds"] for case in cases),
        "new_optimizer_updates": 0, "new_ridge_fits": 0,
    }
    audit = {
        "passed": True, "created_at": now(), "source_manifest_sha256": digest(HERE / "source_manifest.json"),
        "official_files": official, "official_target_csv_parsed": False, "history": checks, "cases": cases,
        "fit_receipt": fit_receipt, "monitor_receipt": monitor_receipt, "scale_cutoffs_kwh": cutoffs,
        "fit_features": features, "fit_building_usage": fit_usage, "cost": total,
        "development_prediction_or_targets_accessed": False, "final_test_loaded": False,
        "new_fit_needed_for_admitted_candidates": [], "pending_comparator": "TiDE",
        "duration_seconds": perf_counter() - started,
    }
    write(out / "comparability.json", audit)
    table(out / "comparability.csv", [
        {key: (value[1] if key in ("weight", "trace", "monitor") and value else value)
         for key, value in case.items() if key != "mirrors"}
        for case in cases
    ])
    markdown = [
        "# EXP134 历史产物可比性审计", "",
        "四轮历史记录共享官方输入、时间和站点角色、预处理特征及指标实现。"
        " 每轮历史开发访问都晚于该轮的权重锁。完整监控窗口用于选权和本轮全局方法选择。", "",
        "| 来源 | 已复用范围及保留记录 | 核验源码数 |", "| --- | --- | ---: |",
    ]
    markdown.extend(f"| {r['experiment']} | {r['scope']} | {r['source_files']} |" for r in checks)
    markdown.extend([
        "", f"本轮纳入 {len(cases)} 个固定预测实例。按来源权重、监控预测和训练曲线的 SHA-256 逐项准入，"
        "并核对适用的后续继承记录。EXP124 的 52/53/54 与 EXP130 的 58/59/60 分组描述。"
        " 同骨干 Context/FreDF 的曝光序列逐种子一致。", "",
        f"历史神经训练为 {total['historical_neural_trajectories']} 条轨迹、{total['historical_neural_updates']:,} 次更新，"
        f"Ridge 系数为 {total['historical_ridge_fits']} 套。本轮新增训练为 0。"
        " 现有 13 种方法无需重训，TiDE 是后续独立编号需新增的协变量基线。", "",
        "审计阶段只加载 fit 和 monitor 缓存。两组特征和历史尺度切点已核对。开发目标及预测留到本轮选择锁提交后。",
        "", "[哈希与来源全文](comparability.json) · [逐实例准入表](comparability.csv)",
    ])
    (out / "AUDIT.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    LOG.info("Audit passed in %.2f s; fit-only thresholds %s kWh", audit["duration_seconds"], cutoffs)


def output_hashes(directory):
    return {p.relative_to(directory).as_posix(): digest(p)
            for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "output_manifest.json"}


def load_audit(config, path):
    require(read(path / "status.json")["state"] == "completed", "Audit run has not completed")
    manifest = read(path / "output_manifest.json")["files"]
    for name, expected in manifest.items():
        check_hash(inside(path, name), expected)
    audit = read(path / "comparability.json")
    require(audit["passed"] and audit["source_manifest_sha256"] == digest(HERE / "source_manifest.json"),
            "Audit is for another source revision")
    runs, _ = history(config)
    for case in audit["cases"]:
        for field in ("weight", "trace", "monitor"):
            if case[field]:
                check_hash(*case[field])
    return audit, runs


def archived_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {(row["case_id"], int(row["horizon"])): row for row in csv.DictReader(stream)}


def verify_analysis(config, analysis, audit_path, out):
    began = perf_counter()
    require(read(analysis / "status.json")["state"] == "completed", "Analysis run has not completed")
    manifest = read(analysis / "output_manifest.json")["files"]
    require(manifest == output_hashes(analysis), "Analysis output files differ from their manifest")
    lock = read(analysis / "selection_lock.json")
    lock_sha = digest(analysis / "selection_lock.json")
    access = read(analysis / f"access_{DEV}.json")
    require(access["selection_lock_sha256"] == lock_sha, "Access receipt does not bind to the frozen selection")
    require(datetime.fromisoformat(lock["locked_at"]) < datetime.fromisoformat(access["loaded_at"]),
            "Development receipt is earlier than the selection lock")
    require(lock["source_manifest_sha256"] == digest(HERE / "source_manifest.json")
            and lock["audit_sha256"] == digest(audit_path / "comparability.json"), "Verify input lock mismatch")
    audit, runs = load_audit(config, audit_path)
    official = verify_official(config)
    counts = {"horizon_case_role_groups": 0, "max_absolute_difference": 0.0}
    for role in ("monitor", DEV):
        part, _, _ = load_role(config, role, (analysis, lock_sha))
        prepared = group_for_verification(part)
        anchor = independent(part, anchor_forecast(part["baseline"]), prepared)
        archive = archived_rows(analysis / f"{role}_per_case.csv")
        historical_dev = development_index(runs, analysis, lock_sha) if role == DEV else None
        full = []
        for case in audit["cases"]:
            spec = case["monitor"] if role == "monitor" else development_prediction(runs, historical_dev, case)[0]
            forecast = np.load(spec[0], mmap_mode="r", allow_pickle=False)
            for h in config["horizons"]:
                truncated = {**part, "y": part["y"][:, :h]}
                actual = independent(truncated, forecast[:, :h], prepared)
                row = archive[case["case_id"], h]
                delta = compare(actual, {key: float(row[key]) for key in METRICS}, config)
                counts["horizon_case_role_groups"] += 1
                counts["max_absolute_difference"] = max(delta, counts["max_absolute_difference"])
                if h == 24:
                    full.append({"method": case["method"], **actual, "dual_score": dual(actual, anchor)})
        if role == "monitor":
            ranking = ordered_scores(full)
            for rule, values in ranking.items():
                require([r["method"] for r in values] == [r["method"] for r in lock["scores"][rule]],
                        f"Recomputed ranking differs for {rule}")
                require(all(np.isclose(a["score"], b["score"], rtol=1e-12, atol=1e-9)
                            for a, b in zip(values, lock["scores"][rule], strict=True)), "Monitor scores differ")
                require(values[0]["method"] == lock["choices"][rule], "Recomputed global choice differs")
        LOG.info("Independent building-sliced recomputation passed for %s", role)
        del part, prepared
    result = {
        "passed": True, "checked_at": now(), "analysis": str(analysis), "audit": str(audit_path),
        "output_files_rehashed": len(manifest), "independent_numeric_checks": counts,
        "selection_lock_sha256": lock_sha, "selection_recomputed": lock["choices"],
        "official_source_hashes": official, "final_test_loaded": False, "duration_seconds": perf_counter() - began,
    }
    write(out / "verification.json", result)
    LOG.info("Verify passed for %s output files and %s numeric groups", len(manifest), counts["horizon_case_role_groups"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group()
    for name in ("preflight", "audit", "analyze", "verify"):
        phase.add_argument(f"--{name}", dest="phase", action="store_const", const=name)
    parser.set_defaults(phase="audit")
    parser.add_argument("--audit-dir", help="Audit folder name under this experiment's results")
    parser.add_argument("--run-dir", help="Analysis folder name under this experiment's results")
    args = parser.parse_args()
    config = source_check()
    prefix = "analysis" if args.phase == "analyze" else args.phase
    out = RESULTS / f"{prefix}_{timestamp()}"
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "console.log", encoding="utf-8")])
    base = {"phase": args.phase, "path": str(out), "started_at": now(), "pid": os.getpid(),
            "pycharm_hosted": os.environ.get("PYCHARM_HOSTED") == "1", "python": sys.executable}
    shutil.copyfile(HERE / "source_manifest.json", out / "source_manifest.json")
    write(out / "execution.json", base)
    LOG.info("EXP134 %s PID=%s OUTPUT=%s", args.phase, base["pid"], out)
    write(out / "status.json", {**base, "state": "running"})
    try:
        if args.phase == "preflight":
            checkpoint(config, out)
        elif args.phase == "audit":
            run_audit(config, out)
        elif args.phase == "analyze":
            from analysis import run_analysis

            audit_path = selected_path(args.audit_dir, "audit")
            audit, runs = load_audit(config, audit_path)
            write(out / "audit_reference.json", {"name": audit_path.name, "sha256": digest(audit_path / "comparability.json")})
            summary = run_analysis(config, audit, runs, out, digest(audit_path / "comparability.json"),
                                   digest(HERE / "source_manifest.json"))
            LOG.info("Analysis completed in %.2f s; %s figures", summary["timing_seconds"]["total"], summary["figure_count"])
        else:
            run_path = selected_path(args.run_dir, "analysis")
            reference = read(run_path / "audit_reference.json")
            audit_path = selected_path(args.audit_dir or reference["name"], "audit")
            check_hash(audit_path / "comparability.json", reference["sha256"])
            verify_analysis(config, run_path, audit_path, out)
    except BaseException:
        LOG.exception("EXP134 %s failed", args.phase)
        write(out / "status.json", {**base, "state": "failed", "ended_at": now()})
        raise
    else:
        write(out / "status.json", {**base, "state": "completed", "ended_at": now()})
        LOG.info("EXP134 %s completed", args.phase)
        logging.shutdown()
        write(out / "output_manifest.json", {"files": output_hashes(out)})


if __name__ == "__main__":
    main()
