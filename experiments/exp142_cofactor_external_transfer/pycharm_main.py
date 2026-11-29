"""Run and independently verify the protocol frozen before target access."""

import argparse
import logging
import os
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from artifact_audit import HERE, ROOT, check_hash, digest, inside, now, read, require, table, write
from data_and_metrics import FIELDS, encode, materialize, metrics
from inference import environment, predict, restore
from reporting import COMPARE, describe, figures, report
from role_data import array_digest, log_area, metadata_for, usage

LOG = logging.getLogger("exp142")
RESULTS = HERE / "results"
METHOD_SEEDS = (None,), (52, 53, 54), (58, 59, 60)
INPUTS = ("X", "scale", "baseline", "calendar")
TABLES = ("case_metrics.csv", "asset_metrics.csv", "negative_outputs.csv")


def load_plan():
    manifest_path = HERE / "source_manifest.json"
    manifest = read(manifest_path)
    for name, expected in manifest["files"].items():
        check_hash(inside(HERE, name), expected)
    for name, expected in manifest["pycharm_configurations"].items():
        check_hash(inside(ROOT, name), expected)
    plan = read(HERE / "config.json")
    for name, info in plan["source_files"].items():
        require(manifest["files"][name] == info["sha256"], f"Changed frozen snapshot: {name}")
        check_hash(inside(ROOT, info["source"]), info["sha256"])
    return plan, digest(manifest_path)


def archive(plan):
    root = inside(ROOT, plan["source_run"])
    check_hash(root / "output_manifest.json", plan["source_output_sha256"])
    manifests = read(root / "output_manifest.json")["files"]
    require(manifests["selection_lock.json"] == plan["source_lock_sha256"], "Source lock digest differs")

    def member(name):
        path = inside(root, name)
        check_hash(path, manifests[name])
        return path

    lock = read(member("selection_lock.json"))
    require(lock["experiment"] == "EXP139" and lock["role"] == "monitor"
            and lock["authorized_for"] == "locked_test", "Unrecognized archived selection role")
    expected = {}
    for method in plan["methods"]:
        group = 0 if method in plan["methods"][:4] else 2 if method in COMPARE else 1
        expected[method] = set(METHOD_SEEDS[group])
    cases = [c for c in lock["cases"] if c["method"] in expected]
    require(len(cases) == sum(map(len, expected.values())) == 19, "Case count differs")
    for method, seeds in expected.items():
        require({c["seed"] for c in cases if c["method"] == method} == seeds, f"Seed matrix differs: {method}")
    forecasts = {c["case_id"]: c for c in read(member("forecast_manifest.json"))}
    kinds = {"ridge_balanced": "ridge", **dict.fromkeys(plan["methods"][:4], "fixed")}
    for case in cases:
        key = case["case_id"]
        method = case["method"]
        require(case["kind"] == kinds.get(method, "neural"), f"Unexpected model kind: {key}")
        if case["weight"]:
            path, checksum = case["weight"]
            check_hash(inside(ROOT, path), checksum)
        require(case["weight"] == forecasts[key]["weight"], f"Weight differs from archived forecast: {key}")
    source_plan = HERE.parent / "exp139_bdg2_sealed_final/config.json"
    check_hash(source_plan, read(member("source_manifest.json"))["files"]["config.json"])
    source = read(source_plan)
    fit = inside(ROOT, plan["fit_audit"])
    check_hash(fit, plan["fit_audit_sha256"])
    return cases, forecasts, read(fit)["fit_features"], source, member


def replay_input(source, spec, cache):
    n = max(source["prediction_batch_size"], source["ridge_batch_size"])
    with np.load(cache, allow_pickle=False) as data:
        part = {key: data[key][:n].copy() for key in ("X", "scale", "baseline")}
        origin, ids, saved_clock = (data[key][:n] for key in ("origin_s", "building_id", "calendar"))
    buildings, inverse = np.unique(ids, return_inverse=True)
    metadata = metadata_for(source, buildings)
    category = {label: i for i, label in enumerate(spec["categories"], start=2)}
    static = np.zeros((len(buildings), 2 + len(category)), dtype=np.float32)
    for i, building in enumerate(buildings):
        row = metadata[building]
        area = log_area(row)
        if area is None:
            static[i, 1] = 1
        else:
            static[i, 0] = (area - spec["area_center"]) / spec["area_span"]
        label = usage(row)
        if label in category:
            static[i, category[label]] = 1
    part["calendar"] = encode(origin, static[inverse], part["scale"], spec)
    require(np.array_equal(part["calendar"][:, :, :5], saved_clock), "Source clock encoding differs")
    return part


def batch_size(case, source):
    return source["ridge_batch_size" if case["kind"] == "ridge" else "prediction_batch_size"]


def sliced(part, start, stop):
    return {key: part[key][start:stop] for key in INPUTS}


def batch(case, model, part, start, stop):
    return predict(case, model, sliced(part, start, stop), stop - start)


def difference(actual, expected, case, source):
    require(actual.shape == expected.shape and actual.dtype == expected.dtype and np.isfinite(actual).all(),
            f"Unexpected prediction shape, dtype or value: {case['case_id']}")
    limit = source["tolerances"]
    exact = np.array_equal(actual, expected)
    error = float(np.max(np.abs(actual.astype(np.float64) - expected)))
    require(exact or (case["kind"] == "ridge" and np.allclose(
        actual, expected, rtol=limit["ridge_reload_rtol"], atol=limit["ridge_reload_atol"])),
        f"Checkpoint replay differs by {error:g} kWh: {case['case_id']}")
    return {"bit_exact": exact, "max_abs_difference_kwh": error}


def prediction(case, model, part, step):
    n = len(part["X"])
    if case["kind"] == "fixed":
        return batch(case, model, part, 0, n)
    result = np.empty((n, 24), dtype=np.float32)
    for start in range(0, n, step):
        stop = min(start + step, n)
        result[start:stop] = batch(case, model, part, start, stop)
    return result


def seal(out, source_sha):
    files = {path.relative_to(out).as_posix(): digest(path) for path in sorted(out.rglob("*"))
             if path.is_file() and path.name not in ("console.log", "execution.json", "output_manifest.json")}
    write(out / "output_manifest.json", {"source_manifest_sha256": source_sha, "files": files})


def run(plan, source_sha, out):
    tick = perf_counter()
    runtime = environment()
    cases, archived, spec, source, member = archive(plan)
    prior_part = replay_input(source, spec, member("admitted_final_windows.npz"))
    replay = []
    for case in cases:
        key = case["case_id"]
        item = archived[key]
        reference = np.load(member(item["file"]), allow_pickle=False, mmap_mode="r")
        require(array_digest(reference) == item["array_sha256"], f"Archived array checksum differs: {key}")
        model = restore(case, prior_part["calendar"].shape[-1] - 7)
        count = batch_size(case, source)
        regenerated = batch(case, model, prior_part, 0, count)
        replay.append({"case_id": key, "origins": count, **difference(regenerated, reference[:count], case, source)})
        del model
    write(out / "source_replay.json", replay)
    LOG.info("Source replay passed for %s frozen cases", len(replay))
    LOG.info("Opening the frozen Drammen 2021 archive after source replay")
    write(out / "target_access.json", {
        "target_numeric_access_started_at": now(), "source_sha256": source_sha,
        "protocol_sha256": digest(HERE / "PROTOCOL.md"), "new_optimizer_updates": 0,
    })
    part, quality = materialize(plan, spec)
    write(out / "quality.json", quality)
    table(out / "asset_admission.csv", quality)
    write(out / "input_fingerprints.json", {key: array_digest(part[key]) for key in FIELDS})
    LOG.info("Admitted %s of %s assets, %s windows", len(np.unique(part["building"])), len(quality), len(part["X"]))
    predictions = out / "predictions"
    predictions.mkdir()
    results = ([], [], [])
    forecasts = []
    assets = np.unique(part["building"])
    eligible = np.flatnonzero((part["building"] == assets[len(assets) // 2]) & (part["issue"] == plan["primary_issue"]))
    example_index = int(eligible[len(eligible) // 2])
    example = {"asset": str(part["building"][example_index]),
               "issue_local_std": str(np.datetime64(int(part["origin"][example_index]), "s")),
               "observed": part["y"][example_index].tolist(), "predictions": {}}
    for pos, case in enumerate(cases, start=1):
        key = case["case_id"]
        method = case["method"]
        model = restore(case, part["calendar"].shape[-1] - 7)
        step = batch_size(case, source)
        start = perf_counter()
        values = prediction(case, model, part, step)
        elapsed = perf_counter() - start
        del model
        identity = {field: case[field] for field in ("case_id", "method", "seed")}
        for rows, measured in zip(results, metrics(part, values, identity), strict=True):
            rows.extend(measured)
        path = predictions / f"{key}.npy"
        np.save(path, values, allow_pickle=False)
        forecasts.append({**identity, "file": path.relative_to(out).as_posix(), "sha256": digest(path),
                          "array_sha256": array_digest(values), "inference_seconds": elapsed,
                          "weight": case["weight"], "batch_size": step})
        example["predictions"].setdefault(method, []).append(values[example_index].tolist())
        LOG.info("Scored and saved %s/%s %s (%.2fs inference)", pos, len(cases), key, elapsed)
    for name, rows in zip(TABLES, results, strict=True):
        table(out / name, rows)
    write(out / "example.json", example)
    write(out / "forecast_manifest.json", forecasts)
    result = describe(results[0], results[1], results[2])
    write(out / "summary.json", result)
    figures(out, result, example)
    report(out, result, example, quality)
    write(out / "runtime.json", {**runtime, "run_seconds": perf_counter() - tick, "new_optimizer_updates": 0})
    seal(out, source_sha)
    LOG.info("Primary Context to FreDF: %.6f to %.6f kWh, %+.4f%% improvement", result["primary"]["context"],
             result["primary"]["fredf"], result["primary"]["improvement_percent"])


def verify(plan, source_sha, out, requested):
    import csv

    previous = inside(RESULTS, requested)
    status = read(previous / "execution.json")
    require(status["state"] == "completed" and status["mode"] == "run" and status["pycharm_hosted"],
            "Verify requires a completed PyCharm Run")
    manifest = read(previous / "output_manifest.json")
    require(source_sha == manifest["source_manifest_sha256"], "Frozen source differs from Run")
    for name, sha in manifest["files"].items():
        check_hash(inside(previous, name), sha)
    runtime = environment()
    cases, _, spec, source, _ = archive(plan)
    part, quality = materialize(plan, spec)
    require(quality == read(previous / "quality.json"), "Asset admission differs")
    require({key: array_digest(part[key]) for key in FIELDS} == read(previous / "input_fingerprints.json"),
            "Reconstructed target windows or features differ")
    forecasts = read(previous / "forecast_manifest.json")
    all_rows = ([], [], [])
    checks = []
    for case, row in zip(cases, forecasts, strict=True):
        identity = {field: case[field] for field in ("case_id", "method", "seed")}
        require(all(row[key] == value for key, value in identity.items()) and row["weight"] == case["weight"],
                "Forecast case identity differs")
        step = batch_size(case, source)
        require(row["batch_size"] == step, "Source batch size differs")
        path = inside(previous, row["file"])
        check_hash(path, row["sha256"])
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        require(array_digest(values) == row["array_sha256"], "Prediction array digest differs")
        n = len(values)
        begins = sorted({0, (n // (2 * step)) * step, ((n - 1) // step) * step})
        model = restore(case, part["calendar"].shape[-1] - 7)
        for begin in begins:
            end = min(begin + step, n)
            actual = batch(case, model, part, begin, end)
            checks.append({**identity, "start": begin, "stop": end,
                           **difference(actual, values[begin:end], case, source)})
        del model
        for rows, fresh in zip(all_rows, metrics(part, values, identity, independent=True), strict=True):
            rows.extend(fresh)
        LOG.info("Independently scored and replayed %s", case["case_id"])
    score_fields = {"rmse_kwh", "normalized_rmse", "mae_kwh"}
    maximum = 0.0
    for filename, fresh in zip(TABLES, all_rows, strict=True):
        with (previous / filename).open(encoding="utf-8", newline="") as stream:
            for i, (original, replayed) in enumerate(zip(csv.DictReader(stream), fresh, strict=True)):
                for key, value in replayed.items():
                    if key in score_fields:
                        old = float(original[key])
                        maximum = max(maximum, abs(old - value))
                        require(np.isclose(old, value, atol=1e-9, rtol=1e-12), f"{filename}:{i + 2} {key} differs")
                    else:
                        require(original[key] == ("" if value is None else str(value)), f"{filename}:{i + 2} {key} differs")
    result = describe(*all_rows)
    primary = read(previous / "summary.json")["primary"]
    expect = result["primary"]
    require(all(np.isclose(primary[k], expect[k], atol=1e-9, rtol=1e-12) for k in
                ("context", "fredf", "improvement_percent", "positive_seeds", "improved_assets", "assets", "direction_supported")),
            "Independent primary decision differs")
    write(out / "verification.json", {
        "passed": True, "source_run": previous.name,
        "run_manifest_sha256": digest(previous / "output_manifest.json"),
        "run_execution_sha256": digest(previous / "execution.json"),
        "verified_files": len(manifest["files"]), "case_count": len(cases),
        "independent_rows": dict(zip(TABLES, map(len, all_rows), strict=True)),
        "max_metric_difference": maximum, "replayed_blocks": len(checks),
        "primary": expect, "runtime": runtime,
    })
    write(out / "prediction_replay.json", checks)
    seal(out, source_sha)
    LOG.info("VERIFY PASS | %s files | %s replayed blocks | max metric difference %.3g",
             len(manifest["files"]), len(checks), maximum)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--run-id")
    args = parser.parse_args()
    hosted = os.environ.get("PYCHARM_HOSTED") == "1"
    require(hosted, "Use the project PyCharm Run configuration")
    out = RESULTS / f"{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(sys.stdout), logging.FileHandler(out / "console.log", encoding="utf-8"),
    ])
    receipt = {"mode": args.mode, "started_at": now(), "state": "running", "pycharm_hosted": hosted,
               "python": sys.executable, "pid": os.getpid(), "parent_pid": os.getppid()}
    write(out / "execution.json", receipt)
    LOG.info("PyCharm %s | output %s", args.mode, out)
    try:
        plan, source_sha = load_plan()
        if args.mode == "run":
            require(not any((p / "output_manifest.json").is_file() for p in RESULTS.glob("run_*") if p != out),
                    "One completed external Run is already archived")
            run(plan, source_sha, out)
        else:
            admitted = [p for p in RESULTS.glob("run_*") if (p / "execution.json").is_file()
                        and read(p / "execution.json")["state"] == "completed"]
            selected = args.run_id
            if not selected:
                require(len(admitted) == 1, "Expected exactly one completed run")
                selected = admitted[0].name
            verify(plan, source_sha, out, selected)
    except Exception:
        LOG.exception("%s failed", args.mode)
        write(out / "execution.json", {**receipt, "finished_at": now(), "state": "failed", "exit_code": 1})
        return 1
    LOG.info("EXP142 %s completed", args.mode)
    write(out / "execution.json", {**receipt, "finished_at": now(), "state": "completed", "exit_code": 0})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
