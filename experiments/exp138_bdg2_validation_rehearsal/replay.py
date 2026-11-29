"""Read locked forecast identities and replay the complete development partition."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import models as tide
from artifact_audit import DEV, HERE, ROOT, check_hash, digest, inside, now, read, require, write
from inference import predict, restore
from inputs import Archives, validate_case_matrix
from role_data import array_digest


def member(archive, owner, name):
    directory, manifest = archive.runs[owner, "run"]
    path = inside(directory, name)
    check_hash(path, manifest[name])
    return path


def prepare(config):
    archive = Archives(config)
    proof = config["prior_sensitivity"]
    check_hash(inside(ROOT, proof["path"]), proof["sha256"])
    inherited_path = archive.file("baseline", "selection_lock.json")
    inherited = read(inherited_path)
    require(inherited["role"] == "monitor" and not inherited["development_accessed"], "Invalid historical selection")
    cases = validate_case_matrix(inherited, config)
    source = {c["case_id"]: c for c in archive.audit["cases"]}
    for c in read(member(archive, "baseline", "cases.json")):
        source[c["case_id"]] = {**c, "parameters": c["fit"]["parameter_count"], "kind": "neural"}
    require(set(source) == {case["case_id"] for case in cases}, "Historical case matrix differs")
    checked = []
    for case in cases:
        reference = source[case["case_id"]]
        for field in ("method", "seed", "selected_step", "weight"):
            require(case[field] == reference[field], f"Checkpoint identity mismatch: {case['case_id']}")
        details = {**case, "kind": reference["kind"], "parameters": reference["parameters"]}
        if case["weight"]:
            p, checksum = case["weight"]
            weight = Path(p)
            if not weight.is_absolute():
                weight = member(archive, "baseline", p)
            require(weight.resolve().is_relative_to(ROOT), "Checkpoint escaped admitted project root")
            check_hash(weight, checksum)
            details["weight"] = [str(weight.resolve()), checksum]
        checked.append(details)
    return archive, checked, inherited["choices"], digest(inherited_path)


def write_precommit(out, config, cases, choices, previous_sha):
    rule = config["primary_evaluation"]
    require(set(choices.values()) == {rule["focus"]}, "Complete-monitor choice differs from proposal")
    lock = {
        "experiment": config["experiment"], "role": "monitor", "locked_at": now(), "development_accessed": False,
        "rehearsal_role_only": DEV, "final_execution_authorized": False, "choices": choices,
        "cases": cases, "primary_evaluation": rule, "source_manifest_sha256": digest(HERE / "source_manifest.json"),
        "plan_sha256": digest(HERE / "FINAL_VALIDATION_PLAN.md"), "prior_selection_sha256": previous_sha,
    }
    path = out / "selection_lock.json"
    write(path, lock)
    return lock, digest(path)


def open_development(archive, directory, lock_sha):
    path = directory / "selection_lock.json"
    check_hash(path, lock_sha)
    lock = read(path)
    require(lock["role"] == "monitor" and lock["rehearsal_role_only"] == DEV and not lock["final_execution_authorized"],
            "Different rehearsal role authorization")
    archive.passed_monitor_lock = True


def expected_forecasts(archive, cases):
    require(archive.passed_monitor_lock, "Development references require a rehearsal precommit")
    history = read(archive.file("assignments", "analysis_checks.json"))["consistency"]
    fresh = read(member(archive, "baseline", "prediction_checks.json"))
    records = {}
    for row in history + fresh:
        if row["role"] != DEV:
            continue
        path = Path(row["path"])
        if not path.is_absolute():
            path = member(archive, "baseline", row["path"])
        require(path.resolve().is_relative_to(ROOT), "Prediction escaped admitted project root")
        records[row["case_id"]] = (path, row["sha256"])
    require({c["case_id"] for c in cases} == records.keys(), "Development forecast matrix incomplete")
    return records


def restore_for_rehearsal(case, width, config):
    if case["method"] != "tide":
        return restore(case, width)
    tide.configure(width, config["tide"])
    model = tide.Forecast("tide").cuda()
    model.load_state_dict(torch.load(case["weight"][0], map_location="cuda", weights_only=False)["model_state"])
    require(sum(p.numel() for p in model.parameters() if p.requires_grad) == case["parameters"], "TiDE parameter count differs")
    return model.eval()


def forecast(case, model, part, config):
    n = len(part["X"])
    if case["kind"] == "fixed":
        return predict(case, model, part, n)
    batch = config["ridge_batch_size"] if case["kind"] == "ridge" else config["prediction_batch_size"]
    prediction = np.empty((n, 24), dtype=np.float32)
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        view = {k: part[k][start:stop] for k in ("X", "scale", "calendar", "baseline")}
        prediction[start:stop] = predict(case, model, view, stop - start)
    return prediction


def compare_forecast(case, model, part, path, checksum, config):
    check_hash(path, checksum)
    expected = np.load(path, allow_pickle=False, mmap_mode="r")
    start = perf_counter()
    prediction = forecast(case, model, part, config)
    seconds = perf_counter() - start
    require(prediction.shape == expected.shape and prediction.dtype == expected.dtype and np.isfinite(prediction).all(),
            "Different archived prediction geometry or nonfinite values")
    before, after = array_digest(expected), array_digest(prediction)
    exact = before == after
    delta = float(np.max(np.abs(prediction.astype(np.float64) - expected)))
    rule = config["tolerances"]
    accepted = exact or (case["kind"] == "ridge" and np.allclose(
        prediction, expected, rtol=rule["ridge_reload_rtol"], atol=rule["ridge_reload_atol"],
    ))
    require(accepted, f"{case['case_id']} full development replay differs by {delta} kWh")
    receipt = {"case_id": case["case_id"], "kind": case["kind"], "method": case["method"], "seed": case["seed"],
               "original_array_sha256": before, "replayed_array_sha256": after, "bit_exact": exact,
               "max_difference_kwh": delta, "n_origins": len(prediction), "n_hourly_predictions": int(prediction.size),
               "prediction_archive_sha256": checksum, "inference_seconds": seconds}
    return prediction, receipt
