"""Frozen case admission and batch inference extracted from EXP142."""

import numpy as np

from artifact_audit import HERE, ROOT, check_hash, inside, read, require
from inference import predict

COMPARE = ("context_huber", "fredf_context")
METHOD_SEEDS = (None,), (52, 53, 54), (58, 59, 60)
INPUTS = ("X", "scale", "baseline", "calendar")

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

