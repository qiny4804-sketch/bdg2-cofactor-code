"""Reload original checkpoints and time fixed batches from CPU input to CPU output."""

import os
from statistics import median
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

import legacy_models
from artifact_audit import require
from legacy_ablation_model import FixedRead
from role_data import anchor_forecast

VARIANTS = {
    "lstm_huber": "lstm", "tcn_huber": "tcn", "operator_huber": "operator",
    "affine_huber": "affine_huber", "context_huber": "context_patch", "fredf_context": "context_patch",
}


def environment():
    require(os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8", "Unexpected CUDA determinism configuration")
    require(torch.cuda.is_available(), "Archived comparisons require CUDA")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
            "cpu_threads": torch.get_num_threads(), "deterministic": True, "tf32": False}


def restore(case, context_features):
    if case["kind"] == "fixed":
        return None
    path = case["weight"][0]
    if case["kind"] == "ridge":
        coefficient = np.load(path, allow_pickle=False)
        require(coefficient.size == case["parameters"], "Ridge parameter count differs")
        return coefficient
    legacy_models.configure(context_features)
    method = case["method"]
    model = FixedRead() if method == "fixed_clean" else legacy_models.Forecast(VARIANTS[method])
    model = model.to("cuda")
    # This legacy format is loaded only after checking the pinned artifact hash.
    saved = torch.load(path, map_location="cuda", weights_only=False)
    model.load_state_dict(saved["model_state"])
    require(sum(p.numel() for p in model.parameters() if p.requires_grad) == case["parameters"],
            "Checkpoint parameter count differs")
    return model.eval()


def predict(case, model, part, size):
    history = part["X"][:size]
    baseline = part["baseline"][:size]
    method = case["method"]
    if method == "persistence":
        return np.repeat(history[:, -1:], 24, axis=1)
    if method == "daily_seasonal":
        return history[:, -24:].copy()
    if method == "weekly_seasonal":
        return history[:, :24].copy()
    if method == "seven_day_mean":
        return anchor_forecast(baseline).copy()
    if case["kind"] == "ridge":
        scale = part["scale"][:size].astype(np.float64)
        clock = part["calendar"][:size].astype(np.float64)
        columns = np.column_stack((history.astype(np.float64) / scale[:, None], clock[:, :, :7].reshape(size, -1),
                                   clock[:, 0, 7:], np.ones(size)))
        return (baseline.astype(np.float64) + scale[:, None] * (columns @ model)).astype(np.float32)
    scale = part["scale"][:size].astype(np.float32, copy=False)
    clock = part["calendar"][:size].astype(np.float32, copy=False)
    with torch.inference_mode():
        history_tensor = torch.from_numpy(history.astype(np.float32, copy=False) / scale[:, None]).to("cuda")
        clock_tensor = torch.from_numpy(clock).to("cuda")
        residual = model(history_tensor, clock_tensor).cpu().numpy()
    return baseline.astype(np.float32, copy=False) + scale[:, None] * residual


def reload_check(case, model, part, forecast, config):
    size = config["inference"]["reload_size"]
    regenerated = predict(case, model, part, size)
    expected = forecast[:size]
    exact = np.array_equal(regenerated, expected)
    tolerance = config["tolerances"]
    require(exact or (case["kind"] == "ridge" and np.allclose(
        regenerated, expected, atol=tolerance["ridge_reload_atol"], rtol=tolerance["ridge_reload_rtol"],
    )), f"Reloaded predictions differ: {case['case_id']} (max {np.max(np.abs(regenerated - expected))})")
    return {"reload_origins": size, "exact": bool(exact), "max_abs_kwh": float(np.max(np.abs(regenerated - expected)))}


def time_inference(case, model, part, config):
    spec = config["inference"]
    size = spec["batch_size"]
    for _ in range(spec["warmups"]):
        predict(case, model, part, size)
    elapsed = []
    gpu = case["kind"] == "neural"
    for _ in range(spec["repeats"]):
        if gpu:
            torch.cuda.synchronize()
        start = perf_counter()
        output = predict(case, model, part, size)
        if gpu:
            torch.cuda.synchronize()
        elapsed.append((perf_counter() - start) * 1000)
        require(output.shape == (size, 24), "Invalid timed output")
    q25, q75 = np.quantile(elapsed, [.25, .75])
    return {"batch_origins": size, "warmups": spec["warmups"], "repeats": spec["repeats"],
            "backend": "CUDA" if gpu else "CPU", "median_batch_ms": median(elapsed),
            "q25_batch_ms": float(q25), "q75_batch_ms": float(q75), "all_batch_ms": elapsed}
