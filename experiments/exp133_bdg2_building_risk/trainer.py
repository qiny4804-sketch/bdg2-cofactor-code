"""EXP123 fitting restricted to the training and checkpoint-monitor partitions.

Site/building identifiers are used only for sampling and scoring. They never
enter a forecasting model. Every trainable method receives exactly the same
site -> building -> origin exposure sequence for a given seed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Iterator, Mapping

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from objectives import balanced_huber,cosine_lr,components,training_loss
from models import forward_model

if __package__:
    from .models import Forecast
else:
    from models import Forecast


Part = Mapping[str, np.ndarray]
DEFAULT_TRAINING = {
    "max_updates": 24000,
    "batch_size": 128,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "gradient_clip": 1.0,
    "validation_every": 2400,
    "monitor_per_building": 24,
}
FIXED_BASELINES = (
    "persistence", "daily_seasonal", "weekly_seasonal", "seven_day_mean"
)


def huber_objective(prediction, target, delta=1.0):
    """Fixed Huber loss in history-normalized residual units; no label clipping."""
    if delta != 1.0:
        raise ValueError("The inherited Huber reference freezes delta at 1.0")
    return torch.nn.functional.huber_loss(prediction, target, reduction="mean", delta=delta)


def _training(protocol: dict) -> dict:
    return {**DEFAULT_TRAINING, **protocol.get("training", {})}


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _save_torch(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _load_torch(path: Path, device: torch.device) -> dict:
    # Checkpoints are generated inside this isolated experiment, never external.
    return torch.load(path, map_location=device, weights_only=False)


def _groups(part: Part) -> tuple[list[tuple[str, str]], list[np.ndarray]]:
    sites = np.asarray(part["site_id"]).astype(str)
    buildings = np.asarray(part["building_id"]).astype(str)
    origins = np.asarray(part["origin_index"])
    if not (len(sites) == len(buildings) == len(origins) == len(part["X"])):
        raise ValueError("Partition metadata length mismatch")
    lookup: dict[tuple[str, str], list[int]] = {}
    for index, pair in enumerate(zip(sites, buildings)):
        lookup.setdefault(pair, []).append(index)
    keys = sorted(lookup)
    groups = []
    for pair in keys:
        indices = np.asarray(lookup[pair], dtype=np.int64)
        groups.append(indices[np.argsort(origins[indices], kind="stable")])
    if not groups:
        raise ValueError("Cannot fit or score an empty partition")
    return keys, groups


class HierarchicalStream:
    """Uniform sites, uniform buildings within sites, uniform valid origins.

    The three RNG operations per batch are frozen. No model RNG or data-loader
    worker can change the resulting index sequence.
    """

    def __init__(self, part: Part, seed: int):
        keys, groups = _groups(part)
        self.rng = np.random.default_rng(int(seed))
        sites = sorted({site for site, _ in keys})
        counts = np.asarray([sum(key[0] == site for key in keys)
                             for site in sites], dtype=np.int64)
        self.site_offsets = np.r_[0, np.cumsum(counts)[:-1]]
        self.site_counts = counts
        self.origin_counts = np.asarray([len(group) for group in groups],
                                        dtype=np.int64)
        self.origin_offsets = np.r_[0, np.cumsum(self.origin_counts)[:-1]]
        self.origin_indices = np.concatenate(groups)

    def sample(self, batch_size: int) -> np.ndarray:
        sites = self.rng.integers(len(self.site_counts), size=int(batch_size))
        buildings = self.site_offsets[sites] + np.floor(
            self.rng.random(batch_size) * self.site_counts[sites]
        ).astype(np.int64)
        origins = self.origin_offsets[buildings] + np.floor(
            self.rng.random(batch_size) * self.origin_counts[buildings]
        ).astype(np.int64)
        return self.origin_indices[origins]


def training_stream(train: Part, seed: int, protocol: dict) -> Iterator[np.ndarray]:
    """Yield the complete, fixed training exposure for a method/seed."""
    config = _training(protocol)
    stream = HierarchicalStream(train, seed)
    for _ in range(int(config["max_updates"])):
        yield stream.sample(int(config["batch_size"]))


def monitor_indices(part: Part, per_building: int = 8) -> np.ndarray:
    """Choose origins by position, independently of labels or prediction error."""
    _, groups = _groups(part)
    return np.concatenate([
        group[np.unique(np.linspace(0, len(group) - 1,
                                    min(int(per_building), len(group)),
                                    dtype=np.int64))]
        for group in groups
    ])


def _select(part: Part, indices: np.ndarray) -> dict[str, np.ndarray]:
    return {key: np.asarray(value)[indices] for key, value in part.items()}


def _scale(part: Part, dtype=np.float32) -> np.ndarray:
    scale = np.asarray(part["scale"], dtype=dtype)
    if scale.shape != (len(part["X"]),) or not np.all(np.isfinite(scale)):
        raise ValueError("History-only scale must be a finite vector")
    if np.any(scale < 1):
        raise ValueError("History-only scale must be max(mean(X), 1)")
    return scale


def _baseline(part: Part, dtype=np.float32) -> np.ndarray:
    return np.asarray(part["baseline"], dtype=dtype)


def score(prediction: np.ndarray, part: Part) -> float:
    """Geometric mean of normalized and raw macro RMSE ratios to the anchor."""
    return components(prediction,part)['score']


def _device(protocol: dict, override: str | torch.device | None = None) -> torch.device:
    choice = override or _training(protocol).get("device", protocol.get("device", "auto"))
    if str(choice) == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(choice)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Protocol requested CUDA but CUDA is unavailable")
    return device


def _seed(seed: int, protocol: dict) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(int(_training(protocol).get("num_threads", 1)))
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def predict_model(model: Forecast, part: Part, batch_size: int = 1024) -> np.ndarray:
    """Raw 24-hour forecasts in original units, without clipping."""
    device = next(model.parameters()).device
    model.eval()
    result = np.empty((len(part["X"]), 24), dtype=np.float32)
    scale = _scale(part)
    baseline = _baseline(part)
    history = np.asarray(part["X"], dtype=np.float32)
    calendar = np.asarray(part["calendar"], dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(history), int(batch_size)):
            stop = min(start + int(batch_size), len(history))
            inputs = torch.from_numpy(history[start:stop] / scale[start:stop, None]).to(device)
            query = torch.from_numpy(calendar[start:stop]).to(device)
            residual = forward_model(model,inputs,query,torch.from_numpy(scale[start:stop]).to(device)).cpu().numpy()
            result[start:stop] = baseline[start:stop] + scale[start:stop, None] * residual
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Model produced non-finite raw predictions")
    return result


def load_model(record: dict, protocol: dict,
               device: str | torch.device | None = None) -> Forecast:
    target = _device(protocol, device)
    model = Forecast(record.get("variant", record["method"])).to(target)
    saved = _load_torch(Path(record["weights_path"]), target)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model


def predict_saved(fit_result: dict, part: Part, protocol: dict) -> np.ndarray:
    return predict_model(load_model(fit_result, protocol), part,
                         int(_training(protocol).get("prediction_batch_size", 1024)))


def _save_trace(destination: Path, trace: list[dict]) -> None:
    _write_json(destination / "trace.json", trace)
    temporary = destination / "trace.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)
    temporary.replace(destination / "trace.csv")


def fit_neural(variant: str, seed: int, train: Part, monitor: Part,
               protocol: dict, destination: Path) -> dict:
    """Exhaust fixed updates; select weights solely on the given monitor set."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    config = _training(protocol)
    if (destination / "fit_result.json").exists():
        completed = json.loads((destination / "fit_result.json").read_text(encoding="utf-8"))
        if (completed["variant"] != variant or completed["seed"] != seed
                or completed['training'] != config):
            raise ValueError("Existing fit destination belongs to another method/seed")
        return completed
    _seed(int(seed), protocol)
    device = _device(protocol)
    model = Forecast(variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]),
                                  weight_decay=float(config["weight_decay"]))
    stream = HierarchicalStream(train, int(seed))
    from building_risk import BuildingRisk, RISK_METHODS
    building_risk = None
    if variant in RISK_METHODS:
        building_risk = BuildingRisk(train, stream, config["raw_unit_scale_kwh"],
                                     protocol["building_risk"], device,
                                     adaptive=variant == "adaptive_building_risk")
    train_monitor_indices = monitor_indices(train, int(config["monitor_per_building"]))
    train_monitor = _select(train, train_monitor_indices)
    np.save(destination / "train_monitor_indices.npy", train_monitor_indices,
            allow_pickle=False)
    # Only valid training examples are resident on the accelerator. Monitoring
    # uses its own, disjoint arrays and never participates in optimizer updates.
    normalized_history = (np.asarray(train["X"], dtype=np.float32)
                          / _scale(train)[:, None])
    normalized_target = ((np.asarray(train["y"], dtype=np.float64)
                          - _baseline(train, np.float64))
                         / _scale(train, np.float64)[:, None]).astype(np.float32)
    history_tensor = torch.from_numpy(normalized_history).to(device)
    calendar_tensor = torch.from_numpy(np.asarray(train["calendar"], dtype=np.float32)).to(device)
    target_tensor = torch.from_numpy(normalized_target).to(device)
    scale_tensor = torch.from_numpy(_scale(train)).to(device)
    trace: list[dict] = []
    selected_step = 0
    best_score = float("inf")
    first_step = 0
    previous_seconds = 0.0
    exposure_hash = hashlib.sha256()
    resumed = False
    gradient_updates = gradient_clipped_updates = 0
    gradient_norm_sum = gradient_norm_max = 0.0
    checkpoint_path = destination / "checkpoint_last.pt"
    if checkpoint_path.exists():
        saved = _load_torch(checkpoint_path, device)
        old_training = saved["training"]
        compatible_budget_extension = (
            old_training.get("max_updates", 0) <= config["max_updates"]
            and {k:v for k,v in old_training.items() if k != "max_updates"}
            == {k:v for k,v in config.items() if k != "max_updates"})
        if (saved["variant"] != variant or saved["seed"] != seed
                or not compatible_budget_extension):
            raise ValueError("Resume checkpoint identity or training protocol changed")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        first_step = int(saved["step"])
        if building_risk is not None:
            building_risk.load_state_dict(saved["building_risk_state"], first_step * int(config["batch_size"]))
        selected_step = int(saved["selected_step"])
        best_score = float(saved["best_monitor_score"])
        trace = saved["trace"]
        previous_seconds = float(saved["elapsed_seconds"])
        gradient_updates = int(saved['gradient_updates'])
        gradient_clipped_updates = int(saved['gradient_clipped_updates'])
        gradient_norm_sum = float(saved['gradient_norm_sum'])
        gradient_norm_max = float(saved['gradient_norm_max'])
        # Rebuild the digest and confirm that the stored stream state agrees.
        for _ in range(first_step):
            exposure_hash.update(stream.sample(int(config["batch_size"])).astype("<i8").tobytes())
        if exposure_hash.hexdigest() != saved["exposure_sha256"]:
            raise RuntimeError("Resume training exposure failed integrity check")
        if json.dumps(stream.rng.bit_generator.state, sort_keys=True) != json.dumps(
                saved["sampling_rng_state"], sort_keys=True):
            raise RuntimeError("Resume sampler RNG state mismatch")
        random.setstate(saved["python_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"].cpu())
        if device.type == "cuda" and saved["cuda_rng_states"] is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng_states"]])
        resumed = True
    _synchronize(device)
    started = time.perf_counter()
    interval_losses: list[float] = []
    interval_normalized: list[float] = []
    interval_raw: list[float] = []
    interval_gradient_norms: list[float] = []

    def evaluate(step: int) -> None:
        nonlocal best_score, selected_step
        monitor_prediction = predict_model(model, monitor)
        monitor_values = components(monitor_prediction, monitor)
        train_values = components(predict_model(model, train_monitor), train_monitor)
        monitor_score = monitor_values['score'];train_score = train_values['score']
        _synchronize(device)
        row = {
            "step": int(step), "train_monitor_score": train_score,
            "monitor_score": monitor_score,
            "monitor_normalized_rmse": monitor_values['normalized_rmse'],
            "monitor_kwh_rmse": monitor_values['kwh_rmse'],
            "train_normalized_rmse": train_values['normalized_rmse'],
            "train_kwh_rmse": train_values['kwh_rmse'],
            "learning_rate": float(config['learning_rate']) if step==0 else cosine_lr(step,config),
            "interval_training_loss": float(np.mean(interval_losses)) if interval_losses else 0.0,
            "interval_normalized_component": float(np.mean(interval_normalized)) if interval_normalized else 0.0,
            "interval_raw_component": float(np.mean(interval_raw)) if interval_raw else 0.0,
            "interval_gradient_norm_mean": float(np.mean(interval_gradient_norms)) if interval_gradient_norms else 0.0,
            "interval_gradient_norm_max": max(interval_gradient_norms, default=0.0),
            "interval_gradient_clip_fraction": float(np.mean(np.asarray(interval_gradient_norms)>float(config['gradient_clip']))) if interval_gradient_norms else 0.0,
            "cumulative_gradient_clip_fraction": gradient_clipped_updates/max(gradient_updates,1),
            "elapsed_seconds": previous_seconds + time.perf_counter() - started,
        }
        if building_risk is not None:
            row["building_risk"] = building_risk.summary()
        trace.append(row)
        if step == 0:
            _save_torch(destination / "weights_step0.pt", {
                "variant": variant, "seed": int(seed), "step": 0,
                "monitor_score": monitor_score,
                "model_state": {key: value.detach().cpu().clone()
                                for key, value in model.state_dict().items()},
            })
        if monitor_score < best_score - 1e-8:
            best_score, selected_step = monitor_score, step
            _save_torch(destination / "weights_best.pt", {
                "variant": variant, "seed": int(seed), "step": int(step),
                "monitor_score": best_score,
                "model_state": {key: value.detach().cpu().clone()
                                for key, value in model.state_dict().items()},
            })
        archive_directory = destination / "retained_checkpoints"
        archive_directory.mkdir(exist_ok=True)
        _save_torch(archive_directory / f"weights_step{step:04d}.pt", {
            "variant": variant, "seed": int(seed), "step": int(step),
            "model_state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        })
        _save_trace(destination, trace)
        _save_torch(checkpoint_path, {
            "variant": variant, "seed": int(seed), "step": int(step),
            "training": config, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "selected_step": int(selected_step), "best_monitor_score": best_score,
            "trace": trace, "elapsed_seconds": row["elapsed_seconds"],
            "exposure_sha256": exposure_hash.hexdigest(),
            "sampling_rng_state": stream.rng.bit_generator.state,
            "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "gradient_updates": gradient_updates,
            "gradient_clipped_updates": gradient_clipped_updates,
            "gradient_norm_sum": gradient_norm_sum,
            "gradient_norm_max": gradient_norm_max,
            **({"building_risk_state": building_risk.state_dict()} if building_risk is not None else {}),
        })
        print(f"[{variant} seed={seed}] step={step}/{config['max_updates']} "
              f"train={train_score:.6f} monitor={monitor_score:.6f} "
              f"best_step={selected_step}", flush=True)
        interval_losses.clear()
        interval_normalized.clear(); interval_raw.clear(); interval_gradient_norms.clear()

    if not trace:
        evaluate(0)
    for step in range(first_step + 1, int(config["max_updates"]) + 1):
        indices = stream.sample(int(config["batch_size"]))
        exposure_hash.update(indices.astype("<i8").tobytes())
        index_tensor = torch.from_numpy(indices).to(device)
        for group in optimizer.param_groups: group['lr']=cosine_lr(step,config)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss,normalized_component,raw_component = training_loss(
            model,history_tensor[index_tensor],calendar_tensor[index_tensor],
            target_tensor[index_tensor],scale_tensor[index_tensor],
            config,variant,risk_state=building_risk,origin_indices=index_tensor)
        if not all(torch.isfinite(value) for value in (loss,normalized_component,raw_component)):
            raise FloatingPointError(f"Non-finite training objective at update {step}")
        loss.backward()
        preclip_norm = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip"]), error_if_nonfinite=True).detach().cpu())
        gradient_updates += 1
        gradient_clipped_updates += int(preclip_norm > float(config['gradient_clip']))
        gradient_norm_sum += preclip_norm
        gradient_norm_max = max(gradient_norm_max,preclip_norm)
        optimizer.step()
        interval_losses.append(float(loss.detach().cpu()))
        interval_normalized.append(float(normalized_component.detach().cpu()))
        interval_raw.append(float(raw_component.detach().cpu()))
        interval_gradient_norms.append(preclip_norm)
        if (step % int(config["validation_every"]) == 0
                or step in config.get("extra_validation_steps", [])
                or step == int(config["max_updates"])):
            evaluate(step)
    _synchronize(device)
    fit_seconds = previous_seconds + time.perf_counter() - started
    best_checkpoint = _load_torch(destination / "weights_best.pt", device)
    model.load_state_dict(best_checkpoint["model_state"])
    model.eval()
    reference = predict_model(model, monitor)
    record = {
        "method": variant, "variant": variant, "seed": int(seed),
        "directory": str(destination), "weights_path": str(destination / "weights_best.pt"),
        "step0_weights_path": str(destination / "weights_step0.pt"),
        "checkpoint_path": str(checkpoint_path),
        "trace_path": str(destination / "trace.json"),
        "trace_csv_path": str(destination / "trace.csv"), "trace": trace,
        "selected_step": int(selected_step), "best_step": int(selected_step),
        "best_monitor_score": best_score, "updates_completed": int(config["max_updates"]),
        "training_exposures": int(config["max_updates"]) * int(config["batch_size"]),
        "exposure_sha256": exposure_hash.hexdigest(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device), "fit_seconds": fit_seconds, "resumed": resumed,
        "train_monitor_examples": len(train_monitor_indices),
        "monitor_examples": len(monitor["X"]),
        "selection_metric": "sqrt(macro_nRMSE/anchor_macro_nRMSE * macro_kWh_RMSE/anchor_macro_kWh_RMSE)",
        "selection_minimum_improvement": 1e-8,
        "objective": protocol.get('method_objectives',{}).get(variant,variant),
        "gradient_diagnostics": dict(preclip=True,updates=gradient_updates,gradient_passes=gradient_updates,gradient_passes_per_update=1,
             clipped_updates=gradient_clipped_updates,clip_fraction=gradient_clipped_updates/max(gradient_updates,1),
             mean_norm=gradient_norm_sum/max(gradient_updates,1),maximum_norm=gradient_norm_max),
        "huber_delta": float(config["huber_delta"]),
        "anchor": "seven_day_mean", "prediction_clipping": False,
        "training": config,
    }
    restored = predict_saved(record, monitor, protocol)
    record["reload_prediction_exact"] = bool(np.array_equal(reference, restored))
    record["reload_max_abs_difference"] = float(np.max(np.abs(reference - restored)))
    if not record["reload_prediction_exact"]:
        raise RuntimeError("Saved model failed exact monitor prediction reload check")
    record["retained_checkpoints"] = [
        {"step": int(row["step"]), "weights_path": str(destination / "retained_checkpoints" / f"weights_step{row['step']:04d}.pt"),
         "sha256": hashlib.sha256((destination / "retained_checkpoints" / f"weights_step{row['step']:04d}.pt").read_bytes()).hexdigest()}
        for row in trace]
    if building_risk is not None:
        profile = destination / "building_risk_profile.json"
        _write_json(profile, building_risk.profile())
        record["building_risk_profile"] = {
            "path": str(profile), "sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
            "step": int(config["max_updates"]),
        }
    _write_json(destination / "fit_result.json", record)
    del history_tensor, calendar_tensor, target_tensor, scale_tensor, optimizer, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def _ridge_features(part: Part, indices: np.ndarray | slice, spline: bool = False) -> np.ndarray:
    history = np.asarray(part["X"][indices], dtype=np.float64)
    scale = np.asarray(part["scale"][indices], dtype=np.float64)
    calendar = np.asarray(part["calendar"][indices], dtype=np.float64)
    columns=[history/scale[:,None],calendar[:,:,:7].reshape(len(history),-1),calendar[:,0,7:]]
    if spline:columns.extend((np.asarray(part['spline_history'][indices],dtype=np.float64),np.asarray(part['anchor_profile'][indices],dtype=np.float64)))
    columns.append(np.ones(len(history),dtype=np.float64))
    return np.column_stack(columns)


def _predict_ridge(coefficient: np.ndarray, part: Part,
                   batch_size: int = 8192, spline: bool = False) -> np.ndarray:
    result = np.empty((len(part["X"]), 24), dtype=np.float32)
    for start in range(0, len(result), batch_size):
        stop = min(start + batch_size, len(result))
        indices = slice(start, stop)
        result[indices] = (_baseline(part, np.float64)[indices]
                           + _scale(part, np.float64)[indices, None]
                           * (_ridge_features(part, indices,spline=spline) @ coefficient))
    return result


def predict_baseline(record: dict, part: Part) -> np.ndarray:
    method = record["method"]
    history = np.asarray(part["X"], dtype=np.float32)
    if method == "persistence":
        return np.repeat(history[:, -1:], 24, axis=1)
    if method == "daily_seasonal":
        return history[:, -24:].copy()
    if method == "weekly_seasonal":
        return history[:, :24].copy()
    if method == "seven_day_mean":
        return _baseline(part).copy()
    if method=='median_day':return np.asarray(part['median_anchor']).copy()
    if method in ('ridge','ridge_balanced','ridge_spline','ridge_balanced_spline'):
        return _predict_ridge(np.load(record['coefficients_path'],allow_pickle=False),part,spline=method.endswith('_spline'))
    raise ValueError(f"Unknown baseline: {method}")


def fit_baselines(train: Part, monitor: Part, protocol: dict,
                  destination: Path) -> list[dict]:
    """Two linear objectives share exposures; all choices use full-monitor score."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    records = [{"method": method, "seed": None, "parameter_count": 0,
                "fit_seconds": 0.0, "anchor": None, "prediction_clipping": False}
               for method in protocol.get('new_fixed_methods',['median_day'])]
    lambdas = sorted(float(value) for value in protocol.get("ridge", {}).get(
        "lambdas", [1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0]))
    if not lambdas or any(value <= 0 for value in lambdas):
        raise ValueError("Ridge lambdas must be a non-empty positive grid")
    for seed in protocol.get("seeds", [42, 43, 44]):
        stream_started = time.perf_counter()
        counts = np.zeros(len(train["X"]), dtype=np.int64)
        exposure_hash = hashlib.sha256()
        for indices in training_stream(train, int(seed), protocol):
            exposure_hash.update(indices.astype("<i8").tobytes())
            np.add.at(counts, indices, 1)
        examples = np.flatnonzero(counts)
        total_exposures = int(counts.sum())
        if total_exposures == 0:
            raise ValueError("Ridge fitting requires a positive training budget")
        sampling_seconds=time.perf_counter()-stream_started
        for method in protocol['ridge']['new_methods']:
            directory=destination/f'{method}_seed{seed}';directory.mkdir(exist_ok=True)
            result_path=directory/'fit_result.json'
            if result_path.exists():
                records.append(json.loads(result_path.read_text(encoding='utf-8')));continue
            started=time.perf_counter()
            spline=method.endswith('_spline')
            dimension=168+24*7+(train['calendar'].shape[-1]-7)+1+(192 if spline else 0)
            gram=np.zeros((dimension,dimension),dtype=np.float64);cross=np.zeros((dimension,24),dtype=np.float64)
            weights=counts.astype(np.float64)
            if method in ('ridge_balanced','ridge_balanced_spline'):
                weights*=.5+.5*(np.asarray(train['scale'],dtype=np.float64)/_training(protocol)['raw_unit_scale_kwh'])**2
            mass=float(weights.sum());assert np.isfinite(mass) and mass>0
            for start in range(0,len(examples),8192):
                index=examples[start:start+8192];features=_ridge_features(train,index,spline=spline)
                target=(np.asarray(train['y'][index],dtype=np.float64)-np.asarray(train['baseline'][index],dtype=np.float64))/np.asarray(train['scale'][index],dtype=np.float64)[:,None]
                gram+=features.T@(features*weights[index,None]);cross+=features.T@(target*weights[index,None])
            gram/=mass;cross/=mass;penalty=np.eye(dimension);penalty[-1,-1]=0
            candidates=[];best_score=float('inf');best_lambda=None;selected_coefficient=None
            for alpha in lambdas:
                try:
                    system=gram+alpha*penalty;coefficient=np.linalg.solve(system,cross)
                    residual=float(np.linalg.norm(system@coefficient-cross)/max(np.linalg.norm(cross),1.))
                    if not np.isfinite(coefficient).all() or residual>1e-6: raise ValueError('Invalid normal-equation residual')
                    value=score(_predict_ridge(coefficient,monitor,spline=spline),monitor)
                    if not np.isfinite(value): raise ValueError('Nonfinite monitor score')
                    candidate_path=directory/f'coefficients_lambda{alpha:g}.npy';np.save(candidate_path,coefficient,allow_pickle=False)
                    candidates.append(dict(**{'lambda':alpha},valid=True,monitor_score=value,normal_equation_relative_residual=residual,
                        condition_number=float(np.linalg.cond(system)),coefficients_path=str(candidate_path),sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest()))
                    if value<best_score or (value==best_score and (best_lambda is None or alpha>best_lambda)):
                        best_score,best_lambda,selected_coefficient=value,alpha,coefficient
                except (np.linalg.LinAlgError,ValueError,AssertionError,FloatingPointError) as error:
                    candidates.append(dict(**{'lambda':alpha},valid=False,error=str(error)))
            if selected_coefficient is None: raise RuntimeError('All Ridge candidates invalid: '+method)
            coefficient_path=directory/'coefficients.npy';np.save(coefficient_path,selected_coefficient,allow_pickle=False)
            selected=next(r for r in candidates if r['lambda']==best_lambda)
            record=dict(method=method,seed=int(seed),directory=str(directory),coefficients_path=str(coefficient_path),
                selected_lambda=best_lambda,best_monitor_score=best_score,candidates=candidates,
                lambda_grid_boundary=best_lambda in (lambdas[0],lambdas[-1]),lambda_at_lower_bound=best_lambda==lambdas[0],
                lambda_at_upper_bound=best_lambda==lambdas[-1],selected_condition_number=selected['condition_number'],
                parameter_count=dimension*24,feature_dimension=dimension,training_exposures=total_exposures,
                unique_training_examples=len(examples),exposure_sha256=exposure_hash.hexdigest(),
                fit_seconds=time.perf_counter()-started,sampling_seconds_shared=sampling_seconds,device='cpu_float64',
                anchor='seven_day_mean',prediction_clipping=False,intercept_penalized=False,
                gram_normalization='sum exposure weights',weighted_mass=mass,
                squared_loss_weights='1' if method in ('ridge','ridge_spline') else '0.5+0.5*(history_scale/train_raw_unit_scale)^2',
                tie_rule='stronger_lambda',monitor_examples=len(monitor['X']),
                selection_metric='Geometric macro nRMSE and raw RMSE ratios to anchor',training=_training(protocol))
            reference=_predict_ridge(selected_coefficient,monitor,spline=spline);restored=predict_baseline(record,monitor)
            record['reload_prediction_exact']=bool(np.array_equal(reference,restored));record['reload_max_abs_difference']=float(np.max(np.abs(reference-restored)))
            assert record['reload_prediction_exact']
            _write_json(result_path,record);records.append(record)
            print(f'[{method} seed={seed}] lambda={best_lambda:g} monitor={best_score:.6f}',flush=True)
    _write_json(destination / "baseline_fit_results.json", records)
    return records
