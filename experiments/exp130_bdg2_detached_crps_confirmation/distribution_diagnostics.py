"""Auxiliary head diagnostic from complete locked prediction roles."""

import numpy as np
import torch

from distribution_loss import gaussian_crps
from models import NEW_METHODS
from runtime import write
from trainer import _baseline, _scale, load_model


def score_record(record, role, part, cfg):
    model = load_model(record["fit"], cfg)
    device = next(model.parameters()).device
    model.eval()
    scale = _scale(part)
    anchor = _baseline(part)
    point = np.load(record["evaluation_predictions"][role]["path"], mmap_mode="r")
    n = len(point)
    summaries = {key: np.zeros(24) for key in ("crps_kwh", "normalized_crps", "coverage80", "width80_kwh", "negative_lower80")}
    z80 = 1.2815515655446004
    with torch.inference_mode():
        for start in range(0, n, 1024):
            rows = slice(start, start + 1024)
            x = torch.from_numpy(np.asarray(part["X"][rows], dtype=np.float32) / scale[rows, None]).to(device)
            c = torch.from_numpy(np.asarray(part["calendar"][rows], dtype=np.float32)).to(device)
            mu, sigma = model.point_and_scale(x, c)
            restored = anchor[rows] + scale[rows, None] * mu.cpu().numpy()
            assert np.array_equal(restored, point[rows])
            target = torch.as_tensor(part["y"][rows], device=device, dtype=torch.float64)
            units = torch.as_tensor(scale[rows, None], device=device, dtype=torch.float64)
            mu_raw = torch.as_tensor(restored, device=device, dtype=torch.float64)
            sigma = sigma.double()
            assert torch.isfinite(sigma).all() and torch.all(sigma >= .05)
            error = (mu_raw - target) / units
            crps = gaussian_crps(error, sigma)
            half = z80 * sigma
            for key, value in (
                ("crps_kwh", crps * units), ("normalized_crps", crps),
                ("coverage80", error.abs() <= half), ("width80_kwh", 2. * half * units),
                ("negative_lower80", mu_raw - half * units < 0.),
            ):
                summaries[key] += value.sum(dim=0, dtype=torch.float64).cpu().numpy()
    return dict(method=record["method"], seed=record["seed"], role=role, origins=n,
                by_hour={k: (v / n).tolist() for k, v in summaries.items()},
                aggregate={k: float(v.mean() / n) for k, v in summaries.items()},
                point_reload_exact=True)


def distribution_diagnostics(records, parts, cfg, out):
    selected = [row for row in records if row["method"] in NEW_METHODS and row["budget"] == cfg["training"]["max_updates"]]
    rows = [score_record(r, role, part, cfg) for r in selected for role, part in parts.items()]
    result = dict(rows=rows, passed=True, central_interval=.8, weighting="Each origin and hour equally within role",
                  additional_selection=False, final_test_loaded=False)
    write(out / "distribution_diagnostics.json", result)
    return result
