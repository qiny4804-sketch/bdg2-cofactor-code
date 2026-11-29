"""Re-score identical paired forecasts at deliberately fixed normalizer floors."""

from pathlib import Path

import numpy as np

from artifact_audit import DEV, ROOT, check_hash, inside, read, require
from inputs import close
from selection_analysis import RULES, dual, ordered_scores


def load_cache(archive, config, role):
    require(role == "monitor" or (role == DEV and archive.passed_monitor_lock), "Cache role is sealed")
    spec = config["caches"][role]
    path = Path(spec["path"])
    check_hash(path, spec["sha256"])
    with np.load(path, allow_pickle=False) as npz:
        field = {key: npz[key] for key in ("y", "scale", "building_id", "site_id")}
    names, first, groups, counts = np.unique(field["building_id"], return_index=True, return_inverse=True, return_counts=True)
    allowed_sites = config["monitor_sites"] if role == "monitor" else config["dev_sites"]
    sites = field["site_id"][first]
    require(np.all(field["site_id"] == sites[groups]) and sorted(set(sites.tolist())) == allowed_sites,
            "Cache contains a different site population")
    require(len(names) == spec["n_buildings"] and field["y"].shape == (spec["n_origins"], config["horizon"])
            and np.isfinite(field["y"]).all() and np.isfinite(field["scale"]).all() and np.min(field["scale"]) >= 1,
            "Unexpected cache geometry or values")
    return field, names, groups, counts, sites


def archive_member(archive, owner, relative):
    base, manifest = archive.runs[owner, "run"]
    path = inside(base, relative)
    check_hash(path, manifest[relative])
    return path


def forecast_paths(archive, cases, role):
    specs = {}
    if role == DEV:
        require(archive.passed_monitor_lock, "Development prediction lock missing")
        checks = read(archive.file("assignments", "analysis_checks.json"))["consistency"]
        specs = {r["case_id"]: (r["path"], r["sha256"]) for r in checks if r["role"] == DEV}
        extra = read(archive_member(archive, "baseline", "prediction_checks.json"))
        for row in extra:
            if row["role"] == DEV:
                specs[row["case_id"]] = row["path"], row["sha256"]
    paths = []
    for case in cases:
        name, checksum = case["monitor"] if role == "monitor" else specs[case["case_id"]]
        path = Path(name)
        if not path.is_absolute():
            path = archive_member(archive, "baseline", name)
        require(path.resolve().is_relative_to(ROOT), "Prediction escaped the project tree")
        require(path.name.startswith("monitor_") if case["method"] == "tide" and role == "monitor" else True,
                "Unexpected new monitor forecast path")
        paths.append((path, checksum))
    return paths


def build_reducer(groups, counts, independent):
    if not independent:
        return lambda vector: np.sqrt(np.bincount(groups, weights=vector, minlength=len(counts)) / counts)
    order = np.argsort(groups, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    return lambda vector: np.sqrt(np.add.reduceat(vector[order], starts) / counts)


def evaluate(archive, config, role, cases, historical, focus_building, independent=False):
    field, names, groups, counts, sites = load_cache(archive, config, role)
    floors = config["floors_kwh"]
    weights = 1 / np.maximum(field["scale"][None, :], np.array(floors)[:, None]) ** 2
    reducer = build_reducer(groups, counts, independent)
    site_masks = [sites == s for s in historical["sites"]]
    target = field["y"]
    reference = historical["values"][config["reported_horizons"].index(config["horizon"])]
    summaries = np.empty((len(floors), len(cases), 2))
    at_floor = [int((field["scale"] <= f).sum()) for f in floors]
    focus = int(np.flatnonzero(names == focus_building)[0]) if focus_building is not None and focus_building in names else None
    shares = np.empty((len(floors), len(cases)))
    largest_difference = 0.
    receipts = []
    for j, (path, checksum) in enumerate(forecast_paths(archive, cases, role)):
        check_hash(path, checksum)
        prediction = np.load(path, mmap_mode="r", allow_pickle=False)
        require(prediction.shape == target.shape and np.isfinite(prediction).all(), f"Invalid prediction {path}")
        error = prediction.astype(np.float64) - target
        mse = np.mean(error ** 2, axis=1)
        raw = reducer(mse)
        base_sites = []
        for i, w in enumerate(weights):
            norm = reducer(mse * w)
            pair = np.stack((raw, norm), axis=1)
            sites_values = np.stack([pair[mask].mean(axis=0) for mask in site_masks])
            summaries[i, j] = sites_values.mean(axis=0)
            if i == 0:
                base_sites = sites_values
            if focus is not None:
                n_site = int((sites == sites[focus]).sum())
                shares[i, j] = norm[focus] / (n_site * len(site_masks) * summaries[i, j, 1])
        largest_difference = max(largest_difference, close(base_sites, reference[j], config, f"{role} floor-1 agreement"))
        receipts.append({"case_id": cases[j]["case_id"], "path": str(path), "sha256": checksum})
    selection = {}
    scores = []
    anchor = next(j for j, c in enumerate(cases) if c["method"] == config["stability_anchor"])
    for i, floor in enumerate(floors):
        ref = dict(kwh_rmse=float(summaries[i, anchor, 0]), normalized_rmse=float(summaries[i, anchor, 1]))
        batch = []
        for j, (case, (raw, norm)) in enumerate(zip(cases, summaries[i], strict=True)):
            value = {"kwh_rmse": float(raw), "normalized_rmse": float(norm)}
            row = {"role": role, "floor_kwh": floor, "case_id": case["case_id"], "method": case["method"],
                   "seed": case["seed"], **value, "dual_score": dual(value, ref), "n_windows_at_or_below_floor": at_floor[i]}
            if focus is not None:
                row["focus_normalized_fraction"] = float(shares[i, j])
            batch.append(row)
        scores.extend(batch)
        selection[str(floor)] = ordered_scores(batch)
    return selection, scores, {
        "cache_sha256": config["caches"][role]["sha256"], "prediction_receipts": receipts,
        "max_floor1_site_difference": largest_difference, "windows": len(target),
        "historical_floor1_reproduced": True,
    }


def transfer(choices, development):
    output = []
    for floor, rankings in development.items():
        for rule, chosen in choices[floor].items():
            for metric in RULES:
                order = rankings[metric]
                pos, score = next((i, r["score"]) for i, r in enumerate(order, 1) if r["method"] == chosen)
                output.append({"floor_kwh": int(floor), "selector": rule, "selected_method": chosen,
                               "metric": metric, "development_rank": pos, "development_score": score,
                               "retrospective_best": order[0]["method"],
                               "regret_pct": 100 * (score / order[0]["score"] - 1)})
    return output
