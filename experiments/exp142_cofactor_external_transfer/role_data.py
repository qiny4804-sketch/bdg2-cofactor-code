"""Allowlisted BDG2 cache access and independent reconstruction of known inputs."""

import csv
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np

from artifact_audit import DEV, ROLES, check_hash, now, read, require
from conditioning import fit_conditioner

FIELDS = ("X", "y", "calendar", "scale", "baseline", "building_id", "site_id", "origin_index", "origin_s")


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def anchor_forecast(baseline):
    return baseline.astype(np.float32, copy=False)


def load_role(config, role, selection=None):
    require(role in ROLES, f"Unavailable role: {role}")
    if role == DEV:
        require(selection is not None, "Development requires a selection lock")
        directory, lock_sha = selection
        check_hash(directory / "selection_lock.json", lock_sha)
        lock = read(directory / "selection_lock.json")
        require(lock["role"] == "monitor" and not lock["development_accessed"], "Invalid selection lock")
        require(datetime.fromisoformat(now()) >= datetime.fromisoformat(lock["locked_at"]), "Invalid lock time")
    spec = config["inputs"]["caches"][role]
    check_hash(spec["path"], spec["sha256"])
    with np.load(spec["path"], allow_pickle=False) as data:
        part = {name: data[name] for name in FIELDS}
    sites = sorted(np.unique(part["site_id"]).tolist())
    require(not set(sites).intersection(config["sealed_sites"]), "Unexpected site access")
    n = spec["n_origins"]
    buildings, order, inverse, counts = np.unique(
        part["building_id"], return_index=True, return_inverse=True, return_counts=True,
    )
    require(len(buildings) == spec["n_buildings"] and len(sites) == spec["n_sites"], f"{role}: role counts differ")
    require(role != DEV or sites == config["sites_dev"], "Development assignments differ")
    require(part["X"].shape == (n, 168) and part["y"].shape == part["baseline"].shape == (n, 24)
            and part["scale"].shape == (n,) and part["calendar"].shape == (n, 24, 5),
            f"{role}: invalid cache dimensions")
    require(all(np.isfinite(part[key]).all() for key in ("X", "y", "calendar", "scale", "baseline")),
            f"{role}: nonfinite cache")
    require(np.all(part["site_id"] == part["site_id"][order][inverse]), f"{role}: inconsistent building site")
    dates = part["origin_s"].astype("datetime64[s]")
    year = np.datetime64(str(spec["year"]), "Y")
    start = dates - np.timedelta64(config["history"] - 1, "h")
    end = dates + np.timedelta64(max(config["horizons"]), "h")
    require(np.all(start.astype("datetime64[Y]") == year) and np.all(end.astype("datetime64[Y]") == year),
            f"{role}: window crosses the declared year")
    rebuilt_scale = np.maximum(1, part["X"].mean(axis=1, dtype=np.float64))
    require(np.all(part["scale"] >= 1) and np.allclose(part["scale"], rebuilt_scale, rtol=1e-6, atol=1e-5),
            f"{role}: window scale differs from the 168 observed loads")
    receipt = {
        "role": role, "loaded_at": now(), "origins": n, "n_buildings": len(buildings), "sites": sites,
        "min_input_time": str(start.min()), "max_target_time": str(end.max()), "year": spec["year"],
        "cache_sha256": spec["sha256"], "scale_max_abs_difference": float(np.max(np.abs(part["scale"] - rebuilt_scale))),
    }
    groups = {
        "buildings": buildings, "first": order, "inverse": inverse, "counts": counts,
        "sites": part["site_id"][order],
    }
    return part, groups, receipt


def metadata_for(config, ids):
    spec = config["inputs"]["metadata"]
    path = Path(spec["path"])
    check_hash(path, spec["sha256"])
    needed = set(ids)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["building_id"]: row for row in csv.DictReader(stream) if row["building_id"] in needed}
    require(rows.keys() == needed, "Metadata missing for an admitted building")
    return rows


def usage(row):
    return row.get("primaryspaceusage", "").strip().casefold()


def log_area(row):
    try:
        value = float(row["sqm"])
    except (ValueError, TypeError):
        return None
    return float(np.log1p(value)) if np.isfinite(value) and value > 0 else None


def fit_features(config, part, buildings):
    metadata = metadata_for(config, buildings)
    area = [log_area(row) for row in metadata.values()]
    valid = np.array([v for v in area if v is not None], dtype=np.float64)
    return {
        "area_center": float(np.median(valid)), "area_span": float(max(np.quantile(valid, .75) - np.quantile(valid, .25), 1.)),
        "categories": sorted({usage(row) for row in metadata.values()} - {""}),
        "conditioning": fit_conditioner(part),
    }


def add_features(config, role, part, groups, spec):
    expected = config["inputs"]["caches"][role]
    buildings = groups["buildings"]
    metadata = metadata_for(config, buildings)
    categories = {category: i for i, category in enumerate(spec["categories"])}
    static = np.zeros((len(buildings), len(categories) + 2), dtype=np.float32)
    for i, building in enumerate(buildings):
        row = metadata[building]
        area = log_area(row)
        if area is None:
            static[i, 1] = 1
        else:
            static[i, 0] = (area - spec["area_center"]) / spec["area_span"]
        purpose = usage(row)
        if purpose in categories:
            static[i, 2 + categories[purpose]] = 1
    context = static[groups["inverse"]]
    future = (part["origin_s"][:, None] + 3600 * np.arange(1, 25)[None, :]).astype("datetime64[s]")
    years = future.astype("datetime64[Y]")
    start = years.astype("datetime64[s]")
    end = (years + 1).astype("datetime64[s]")
    phase = 2 * np.pi * (future - start).astype(np.int64) / (end - start).astype(np.int64)
    annual = np.stack((np.sin(phase), np.cos(phase)), axis=-1).astype(np.float32)
    base_clock = np.concatenate((part["calendar"], annual,
                                 np.broadcast_to(context[:, None], (len(context), 24, context.shape[1]))), axis=-1)
    require(array_digest(base_clock) == expected["feature_sha256"], f"{role}: static/annual feature hash changed")
    conditioner = spec["conditioning"]
    scaled = ((np.log1p(part["scale"].astype(np.float64)) - conditioner["log_scale_center"])
              / conditioner["log_scale_span"]).astype(np.float32)
    calendar = np.concatenate((base_clock, np.broadcast_to(scaled[:, None, None], (len(scaled), 24, 1))), axis=-1)
    require(array_digest(calendar) == expected["augmented_sha256"], f"{role}: scale feature hash changed")
    part["calendar"] = calendar
    return metadata


def role_isolation(fit, monitor, development=None):
    require(set(fit["sites"]).issuperset(monitor["sites"]), "Monitor contains unregistered development sites")
    require(fit["max_target_time"] < monitor["min_input_time"], "Fit and monitor window times overlap")
    if development is not None:
        require(not set(development["sites"]).intersection(fit["sites"]), "Development sites overlap fit")
