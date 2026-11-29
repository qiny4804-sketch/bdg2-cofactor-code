"""Reconstruct complete, causal hourly windows and score frozen forecasts."""

import csv
from collections import defaultdict
from datetime import datetime
import hashlib
from io import TextIOWrapper
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from artifact_audit import ROOT, check_hash, require

FIELDS = ("X", "y", "origin", "issue", "building", "scale", "baseline", "calendar")
TARGET = "ElImp"
METRICS = ("rmse_kwh", "normalized_rmse", "mae_kwh")
LEADS = {"all": slice(0, 24), "1-6": slice(0, 6), "7-12": slice(6, 12), "13-24": slice(12, 24)}


def encode(last_label_s, static, scale, spec):
    """Use the source feature convention on the target standard-time labels."""
    future_hour = last_label_s[:, None] // 3600 + np.arange(1, 25)
    daily = 2 * np.pi * (future_hour % 24) / 24
    weekly = 2 * np.pi * ((future_hour + 3 * 24) % 168) / 168
    hour = np.broadcast_to(np.arange(1, 25, dtype=np.float64)[None, :] / 24, daily.shape)
    clock = np.stack((hour, np.sin(daily), np.cos(daily), np.sin(weekly), np.cos(weekly)), axis=-1).astype(np.float32)
    future = (last_label_s[:, None] + 3600 * np.arange(1, 25)[None, :]).astype("datetime64[s]")
    years = future.astype("datetime64[Y]")
    start = years.astype("datetime64[s]")
    end = (years + 1).astype("datetime64[s]")
    phase = 2 * np.pi * (future - start).astype(np.int64) / (end - start).astype(np.int64)
    annual = np.stack((np.sin(phase), np.cos(phase)), axis=-1).astype(np.float32)
    cond = spec["conditioning"]
    scaled = ((np.log1p(scale.astype(np.float64)) - cond["log_scale_center"]) / cond["log_scale_span"]).astype(np.float32)
    return np.concatenate((clock, annual, np.broadcast_to(static[:, None], (*daily.shape, static.shape[1])),
                           np.broadcast_to(scaled[:, None, None], (*daily.shape, 1))), axis=-1)


def read_meter(raw, name, year):
    rows = csv.reader(TextIOWrapper(raw, encoding="utf-8-sig", newline=""), delimiter=";")
    meta = {}
    units = []
    for row in rows:
        if row and row[0] == "TimeStamp":
            columns = row
            break
        if len(row) >= 2 and row[0] and all(not field.strip() for field in row[2:]):
            meta[row[0].strip().lower()] = row[1].strip()
        if TARGET not in row and "Wh" in row:
            units.append(row)
    else:
        raise ValueError(f"Missing time-series header: {name}")
    identifier = Path(name).stem.split("_")[1]
    require(meta["building_id"] == identifier and meta["time_zone"] == "Etc/Gmt-1", f"ID or timezone differs: {name}")
    if TARGET not in columns:
        return meta, None
    idx = columns.index(TARGET)
    require(columns.count(TARGET) == 1 and any(len(r) > idx and r[idx] == "Wh" for r in units),
            f"ElImp unit mismatch: {name}")
    first = datetime(year, 1, 1)
    size = int((datetime(year + 1, 1, 1) - first).total_seconds()) // 3600
    power = np.full(size, np.nan)
    seen = set()
    for row in rows:
        if not row or not row[0].startswith(f"{year}-"):
            continue
        tm = datetime.fromisoformat(row[0])
        offset = tm.utcoffset()
        require(offset is not None and offset.total_seconds() == 3600
                and tm.minute == tm.second == tm.microsecond == 0, f"Non-hourly timestamp: {name}")
        index = int((tm.replace(tzinfo=None) - first).total_seconds()) // 3600
        require(index not in seen, f"Duplicate timestamp: {name}")
        seen.add(index)
        token = row[idx].strip()
        if token.lower() not in ("", "nan", "na"):
            power[index] = float(token) / 1000
    return meta, power


def materialize(plan, spec):
    archive = ROOT / plan["archive"]
    check_hash(archive, plan["archive_sha256"])
    with archive.open("rb") as file:
        require(hashlib.file_digest(file, "md5").hexdigest() == plan["official_md5"], "Data MD5 mismatch")
    streams = defaultdict(list)
    quality = []
    year = plan["year"]
    year_start_s = np.datetime64(f"{year}-01-01T00:00:00", "s").astype(np.int64)
    offsets = np.arange(-168, 24)
    with ZipFile(archive) as zipped:
        names = sorted(n for n in zipped.namelist() if re.fullmatch(r"building_\d+\.txt", Path(n).name))
        require(len(names) == len({Path(n).stem for n in names}) == 45, "Official asset roster differs")
        for name in names:
            with zipped.open(name) as stream:
                meta, power = read_meter(stream, name, year)
            building = meta["building_id"]
            row = {"asset": building, "category": meta.get("building_category", ""),
                   "reported_component_buildings": meta.get("number_of_buildings", "")}
            if power is None:
                quality.append({**row, "admitted": False, "reason": "missing_ElImp", "valid_fraction": "",
                                "positive_fraction": "", **{f"n_issue_{h:02d}": 0 for h in plan["origin_hours"]}})
                continue
            valid = np.isfinite(power) & (power >= 0)
            positive = np.isfinite(power) & (power > 0)
            candidate = np.arange(168, len(power) - 23, 6)
            require(np.all(np.isin(candidate % 24, plan["origin_hours"])), "Issue geometry mismatch")
            window = candidate[np.all(valid[candidate[:, None] + offsets], axis=1)]
            issue_count = {f"n_issue_{h:02d}": int(np.sum(window % 24 == h)) for h in plan["origin_hours"]}
            reasons = (
                ("coverage", valid.mean() < plan["min_annual_valid"]),
                ("positive_fraction", positive.mean() < plan["min_annual_positive"]),
                ("constant", not valid.any() or np.ptp(power[valid]) == 0),
                ("issue_support", min(issue_count.values()) < plan["min_origins_per_issue"]),
            )
            why = "+".join(label for label, failed in reasons if failed)
            quality.append({**row, "admitted": not why, "reason": why, "valid_fraction": float(valid.mean()),
                            "positive_fraction": float(positive.mean()), **issue_count})
            if why:
                continue
            values = power[window[:, None] + offsets].astype(np.float32)
            streams["X"].append(values[:, :168])
            streams["y"].append(values[:, 168:])
            streams["origin"].append(year_start_s + 3600 * window)
            streams["issue"].append(window % 24)
            streams["building"].append(np.repeat(building, len(window)))
    require(sum(r["admitted"] for r in quality) >= plan["min_meter_assets"], "External cohort below frozen admission support")
    data = {key: np.concatenate(values) for key, values in streams.items()}
    data["scale"] = np.maximum(data["X"].mean(axis=1, dtype=np.float64), 1)
    data["baseline"] = data["X"].reshape(-1, 7, 24).mean(axis=1, dtype=np.float64)
    static = np.zeros((len(data["y"]), 2 + len(spec["categories"])), dtype=np.float32)
    static[:, 1] = 1
    data["calendar"] = encode(data["origin"] - 3600, static, data["scale"], spec)
    return data, quality


def metrics(part, raw, identity, independent=False):
    n = len(raw)
    require(raw.shape == (n, 24) and raw.shape == part["y"].shape and np.isfinite(raw).all(), "Invalid forecast geometry")
    ids, inv = np.unique(part["building"], return_inverse=True)
    scaled = part["scale"][:, None]
    hist_positive = np.all(part["X"] > 0, axis=1)
    out, by_asset, negatives = [], [], []
    for mode, prediction in (("original", raw), ("clip_zero", np.maximum(raw, 0))):
        residual = prediction.astype(np.float64) - part["y"]
        for issue in (0, 6, 12, 18):
            issue_mask = part["issue"] == issue
            values = prediction[issue_mask]
            negatives.append({**identity, "mode": mode, "issue": issue, "points": values.size,
                              "negative": int(np.sum(values < 0)), "below_minus_1": int(np.sum(values < -1)),
                              "below_minus_10": int(np.sum(values < -10))})
            sets = [("full", "all", issue_mask)]
            if mode == "original":
                sets += [("full", band, issue_mask) for band in LEADS if band != "all"]
                sets.append(("history_all_positive", "all", issue_mask & hist_positive))
            for cohort, band, mask in sets:
                if not mask.any():
                    continue
                e = residual[mask, LEADS[band]]
                weights = scaled[mask]
                idx = inv[mask]
                count = np.bincount(idx, minlength=len(ids))
                keep = count > 0
                if independent:
                    values_by_asset = []
                    for b in np.flatnonzero(keep):
                        sel = idx == b
                        local = e[sel]
                        values_by_asset.append((np.sqrt(np.mean(local ** 2)),
                                                np.sqrt(np.mean((local / weights[sel]) ** 2)),
                                                np.mean(np.abs(local))))
                    scores = np.array(values_by_asset).T
                else:
                    inputs = (e ** 2, (e / weights) ** 2, np.abs(e))
                    totals = [np.bincount(idx, weights=z.mean(1), minlength=len(ids))[keep] / count[keep] for z in inputs]
                    scores = np.stack((np.sqrt(totals[0]), np.sqrt(totals[1]), totals[2]))
                common = {**identity, "mode": mode, "issue": issue, "cohort": cohort, "lead": band}
                out.append({**common, "origins": int(mask.sum()), "assets": int(keep.sum()),
                            **dict(zip(METRICS, scores.mean(axis=1).tolist(), strict=True))})
                if mode == "original" and band == "all" and cohort == "full":
                    for i, b in enumerate(ids[keep]):
                        by_asset.append({**common, "asset": str(b), "origins": int(count[keep][i]),
                                         **dict(zip(METRICS, scores[:, i].tolist(), strict=True))})
    return out, by_asset, negatives
