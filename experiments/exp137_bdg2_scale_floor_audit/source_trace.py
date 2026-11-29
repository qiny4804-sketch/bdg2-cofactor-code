"""Trace the exact pre-declared development time range in the official wide CSV."""

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from artifact_audit import DEV, ROOT, check_hash, inside, read, require


def historical_window(config):
    pin = config["upstream_window"]
    path = inside(ROOT, pin["delivery"])
    check_hash(path, pin["delivery_sha256"])
    receipt = read(path)
    require(receipt["runs"]["run"] == pin["run"] and not receipt["final_test_loaded"], "Different EXP136 receipt")
    base = inside(ROOT, pin["run"]["path"])
    manifest = base / "output_manifest.json"
    check_hash(manifest, pin["run"]["output_manifest_sha256"])
    payload = base / "window_diagnostic.json"
    check_hash(payload, read(manifest)["files"][payload.name])
    return read(payload)


def selected_column(stream, building, wanted):
    header = next(csv.reader([stream.readline().decode("utf-8-sig")]))
    require(header[0] == "timestamp" and header.count(building) == 1, "Invalid official CSV header")
    column = header.index(building)
    found = {}
    for line in stream:
        cursor = line.find(b",")
        hour = line[:cursor].strip(b'"').replace(b"T", b" ")
        if hour not in wanted:
            continue
        require(hour not in found and b'"' not in line[cursor + 1:], "Unexpected duplicate or quoting in meter row")
        for _ in range(1, column):
            cursor = line.find(b",", cursor + 1)
            require(cursor >= 0, "Missing selected CSV column")
        end = line.find(b",", cursor + 1)
        token = line[cursor + 1:] if end < 0 else line[cursor + 1:end]
        token = token.strip()
        found[hour] = float(token) if token and token.lower() not in {b"nan", b"na", b"null"} else None
    return found


def audit(archive, config, window):
    require(archive.passed_monitor_lock, "Source trace requires the committed monitor comparison")
    role = config["caches"][DEV]
    spec = config["raw_source"]
    path = Path(spec["path"])
    require(path.stat().st_size == spec["bytes"], "Official electricity file size changed")
    sha = check_hash(path, spec["sha256"])
    cache = Path(role["path"])
    check_hash(cache, role["sha256"])
    b = window["building_id"]
    require(window["site_id"] in config["dev_sites"] and b.startswith(window["site_id"] + "_"), "Focus is outside development")
    origin = datetime.fromisoformat(window["largest_origin"])
    with np.load(cache, allow_pickle=False) as npz:
        mask = ((npz["building_id"] == b) & (npz["origin_s"] == int(origin.timestamp())) & (npz["site_id"] == window["site_id"]))
        matched = np.flatnonzero(mask)
        require(len(matched) == 1, "Previous diagnostic origin unavailable")
        idx = int(matched[0])
        observed = np.concatenate((npz["X"][idx], npz["y"][idx])).astype(np.float64)
        scale = float(npz["scale"][idx])
    relatives = list(range(1 - config["history_hours"], config["horizon"] + 1))
    iso = [(origin + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S") for i in relatives]
    wanted = {x.encode() for x in iso}
    with path.open("rb") as stream:
        extracted = selected_column(stream, b, wanted)
    rows = []
    for hour, delta, number in zip(iso, relatives, observed, strict=True):
        official = extracted.get(hour.encode())
        matches = official is not None and bool(np.isclose(official, number, atol=1e-5, rtol=1e-6))
        rows.append({"relative_hour": delta, "dataset_timestamp": hour, "role": "history" if delta <= 0 else "target",
                     "raw_csv_kwh": official, "cache_kwh": float(number), "matches": matches})
    peak = rows[relatives.index(window["largest_error_horizon"])]
    require(peak["cache_kwh"] == window["largest_error_target_kwh"], "Target differs from prior diagnostic")
    return rows, {"building_id": b, "site_id": window["site_id"], "origin": window["largest_origin"],
                  "official_sha256": sha, "cache_sha256": role["sha256"], "scale_kwh": scale,
                  "history_matching_hours": sum(r["matches"] for r in rows if r["role"] == "history"),
                  "target_matching_hours": sum(r["matches"] for r in rows if r["role"] == "target"),
                  "focus_hour": peak, "only_numeric_meter_column_read": b,
                  "meter_cause_established": False, "final_test_loaded": False}
