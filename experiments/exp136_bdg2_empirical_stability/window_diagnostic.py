"""Trace the largest normalized-RMSE building contribution to its cached windows."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from artifact_audit import DEV, METRICS, ROOT, check_hash, read, require
from inputs import close


def audit_focus_window(archive, configs, building, focus_record, cases):
    require(archive.passed_monitor_lock, "Window diagnostic requires the committed monitor lock")
    config = configs["window_diagnostic"]
    spec = config["cache"]
    access = read(archive.file("baseline", "access_external_development.json"))
    require(access["cache_sha256"] == spec["sha256"] and access["origins"] == spec["n_origins"],
            "Unexpected development cache identity")
    cache = Path(spec["path"])
    check_hash(cache, spec["sha256"])
    h = configs["horizon"]
    require(h == 24, "Unexpected diagnostic horizon")
    with np.load(cache, allow_pickle=False) as contents:
        bid = contents["building_id"]
        site = contents["site_id"]
        require(len(bid) == spec["n_origins"] and sorted(set(site.tolist())) == configs["dev_sites"],
                "Development cache does not match declared site population")
        indices = np.flatnonzero(bid == focus_record["building_id"])
        y = contents["y"][indices, :h].astype(np.float64)
        x = contents["X"][indices].astype(np.float64)
        scale = contents["scale"][indices].astype(np.float64)
        time = contents["origin_s"][indices]
    index = building["ids"].index(focus_record["building_id"])
    require(len(indices) == building["origins"][index] and np.all(scale >= 1), "Invalid diagnostic building slice")
    require(np.isfinite(y).all() and np.isfinite(x).all() and
            np.allclose(scale, np.maximum(1, x.mean(axis=1)), rtol=1e-6, atol=1e-5), "Diagnostic history scale differs")
    proof = read(archive.file("assignments", "analysis_checks.json"))["consistency"]
    table_index = configs["reported_horizons"].index(h)
    sources, squared = [], []
    predicted = []
    for row_index, case in enumerate(cases):
        if case["method"] != configs["focus_method"]:
            continue
        receipt = next(r for r in proof if r["role"] == DEV and r["case_id"] == case["case_id"])
        source = Path(receipt["path"]).resolve()
        require(source.is_relative_to(ROOT), "Archived prediction path escaped project root")
        check_hash(source, receipt["sha256"])
        values = np.load(source, mmap_mode="r", allow_pickle=False)
        require(values.shape == (spec["n_origins"], h), "Archived forecast shape differs")
        prediction = values[indices].astype(np.float64)
        error = prediction - y
        weighted = (error / scale[:, None]) ** 2
        computed = [float(np.sqrt(np.mean(value))) for value in (error ** 2, weighted)]
        close(computed, building["values"][table_index, row_index, index], configs, "Diagnostic building forecast")
        squared.append(weighted)
        predicted.append(prediction)
        sources.append({"case_id": case["case_id"], "seed": case["seed"], "path": str(source),
                        "sha256": receipt["sha256"], **dict(zip(METRICS, computed, strict=True))})
    require(len(sources) == 3, "Expected three frozen diagnostic forecasts")
    mass = np.mean(squared, axis=0)
    row, horizon = map(int, np.unravel_index(int(mass.argmax()), mass.shape))
    total = float(mass.sum())
    predicted = np.stack(predicted)
    floor = scale == 1
    return {
        "role": DEV, "cache_sha256": spec["sha256"], "building_id": focus_record["building_id"],
        "site_id": focus_record["site_id"], "origins": len(indices), "seeds": sources,
        "macro_building_fraction": focus_record["building_fraction"], "historical_scale_median_kwh": float(np.median(scale)),
        "scale_floor_origins": int(floor.sum()), "scale_floor_squared_error_share": float(mass[floor].sum() / total),
        "largest_origin": datetime.fromtimestamp(int(time[row]), timezone.utc).isoformat(),
        "largest_error_horizon": horizon + 1, "largest_error_target_kwh": float(y[row, horizon]),
        "largest_error_predictions_kwh": predicted[:, row, horizon].tolist(),
        "largest_origin_history_kwh_mean": float(x[row].mean()), "largest_origin_scale_kwh": float(scale[row]),
        "largest_origin_error_share": float(mass[row].sum() / total),
        "largest_origin_hour_error_share": float(mass[row, horizon] / total),
        "future_time_of_largest_error": datetime.fromtimestamp(int(time[row]) + 3600 * (horizon + 1), timezone.utc).isoformat(),
        "denominator": "Summed squared normalized errors across all origins and 24 leads of the building, averaged over the locked seeds",
        "all_primary_buildings_retained": True, "final_test_loaded": False,
    }
