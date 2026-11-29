"""Recreate the historical hourly task from the hash-pinned source."""

import csv
from pathlib import Path

import numpy as np

from artifact_audit import DEV, check_hash, read, require
from role_data import array_digest, log_area, metadata_for, usage

MISSING = {"", "na", "nan"}


def verify_sources(config):
    checked = {}
    for key, item in config["official"].items():
        path = Path(item["path"])
        if "bytes" in item:
            require(path.stat().st_size == item["bytes"], f"Source size changed: {key}")
        checked[key] = check_hash(path, item["sha256"])
    for name in ("reviewed_policy", "reviewed_windows", "reviewed_features"):
        spec = config["window"][name]
        checked[name] = check_hash(spec["path"], spec["sha256"])
    return checked


def site_partition(config, partition, opened):
    require(partition == "validation" or (partition == "locked_test" and opened), "Locked partition needs a committed execution")
    expected = config["sites_dev"] if partition == "validation" else config["sealed_sites"]
    split = read(config["official"]["split"]["path"])
    all_buildings = {r["building_id"]: r for r in split["buildings"]}
    require(len(all_buildings) == len(split["buildings"]), "Duplicate split record")
    registered = sorted(r["site_id"] for r in split["sites"] if r["partition"] == partition)
    require(sorted(expected) == registered, "Official role site assignments differ")
    records = {bid: r for bid, r in all_buildings.items() if r["partition"] == partition}
    require(all(r["site_id"] in registered for r in records.values()) and records, "Unexpected building assignment")
    return records, registered, all_buildings.keys()


def read_projection(filename, records, all_buildings, year):
    start = np.datetime64("2016-01-01T00", "h")
    stop = np.datetime64("2018-01-01T00", "h")
    grid = np.arange(start, stop, np.timedelta64(1, "h"))
    timestamps = np.char.replace(grid.astype("datetime64[s]").astype(str), "T", " ")
    year_start = int((np.datetime64(f"{year}-01-01T00", "h") - start).astype(int))
    meter_yes = {b for b, row in records.items() if row["electricity_metadata"] == "Yes"}
    with Path(filename).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        require(header[0] == "timestamp" and len(set(header)) == len(header), "Unexpected raw time header or duplicates")
        require(set(header[1:]) <= all_buildings, "Source header has an unregistered meter")
        positions = {b: i for i, b in enumerate(header) if i and b in meter_yes}
        ids = sorted(positions)
        columns = [positions[b] for b in ids]
        values = np.full((len(grid), len(ids)), np.nan, dtype=np.float64)
        count = 0
        for i, row in enumerate(reader):
            require(i < len(grid) and len(row) == len(header) and row[0] == timestamps[i], "Electricity grid or CSV width differs")
            if i >= year_start:
                values[i, :] = [np.nan if row[c].strip().casefold() in MISSING else float(row[c]) for c in columns]
                count += 1
        require(count == len(grid) - year_start, "Incomplete electricity year")
    return grid, values, ids, sorted(meter_yes - positions.keys()), count


def origins(grid, series, year, width=168, horizon=24):
    start = np.datetime64(f"{year}-01-01T00", "h")
    stop = np.datetime64(f"{year + 1}-01-01T00", "h")
    indices = np.arange(len(grid))
    candidate = indices[(indices >= width - 1) & (indices + horizon < len(grid))
                        & (grid.astype("int64") % 24 == 0)
                        & (grid >= start + np.timedelta64(width - 1, "h"))
                        & (grid < stop - np.timedelta64(horizon, "h"))]
    bad = ~(np.isfinite(series) & (series >= 0))
    prefix = np.r_[0, np.cumsum(bad, dtype=np.int64)]
    complete = prefix[candidate + horizon + 1] == prefix[candidate - width + 1]
    return candidate, candidate[complete]


def assess(grid, series, year, config):
    _, complete = origins(grid, series, year)
    observed = series[grid.astype("datetime64[Y]") == np.datetime64(str(year), "Y")]
    finite = np.isfinite(observed)
    valid = finite & (observed >= 0)
    quality = {
        "finite_nonnegative_fraction": float(valid.mean()), "positive_fraction": float((finite & (observed > 0)).mean()),
        "std_nonnegative": float(observed[valid].std(ddof=0)) if valid.any() else 0.,
        "valid_daily_windows": len(complete),
    }
    rules = (
        (quality["finite_nonnegative_fraction"] >= config["minimum_finite_nonnegative_fraction"], "finite_nonnegative_fraction"),
        (quality["positive_fraction"] >= config["minimum_positive_fraction_of_all_year_slots"], "positive_fraction"),
        (quality["std_nonnegative"] > config["minimum_nonnegative_standard_deviation_exclusive"], "no_operating_variation"),
        (len(complete) >= config["minimum_complete_daily_windows"], "complete_daily_windows"),
    )
    return complete, quality, [key for match, key in rules if not match]


def clock_features(origin_s):
    future = origin_s[:, None] // 3600 + np.arange(1, 25)[None, :]
    daily = 2 * np.pi * (future % 24) / 24
    weekly = 2 * np.pi * ((future + 3 * 24) % 168) / 168
    hour = np.broadcast_to(np.arange(1, 25, dtype=np.float64)[None, :] / 24, future.shape)
    return np.stack((hour, np.sin(daily), np.cos(daily), np.sin(weekly), np.cos(weekly)), axis=-1).astype(np.float32)


def build_windows(config, partition, opened=False):
    records, sites, registered = site_partition(config, partition, opened)
    spec = config["window"]
    grid, all_values, ids, absent, read_hours = read_projection(
        config["official"]["electricity"]["path"], records, registered, spec["year"],
    )
    quality, x, y, building, site, oi = [], [], [], [], [], []
    for b in sorted(set(records) - set(ids)):
        quality.append({"building_id": b, "site_id": records[b]["site_id"], "eligible": False, "valid_daily_windows": 0,
                        "reasons": "missing_electricity_header" if b in absent else "electricity_metadata_not_yes"})
    for j, bid in enumerate(ids):
        series = all_values[:, j]
        keep, row, reasons = assess(grid, series, spec["year"], spec["eligibility"])
        location = records[bid]["site_id"]
        quality.append({"building_id": bid, "site_id": location, "eligible": not reasons, "reasons": "+".join(reasons), **row})
        if not reasons:
            x.append(series[keep[:, None] + np.arange(-167, 1)[None, :]].astype(np.float32))
            y.append(series[keep[:, None] + np.arange(1, 25)[None, :]].astype(np.float32))
            building.extend([bid] * len(keep))
            site.extend([location] * len(keep))
            oi.append(keep.astype(np.int32))
    require(x, "No eligible complete windows")
    history = np.concatenate(x)
    origin_index = np.concatenate(oi)
    origin_s = grid[origin_index].astype("datetime64[s]").astype(np.int64)
    part = {"X": history, "y": np.concatenate(y), "calendar": clock_features(origin_s),
            "scale": np.maximum(history.mean(axis=1, dtype=np.float64), 1.),
            "baseline": history.reshape(-1, 7, 24).mean(axis=1, dtype=np.float64),
            "building_id": np.asarray(building), "site_id": np.asarray(site), "origin_index": origin_index, "origin_s": origin_s}
    support = [
        {"site_id": s, "n_registered": sum(r["site_id"] == s for r in quality),
         "n_eligible": sum(r["site_id"] == s and r["eligible"] for r in quality),
         "n_origins": int((part["site_id"] == s).sum())}
        for s in sites
    ]
    read = {"partition": partition, "parsed_site_ids": sites, "parsed_buildings": len(ids),
            "year": spec["year"], "parsed_hours_per_building": read_hours, "numeric_fields": len(ids) * read_hours}
    return part, quality, support, read


def groups(part):
    names, first, inverse, counts = np.unique(part["building_id"], return_index=True, return_inverse=True, return_counts=True)
    sites = part["site_id"][first]
    require(np.all(part["site_id"] == sites[inverse]), "Inconsistent building site")
    return {"buildings": names, "sites": sites, "inverse": inverse, "counts": counts, "first": first}


def augment(config, part, indexed, spec):
    setup = metadata_for(config, indexed["buildings"])
    categories = {category: i for i, category in enumerate(spec["categories"])}
    static = np.zeros((len(setup), len(categories) + 2), dtype=np.float32)
    for j, b in enumerate(indexed["buildings"]):
        row = setup[b]
        area = log_area(row)
        if area is None:
            static[j, 1] = 1
        else:
            static[j, 0] = (area - spec["area_center"]) / spec["area_span"]
        if usage(row) in categories:
            static[j, 2 + categories[usage(row)]] = 1
    ctx = static[indexed["inverse"]]
    future = (part["origin_s"][:, None] + 3600 * np.arange(1, 25)[None, :]).astype("datetime64[s]")
    years = future.astype("datetime64[Y]")
    start = years.astype("datetime64[s]")
    end = (years + 1).astype("datetime64[s]")
    phase = 2 * np.pi * (future - start).astype(np.int64) / (end - start).astype(np.int64)
    annual = np.stack((np.sin(phase), np.cos(phase)), axis=-1).astype(np.float32)
    clock = np.concatenate((part["calendar"], annual, np.broadcast_to(ctx[:, None], (len(ctx), 24, ctx.shape[1]))), axis=-1)
    base_hash = array_digest(clock)
    condition = spec["conditioning"]
    scaled = ((np.log1p(part["scale"].astype(np.float64)) - condition["log_scale_center"])
              / condition["log_scale_span"]).astype(np.float32)
    part["calendar"] = np.concatenate((clock, np.broadcast_to(scaled[:, None, None], (len(scaled), 24, 1))), axis=-1)
    return {"base_feature_sha256": base_hash, "augmented_feature_sha256": array_digest(part["calendar"])}
