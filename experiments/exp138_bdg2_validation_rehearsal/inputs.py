"""Read the versioned EXP134/135 tables admitted by this experiment."""

import csv
from pathlib import Path

import numpy as np

from artifact_audit import DEV, METRICS, ROOT, check_hash, inside, now, read, require, write

MONITOR = {"selection_lock.json", "monitor_per_case.csv", "monitor_per_site.csv"}
DEVELOPMENT = {
    "external_development_per_case.csv", "external_development_per_site.csv", "development_per_building.csv",
    "development_building_assignments.csv", "development_conditions.csv", "analysis_checks.json",
    "access_external_development.json",
    "figures/06_training_validation.png", "figures/06_training_validation.pdf",
    "figures/08_fixed_forecasts.png", "figures/08_fixed_forecasts.pdf",
}


class Archives:
    def __init__(self, config):
        self.runs = {}
        self.receipts = {}
        self.passed_monitor_lock = False
        for name, spec in config["parents"].items():
            delivery_path = inside(ROOT, spec["delivery"])
            self.receipts[name] = {"delivery_sha256": check_hash(delivery_path, spec["sha256"])}
            delivery = read(delivery_path)
            require(not delivery["final_test_loaded"], f"{name}: unsupported prior role history")
            for phase, key in (("run", spec["run_key"]), ("verify", "verify")):
                pinned = spec[phase]
                require(delivery["runs"][key] == pinned and pinned.get("exit_code", pinned.get("exitCode")) == 0,
                        f"{name} {phase}: prior run receipt mismatch")
                path = inside(ROOT, pinned["path"])
                check_hash(path / "output_manifest.json", pinned["output_manifest_sha256"])
                files = read(path / "output_manifest.json")["files"]
                self.runs[name, phase] = path, files
                self.receipts[name][f"{phase}_manifest_sha256"] = pinned["output_manifest_sha256"]
            verification = read(self.file(name, "verification.json", "verify"))
            require(verification["passed"] and not verification["final_test_loaded"], "Upstream verification is required")
        audit = config["parents"]["assignments"]["audit"]
        parent_audit = inside(ROOT, audit["path"])
        check_hash(parent_audit / "output_manifest.json", audit["output_manifest_sha256"])
        self.runs["assignments", "audit"] = parent_audit, read(parent_audit / "output_manifest.json")["files"]
        self.audit = read(self.file("assignments", "comparability.json", "audit"))
        require(self.audit["passed"] and not self.audit["development_prediction_or_targets_accessed"],
                "Fit-only threshold provenance is incomplete")
        self.receipts["thresholds"] = {
            "audit_manifest_sha256": audit["output_manifest_sha256"],
            "fit_only_cutoffs_kwh": self.audit["scale_cutoffs_kwh"],
        }

    def file(self, owner, name, phase="run"):
        if phase == "run":
            require(name in MONITOR or (name in DEVELOPMENT and self.passed_monitor_lock),
                    f"Archive role is unavailable: {name}")
        directory, manifest = self.runs[owner, phase]
        path = inside(directory, name)
        check_hash(path, manifest[name])
        self.receipts.setdefault("checked_files", {})[str(path)] = manifest[name]
        return path

    def open_development(self, directory, lock_sha, receipt=None):
        lock_path = directory / "composition_lock.json"
        check_hash(lock_path, lock_sha)
        lock = read(lock_path)
        require(lock["role"] == "monitor" and not lock["development_loaded"], "Invalid monitor lock")
        require(now() >= lock["locked_at"], "Invalid lock timestamp")
        self.passed_monitor_lock = True
        if receipt:
            write(receipt, {"role": DEV, "opened_at": now(), "selection_sha256": lock_sha,
                            "access_order": "frozen tables first, pinned cache only for the targeted window diagnostic",
                            "final_test_loaded": False})


def csv_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_case_matrix(lock, config):
    cases = lock["candidates"]
    keys = {f"{method['id']}_seed{seed}_budget{0 if method['kind'] == 'fixed' else 24000}"
            for method in config["methods"] for seed in method["seeds"]}
    require(len(cases) == len(keys) == 34 and {c["case_id"] for c in cases} == keys, "Historical matrix differs")
    for case in cases:
        require(case["monitor"] is not None and bool(case["weight"]) == (case["seed"] is not None),
                "Incomplete forecast or checkpoint identity")
    return cases


def close(actual, expected, config, context):
    tolerance = config["tolerance"]
    delta = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    require(np.allclose(actual, expected, rtol=tolerance["rtol"], atol=tolerance["atol"]), f"{context}: {delta:.6g}")
    return delta


def row_values(rows, coordinate, key_sets, cases, name):
    indices = [{key: i for i, key in enumerate(keys)} for keys in key_sets]
    values = np.full(tuple(len(keys) for keys in key_sets) + (len(METRICS),), np.nan, dtype=np.float64)
    sizes = {}
    for row in rows:
        coordinates = coordinate(row)
        index = tuple(lookup[key] for lookup, key in zip(indices, coordinates, strict=True))
        case = cases[row["case_id"]]
        require(row["method"] == case["method"] and row["seed"] == ("" if case["seed"] is None else str(case["seed"])),
                f"{name}: inconsistent case identity")
        pair = [float(row[key]) for key in METRICS]
        require(np.isnan(values[index]).all() and all(np.isfinite(x) and x >= 0 for x in pair),
                f"{name}: duplicate or invalid cell {coordinates}")
        values[index] = pair
        if "site_id" in row:
            key = coordinates[-1]
            support = (row["site_id"], int(row["n_origins"]), int(row.get("n_buildings", "1")))
            require(sizes.setdefault(key, support) == support, f"{name}: population differs by case")
    require(np.isfinite(values).all(), f"{name}: missing cells")
    return values, sizes


def site_inputs(archive, role, case_list, config):
    sites = config["monitor_sites"] if role == "monitor" else config["dev_sites"]
    require(not set(sites) & set(config["forbidden_sites"]), "Excluded site was declared")
    cases = {c["case_id"]: c for c in case_list}
    aggregate = csv_rows(archive.file("baseline", f"{role}_per_case.csv"))
    rows = csv_rows(archive.file("baseline", f"{role}_per_site.csv"))
    require({r["role"] for r in rows + aggregate} == {role}, "Unexpected role in archived site tables")
    horizons = config["reported_horizons"]
    values, support = row_values(rows, lambda r: (int(r["horizon"]), r["case_id"], r["site_id"]),
                                 (horizons, cases, sites), cases, role + " sites")
    totals, _ = row_values(aggregate, lambda r: (int(r["horizon"]), r["case_id"]),
                          (horizons, cases), cases, role + " aggregate")
    discrepancy = close(values.mean(axis=2), totals, config, f"{role} grand macro")
    for row in aggregate:
        require(int(row["n_sites"]) == len(support) and int(row["n_origins"]) == sum(s[1] for s in support.values())
                and int(row["n_buildings"]) == sum(s[2] for s in support.values()), "Site support sum differs")
    return {"sites": sites, "values": values, "support": support, "aggregate_rows": aggregate,
            "max_aggregate_difference": discrepancy}


def buildings(archive, case_list, dev, config):
    assignment = csv_rows(archive.file("assignments", "development_building_assignments.csv"))
    rows = csv_rows(archive.file("baseline", "development_per_building.csv"))
    require({row["role"] for row in rows} == {DEV}, "Undeclared building role")
    ids = [row["building_id"] for row in assignment]
    require(len(ids) == len(set(ids)) == 441 and ids == sorted(ids), "Invalid building order or population")
    cases = {c["case_id"]: c for c in case_list}
    values, population = row_values(rows, lambda r: (int(r["horizon"]), r["case_id"], r["building_id"]),
                                    (config["reported_horizons"], cases, ids), cases, "Development buildings")
    cutoffs = archive.audit["scale_cutoffs_kwh"]
    site_ids, labels = [], []
    support = []
    for row in assignment:
        bid, site = row["building_id"], row["site_id"]
        require(site in dev["sites"] and population[bid] == (site, int(row["origins"]), 1), "Different building population")
        scale = float(row["observed_history_scale_kwh"])
        require(np.isfinite(scale) and scale >= 1, "Invalid observed history scale")
        expected = config["groups"]["labels"][int(np.searchsorted(cutoffs, scale, side="left"))]
        require(row["scale_group"] == expected, f"Historical scale stratum mismatch for {bid}")
        site_ids.append(site)
        labels.append(expected)
        support.append(int(row["origins"]))
    site_ids = np.asarray(site_ids)
    by_site = []
    for site in dev["sites"]:
        keep = site_ids == site
        require(dev["support"][site] == (site, int(np.asarray(support)[keep].sum()), int(keep.sum())),
                "Building table differs from site support")
        by_site.append(values[:, :, keep, :].mean(axis=2))
    discrepancy = close(np.stack(by_site, axis=2), dev["values"], config, "Building-to-site macro")
    return {"ids": ids, "sites": site_ids, "groups": np.asarray(labels), "values": values,
            "max_site_difference": discrepancy, "origins": support}
