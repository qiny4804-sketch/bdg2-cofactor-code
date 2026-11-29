"""Verify the paper's frozen-prediction scoring from packaged data only."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
COFACTOR = ROOT / "cofactor"
sys.path.insert(0, str(COFACTOR / "code"))
from artifact_audit import check_hash, require
from data_and_metrics import FIELDS, materialize, metrics
from policy import replay, scores


PROVENANCE = {"exp142": "2021 transfer", "exp143": "2019–2020 replay", "exp144": "2018 replay"}
CONTEXT, FREDF, FIXED = "context_huber", "fredf_context", "fixed_clean"
SELECTOR, ORIGINAL = "weekly_selector", "weekly_selector_7day"
METRIC_FIELDS = {"rmse_kwh", "normalized_rmse", "mae_kwh", "valid_fraction", "positive_fraction"}
ATOL, RTOL = 1e-9, 1e-12


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def in_tree(root, relative):
    target = (root / relative).resolve()
    require(target.is_relative_to(root), f"Path outside package tree: {relative}")
    return target


def verify_manifest(root, entries):
    require(entries, f"Empty manifest: {root}")
    for rel, expected in entries.items():
        check_hash(in_tree(root, rel), expected)
    return len(entries)


def close(actual, expected, name):
    require(bool(np.isclose(actual, expected, atol=ATOL, rtol=RTOL)), f"{name}: {actual} != {expected}")
    return abs(actual - expected)


def compare_csv(path, rows):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        old = list(csv.DictReader(stream))
    require(len(rows) == len(old), f"{path}: {len(rows)} rows != {len(old)}")
    max_diff = 0.0
    for index, (want, got) in enumerate(zip(old, rows, strict=True), start=2):
        require(want.keys() == got.keys(), f"{path}:{index}: columns differ")
        for field, value in got.items():
            descriptor = f"{path.name}:{index} {field}"
            if field in METRIC_FIELDS and value != "":
                max_diff = max(max_diff, close(float(value), float(want[field]), descriptor))
            else:
                require(want[field] == ("" if value is None else str(value)), f"{descriptor}: differs")
    return {"rows": len(rows), "max_abs_difference": max_diff}


def bdg2(output):
    root = ROOT / "bdg2"
    inherited_entries = verify_manifest(root, read_json(root / "SHA256SUMS.json"))
    for phase in ("run", "verify"):
        command = [
            sys.executable, "-I", "-B", "code/pycharm_main.py",
            phase, "--archive", "frozen", "--results", str(output / "bdg2"),
        ]
        subprocess.run(command, cwd=root, check=True)
    archive = output / "bdg2"
    run, verify = tuple(next(archive.glob(pattern)) for pattern in ("run_*", "verify_*"))
    proof = read_json(verify / "verification.json")
    require(proof["passed"] and proof["paired_metric_rows"] == 1092 and proof["macro_score_checks"] == 48,
            "BDG2 reproduce/verify counts differ")
    matching = {}
    for name in ("paired_buildings", "building_means", "site_distributions", "seed_directions",
                 "concentration", "reaggregation"):
        recomputed = run / f"{name}.csv"
        old = root / "evidence" / recomputed.name
        with recomputed.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        with old.open(encoding="utf-8", newline="") as stream:
            historic_rows = list(csv.DictReader(stream))
        require(len(rows) == len(historic_rows), f"BDG2 {name} row count differs")
        difference = 0.0
        for old_row, new_row in zip(historic_rows, rows, strict=True):
            for key, value in new_row.items():
                try:
                    pair = float(old_row[key]), float(value)
                except ValueError:
                    require(old_row[key] == value, f"BDG2 {name}/{key}: differs")
                else:
                    difference = max(difference, close(*pair, f"BDG2 {name}/{key}"))
        matching[name] = {"rows": len(rows), "max_abs_difference": difference}
    print("BDG2: 1,092 paired metrics, 48 site/macro checks, 6 archived tables compared.", flush=True)
    return {"inherited_entries": inherited_entries, "independent_check": proof, "archived_tables": matching}


def admit(config, year, fit, fingerprints, midnight_only):
    data, quality = materialize({**config, "year": year}, fit)
    if midnight_only:
        take = data["issue"] == config["primary_issue"]
        data = {key: data[key][take] for key in FIELDS}
    require(set(fingerprints) >= set(FIELDS), f"Missing input fingerprints in {year}")
    for key in FIELDS:
        require(array_sha(data[key]) == fingerprints[key], f"Reconstructed {year} {key} digest differs")
    return data, quality


def check_run(exp, provenance):
    root = COFACTOR / exp
    meta = provenance["experiments"][exp]
    run_manifest = root / "run" / "output_manifest.json"
    check_hash(run_manifest, meta["run_manifest_sha256"])
    source_manifest = root / "source_manifest.json"
    check_hash(source_manifest, meta["source_manifest_sha256"])
    source, run = read_json(source_manifest), read_json(run_manifest)
    require(run["source_manifest_sha256"] == meta["source_manifest_sha256"], f"{exp}: source manifest mismatch")
    verify_manifest(root, {key: source["files"][key] for key in ("config.json", "PROTOCOL.md")})
    for path in (root / "run").rglob("*"):
        if path.is_file() and path.name not in {"output_manifest.json", "execution.json"}:
            check_hash(path, run["files"][path.relative_to(root / "run").as_posix()])
    verify = root / "verify"
    check_hash(verify / "output_manifest.json", meta["verify_manifest_sha256"])
    check_hash(verify / "verification.json", read_json(verify / "output_manifest.json")["files"]["verification.json"])
    receipt = read_json(verify / "verification.json")
    require(receipt["passed"], f"{exp}: archived verify did not pass")
    for directory in (root / "run", verify):
        status = read_json(directory / "execution.json")
        require(status["state"] == "completed" and status["exit_code"] == 0 and status["pycharm_hosted"],
                f"{exp}: archived PyCharm record differs")
    return root


def cofactor_2021(root, fit):
    config = read_json(root / "config.json")
    run = root / "run"
    data, quality = admit(config, config["year"], fit, read_json(run / "input_fingerprints.json"), False)
    quality_proof = compare_csv(run / "asset_admission.csv", quality)
    forecast = read_json(run / "forecast_manifest.json")
    require(len(forecast) == 19 and len({row["case_id"] for row in forecast}) == 19, "EXP142 projection count differs")
    case_scores, asset_scores, negatives = [], [], []
    for row in forecast:
        file = in_tree(run, row["file"])
        check_hash(file, row["sha256"])
        values = np.load(file, mmap_mode="r", allow_pickle=False)
        require(array_sha(values) == row["array_sha256"], f"{row['case_id']}: forecast digest differs")
        identity = {key: row[key] for key in ("case_id", "method", "seed")}
        scored, assets, counts = metrics(data, values, identity, independent=True)
        case_scores.extend(scored)
        asset_scores.extend(assets)
        negatives.extend(counts)
    proof = {
        "asset_admission": quality_proof,
        "case_metrics": compare_csv(run / "case_metrics.csv", case_scores),
        "asset_metrics": compare_csv(run / "asset_metrics.csv", asset_scores),
        "negative_outputs": compare_csv(run / "negative_outputs.csv", negatives),
    }
    saved = read_json(run / "summary.json")
    close(len(data["y"]), saved["total_origins"], "EXP142 origin count")
    issues = {}
    for historic in saved["issue_pairs"]:
        issue = historic["issue"]
        score = defaultdict(list)
        for row in case_scores:
            if row["issue"] == issue and row["mode"] == "original" and row["cohort"] == "full" and row["lead"] == "all":
                score[row["method"]].append(row["rmse_kwh"])
        rank = {method: float(np.mean(seeds)) for method, seeds in score.items()}
        paired = np.asarray(score[CONTEXT]) - np.asarray(score[FREDF])
        assets = defaultdict(list)
        for row in asset_scores:
            if row["issue"] == issue and row["method"] in (CONTEXT, FREDF):
                assets[row["asset"], row["method"]].append(row["rmse_kwh"])
        improved = sum(bool(np.mean(seeds) > np.mean(assets[asset, FREDF]))
                       for (asset, method), seeds in assets.items() if method == CONTEXT)
        change = 100.0 * (rank[CONTEXT] - rank[FREDF]) / rank[CONTEXT]
        close(rank[CONTEXT], historic["context"], f"EXP142 Context RMSE issue {issue}")
        close(rank[FREDF], historic["fredf"], f"EXP142 FreDF RMSE issue {issue}")
        close(change, historic["improvement_percent"], f"EXP142 pair change issue {issue}")
        require(improved == historic["improved_assets"] and np.sum(paired > 0) == historic["positive_seeds"],
                f"EXP142 paired direction counts differ for {issue}")
        issues[str(issue)] = {
            "context_rmse": rank[CONTEXT], "fredf_rmse": rank[FREDF], "fixedread_rmse": rank[FIXED],
            "fredf_gain_percent": change, "improved_assets": improved,
            "improved_seeds": int(np.sum(paired > 0)), "origins": historic["origins"],
            "assets": historic["assets"], "lowest_rmse_method": min(rank, key=rank.get),
        }
    print(f"COFACTOR 2021: {len(data['y']):,} windows, all 19 methods/seeds re-scored at four issue times.", flush=True)
    return {"origins": len(data["y"]), "forecast_cases": len(forecast), "issues": issues, "tables": proof}


def replay_year(run, config, year, fingerprints, fit, is_2018):
    data, quality = admit(config, year, fit, fingerprints["inputs"], True)
    with np.load(run / f"replay_{year}.npz", allow_pickle=False) as aligned:
        for field, original in (("observed", "y"), ("asset", "building"), ("origin", "origin"), ("scale", "scale")):
            require(np.array_equal(aligned[field], data[original]), f"{year}: {field} differs from official input")
        forecasts = {key: aligned[key] for key in config["methods"]}
        expected = {key: aligned[key] for key in forecasts.keys() | {SELECTOR}}
        if is_2018:
            expected[ORIGINAL] = aligned[ORIGINAL]
            data["cold"] = aligned["cold"]
    predicted, choices = replay(data, forecasts, config["policy"], independent=True)
    forecasts[SELECTOR] = predicted
    decisions = [{"year": year, **row} for row in choices]
    if is_2018:
        prior_policy = {**config["policy"], "fallback_method": config["policy"]["tie_priority_method"]}
        forecasts[ORIGINAL], prior_choices = replay(data, {key: forecasts[key] for key in config["methods"]},
                                                       prior_policy, independent=True)
        decisions = [{"year": year, "policy": method, **row}
                     for method, cohort in ((SELECTOR, choices), (ORIGINAL, prior_choices)) for row in cohort]
    require(set(forecasts) == set(fingerprints["evaluated_predictions"]), f"Forecast index differs in {year}")
    for key, values in forecasts.items():
        require(np.array_equal(values, expected[key]) and array_sha(values) == fingerprints["evaluated_predictions"][key],
                f"{year}: replayed forecast differs for {key}")
    methods, assets = scores(data, forecasts, independent=True)
    cold_origins = sum(row["scored_origins"] for row in choices if row["fallback"])
    head = {key: next(row for row in methods if row["method"] == key) for key in forecasts}
    info = {
        "assets": len(np.unique(data["building"])), "origins": len(data["y"]), "fallback_origins": cold_origins,
        "decisions": len(decisions), "fixed": head[FIXED], "weekly": head[SELECTOR],
        "weekly_excess_rmse_percent": 100.0 * (head[SELECTOR]["rmse_kwh"] / head[FIXED]["rmse_kwh"] - 1),
        "fixed_lowest_rmse_method": min(head, key=lambda method: head[method]["rmse_kwh"]),
    }
    if is_2018:
        policy = config["policy"]
        day = data["origin"] // 86400
        refresh = day - (day - policy["epoch_anchor_day"]) % policy["refresh_days"]
        keys = {(row["asset"], row["refresh_day"]) for row in choices if row["fallback"]}
        cold = np.asarray([(asset, week) in keys for asset, week in zip(data["building"], refresh, strict=True)])
        require(np.array_equal(cold, data["cold"]) and array_sha(cold) == fingerprints["inputs"]["cold"],
                "2018 cold-start mask differs")
        require(np.sum(cold) == cold_origins and np.array_equal(predicted[cold], forecasts[FIXED][cold])
                and np.array_equal(predicted[~cold], forecasts[ORIGINAL][~cold]), "2018 fallback isolation differs")
        warm_data = {key: data[key][~cold] for key in ("building", "y", "scale")}
        warm_forecasts = {key: forecasts[key][~cold] for key in (FIXED, SELECTOR, ORIGINAL)}
        warm_methods, warm_assets = scores(warm_data, warm_forecasts, independent=True)
        methods = [{**row, "cohort": "all"} for row in methods] + [{**row, "cohort": "mature"} for row in warm_methods]
        assets = [{**row, "cohort": "all"} for row in assets] + [{**row, "cohort": "mature"} for row in warm_assets]
        info.update({
            "legacy_weekly": head[ORIGINAL], "mature": {row["method"]: row for row in warm_methods},
            "weekly_improvement_from_fallback_percent":
                100.0 * (1 - head[SELECTOR]["rmse_kwh"] / head[ORIGINAL]["rmse_kwh"]),
        })
    row_groups = [[{"year": year, **r} for r in rows] for rows in (quality, methods, assets)]
    print(f"COFACTOR {year}: {len(data['y']):,} midnight windows and {len(decisions):,} weekly decisions.", flush=True)
    return (*row_groups, decisions), info


def cofactor_replay(root, fit, is_2018):
    config = read_json(root / "config.json")
    run = root / "run"
    fingerprints = read_json(run / "fingerprints.json")
    table_names = ("asset_admission", "method_metrics", "asset_metrics", "weekly_decisions")
    table_rows = {key: [] for key in table_names}
    results = {}
    for year in config["years"]:
        rows, result = replay_year(run, config, year, fingerprints[str(year)], fit, is_2018)
        results[str(year)] = result
        for target, items in zip(table_names, rows, strict=True):
            table_rows[target].extend(items)
    proof = {key: compare_csv(run / f"{key}.csv", records) for key, records in table_rows.items()}
    return {"years": results, "tables": proof}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the package")
    args = parser.parse_args()
    output = args.output.resolve()
    require(not output.is_relative_to(ROOT), "--output must be outside the package to preserve signed files")
    output.mkdir(parents=True, exist_ok=False)
    files = verify_manifest(ROOT, read_json(ROOT / "SHA256SUMS.json"))
    provenance = read_json(COFACTOR / "provenance.json")
    archive = in_tree(ROOT, provenance["official_data"]["path"])
    check_hash(archive, provenance["official_data"]["sha256"])
    with archive.open("rb") as stream:
        require(hashlib.file_digest(stream, "md5").hexdigest() == provenance["official_data"]["md5"], "COFACTOR MD5 differs")
    audit = COFACTOR / "source_comparability.json"
    check_hash(audit, provenance["fit_audit_sha256"])
    fit = read_json(audit)["fit_features"]
    for name in ("data_and_metrics.py", "policy.py"):
        owner = "exp144" if name == "policy.py" else "exp142"
        check_hash(COFACTOR / "code" / name, read_json(COFACTOR / owner / "source_manifest.json")["files"][name])
    checked = {exp: check_run(exp, provenance) for exp in PROVENANCE}
    proof = {"passed": True, "verified_at_utc": datetime.now(timezone.utc).isoformat(),
             "python": platform.python_version(), "numpy": np.__version__,
             "package_files_verified": files, "package_manifest_sha256": file_sha(ROOT / "SHA256SUMS.json"),
             "scope": "Verification of frozen predictions and archived causal decisions; no model fit or inference.",
             "bdg2_exp141": bdg2(output),
             "cofactor_exp142": cofactor_2021(checked["exp142"], fit),
             "cofactor_exp143": cofactor_replay(checked["exp143"], fit, False),
             "cofactor_exp144": cofactor_replay(checked["exp144"], fit, True)}
    (output / "verification.json").write_text(json.dumps(proof, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"PASS: {files} packaged file hashes and all scoped tables verified.", flush=True)


if __name__ == "__main__":
    main()
