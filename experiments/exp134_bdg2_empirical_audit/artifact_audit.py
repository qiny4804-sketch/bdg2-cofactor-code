"""Admission of immutable historical artifacts to the three allowed roles."""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV = "external_development"
ROLES = ("fit", "monitor", DEV)
METRICS = ("kwh_rmse", "normalized_rmse")


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_hash(path, expected):
    actual = digest(path)
    require(actual == expected, f"SHA-256 mismatch: {path}")
    return actual


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def table(path, rows):
    require(bool(rows), f"Empty table: {path}")
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def inside(parent, name):
    path = (parent / name).resolve()
    require(path.is_relative_to(parent.resolve()), f"Outside declared artifact root: {path}")
    return path


def source_check():
    manifest = read(HERE / "source_manifest.json")
    for name, expected in manifest["files"].items():
        check_hash(inside(HERE, name), expected)
    config = read(HERE / "config.json")
    for entry in config["copied_sources"]:
        check_hash(inside(ROOT, entry["source"]), entry["sha256"])
        check_hash(inside(HERE, entry["file"]), entry["sha256"])
    return config


def verify_official(config):
    """Only the released file hashes are read here. No raw load readings are parsed."""
    inputs = config["inputs"]
    pinned = {
        name: (Path(inputs[name]["path"]), inputs[name]["sha256"])
        for name in ("official_electricity", "metadata", "site_split")
    }
    pinned["cache_receipt"] = (
        Path(inputs["cache_parent"]) / "output_manifest.json",
        inputs["parent_manifest_sha256"],
    )
    receipts = {}
    for name, (path, expected) in pinned.items():
        size = path.stat().st_size
        require(size == inputs.get(name, {}).get("bytes", size), f"File size mismatch: {path}")
        receipts[name] = {"path": str(path), "sha256": check_hash(path, expected), "bytes": size}
    return receipts


def artifact(run, name):
    return check_hash(inside(run["path"], name), run["files"][name])


def record(run, name):
    artifact(run, name)
    return read(run["path"] / name)


def history(config):
    runs, rows = {}, []
    contract_names = (
        "legacy_metrics.py", "metrics.py", "data.py", "conditioning.py",
        "conditioning_spec.json", "input_manifest.json",
    )
    contracts = None
    for number, spec in config["historical_runs"].items():
        path = inside(ROOT, spec["path"])
        check_hash(path / "source_manifest.json", spec["source_sha256"])
        check_hash(path / "output_manifest.json", spec["output_sha256"])
        source = read(path / "source_manifest.json")["files"]
        for name, expected in source.items():
            check_hash(inside(path / "source", name), expected)
        identity = {name: source[name] for name in contract_names}
        if contracts is not None:
            require(identity == contracts, f"EXP{number}: preprocessing or metrics differ")
        contracts = identity
        run = {"path": path, "files": read(path / "output_manifest.json")["files"]}
        runs[number] = run
        status = record(run, "status.json")
        audit = record(run, "audit.json")
        exposure = record(run, "exposure_audit.json")
        execution = record(run, "execution.json")
        contract = record(run, "role_contract.json")
        lock = record(run, "selection_commit.json")
        require(status["state"] == "completed" and audit["passed"] and exposure["passed"],
                f"EXP{number}: historical audit has not passed")
        require(execution["pycharm_hosted"], f"EXP{number}: IDE run receipt missing")
        require(not any((lock["development_evaluation_loaded"], lock["final_test_loaded"],
                         contract["final_test_loaded"])), f"EXP{number}: role lock failure")
        require(contract["monitor_not_an_independent_holdout_score"], "Wrong monitor role")
        require("geometric mean" in lock["selection_role"], "Historical selection recipe changed")
        require(lock["selection_sha256"] == artifact(run, "final_selection.json"),
                f"EXP{number}: weight selection manifest mismatch")
        accesses = {}
        for role in ROLES:
            expected = config["inputs"]["caches"][role]
            receipt = record(run, f"access_{role}.json")
            augmented = record(run, f"augmented_{role}.json")
            require(receipt["cache_sha256"] == expected["sha256"]
                    and receipt["feature_sha256"] == expected["feature_sha256"]
                    and augmented["feature_sha256"] == expected["augmented_sha256"]
                    and receipt["origins"] == expected["n_origins"] and not receipt["final_test_loaded"],
                    f"EXP{number} {role}: different cache or feature recipe")
            accesses[role] = receipt
        require(datetime.fromisoformat(accesses[DEV]["loaded_at"]) > datetime.fromisoformat(lock["locked_at"]),
                f"EXP{number}: development access preceded the historical lock")
        protocol = read(path / "source/protocol.json")
        training = protocol["training"]
        keys = ("max_updates", "batch_size", "learning_rate", "minimum_learning_rate", "weight_decay",
                "gradient_clip", "cosine_total_updates", "validation_every", "extra_validation_steps",
                "monitor_per_building", "huber_delta", "raw_loss_weight", "raw_unit_scale_kwh",
                "log_scale_center", "log_scale_span", "prediction_batch_size")
        recipe = {key: training[key] for key in keys}
        if rows:
            require(recipe == rows[0]["training"], f"EXP{number}: common training budget or schedule differs")
        rows.append({
            "experiment": f"EXP{number}", "path": str(path), "source_files": len(source),
            "output_manifest_entries": len(run["files"]), "source_sha256": spec["source_sha256"],
            "output_sha256": spec["output_sha256"], "common_contracts": identity,
            "selection_locked_at": lock["locked_at"], "historical_dev_access_at": accesses[DEV]["loaded_at"],
            "scope": config["historical_scope"][number], "training": recipe, "source_status": status["state"],
        })
        # Recovery progress omits inherited runs. The committed selection includes the complete matrix.
        run["monitor_index"] = {r["case_id"]: r for r in read(path / "final_selection.json")}
    return runs, rows


def case_id(method, seed, budget):
    return f"{method}_seed{seed}_budget{budget}"


def fitted_path(run, path, expected=None):
    path = Path(path).resolve()
    require(path.is_relative_to(run["path"]), f"Unexpected owner of {path}")
    pinned = artifact(run, path.relative_to(run["path"]).as_posix())
    if expected is not None:
        require(pinned == expected, f"Record and manifest disagree: {path}")
    return str(path), pinned


def admitted_cases(config, runs):
    cases = []
    for method in config["methods"]:
        owner = method["run"]
        run = runs[owner]
        for seed in method["seeds"]:
            budget = config["budget"] if method["kind"] != "fixed" else 0
            key = case_id(method["id"], seed, budget)
            row = run["monitor_index"][key]
            require(row["kind"] == method["kind"] and not row.get("inherited"), key)
            fit = row["fit"]
            require(not fit["prediction_clipping"], f"{key}: clipping differs")
            weight = trace = None
            if row["weight_path"]:
                weight = fitted_path(run, row["weight_path"], row["weight_sha256"])
                require(fit["anchor"] == "seven_day_mean" and fit["reload_prediction_exact"], key)
                require(row["budget_sampled_exposures"] == budget * config["batch_size"], key)
            if row["kind"] == "neural":
                require(fit["updates_completed"] == budget and fit["training_exposures"] == budget * config["batch_size"], key)
                require(row["selected_step"] <= budget and row["selection"]["checkpoint_sha256"] == weight[1], key)
                trace = fitted_path(run, fit["trace_path"])
            monitor = fitted_path(run, row["monitor_prediction_path"], row["monitor_prediction_sha256"])
            mirror_ids = ("129", "130", "133") if owner == "124" and method["id"] != "context_huber" else ("133",)
            for number in mirror_ids:
                mirror = runs[number]["monitor_index"][key]
                for field in ("case_id", "selected_step", "selected_lambda", "weight_sha256",
                              "monitor_prediction_sha256", "selection_score", "budget_sampled_exposures"):
                    require(mirror[field] == row[field], f"EXP{number} {key}: mirror mismatch in {field}")
            cases.append({
                "case_id": key, "method": method["id"], "label": method["label"], "kind": method["kind"],
                "seed": seed, "source_exp": owner, "mirrors": mirror_ids,
                "budget": budget, "selected_step": row["selected_step"], "selected_lambda": row["selected_lambda"],
                "sampled_exposures": row["budget_sampled_exposures"],
                "distinct_ridge_windows": fit.get("unique_training_examples"),
                "parameters": fit["parameter_count"], "history_fit_seconds": fit["fit_seconds"],
                "objective": fit.get("objective") or ("Ridge" if row["kind"] == "ridge" else "Fixed rule"),
                "weight": weight, "trace": trace, "monitor": monitor, "historical_dual": row["selection_score"],
                "exposure_sha256": fit.get("exposure_sha256"),
            })
    pair = {c["seed"]: c for c in cases if c["method"] == "context_huber"}
    for case in (c for c in cases if c["method"] == "fredf_context"):
        control = pair[case["seed"]]
        for field in ("budget", "sampled_exposures", "exposure_sha256", "parameters"):
            require(control[field] == case[field], f"Same-backbone contrast differs in {field}")
    return cases


def development_index(runs, directory, lock_sha):
    check_hash(directory / "selection_lock.json", lock_sha)
    lock = read(directory / "selection_lock.json")
    require(lock["role"] == "monitor" and not lock["development_accessed"], "Invalid new selection lock")
    # Only canonical owners are used for development predictions.
    return {owner: {row["case_id"]: row for row in record(runs[owner], "evaluation_records.json")}
            for owner in ("124", "130")}


def development_prediction(runs, index, case):
    owner = case["source_exp"]
    row = index[owner][case["case_id"]]
    spec = row["evaluation_predictions"][DEV]
    expected_weight = case["weight"][1] if case["weight"] else None
    require(row["weight_sha256"] == expected_weight and row["selected_step"] == case["selected_step"],
            f"Historical development used different weights: {case['case_id']}")
    return fitted_path(runs[owner], spec["path"], spec["sha256"]), row[DEV]
