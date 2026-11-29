"""Access frozen EXP134 comparisons and append matching TiDE evaluations."""

import csv
import os
from time import perf_counter

import numpy as np
import torch

from artifact_audit import DEV, METRICS, ROOT, check_hash, digest, inside, read, require, table, write
from metrics import compare, group_for_verification, independent, macro, scores, seed_summary
from role_data import anchor_forecast
from selection_analysis import dual, leave_site_out, transfer
from subgroup_analysis import assignments, example_indices, summarize_conditions
from trainer import load_model, predict_model, predict_saved


def parent(config):
    anchor = config["parent_delivery"]
    receipt = inside(ROOT, anchor["path"])
    check_hash(receipt, anchor["sha256"])
    delivery = read(receipt)
    runs = {}
    for phase, expected in config["parent_runs"].items():
        require(expected == delivery["runs"][phase] and expected["exitCode"] == 0, f"EXP134 {phase} receipt differs")
        path = inside(ROOT, expected["path"])
        check_hash(path / "output_manifest.json", expected["output_manifest_sha256"])
        runs[phase] = (path, read(path / "output_manifest.json")["files"])
    verified = read(parent_file(runs["verify"], "verification.json"))
    require(verified["passed"] and not verified["final_test_loaded"], "EXP134 verification missing or incompatible")
    audit = read(parent_file(runs["audit"], "comparability.json"))
    require(audit["passed"] and not audit["development_prediction_or_targets_accessed"], "EXP134 audit incompatible")
    require(audit["scale_cutoffs_kwh"][0] < audit["scale_cutoffs_kwh"][1], "Missing historical cuts")
    for role, receipt_key in (("fit", "fit_receipt"), ("monitor", "monitor_receipt")):
        require(audit[receipt_key]["cache_sha256"] == config["inputs"]["caches"][role]["sha256"],
                f"EXP134 {role} cache identity differs")
    methods = {r["case_id"] for r in audit["cases"]}
    expected = {f"{m['id']}_seed{seed}_budget{config['training']['max_updates'] if m['kind'] != 'fixed' else 0}"
                for m in config["methods"] if m["run"] != "135" for seed in m["seeds"]}
    require(methods == expected, "EXP134 comparator identities differ")
    return runs["analysis"], audit


def parent_file(parent_run, name):
    directory, files = parent_run
    target = inside(directory, name)
    check_hash(target, files[name])
    return target


INT_FIELDS = {"seed", "horizon", "n_sites", "n_buildings", "n_origins", "step", "updates"}
FLOAT_FIELDS = {"dual_score", *METRICS, "train_monitor_score", "monitor_score"}


def archived_table(parent_run, name):
    with parent_file(parent_run, name).open(encoding="utf-8", newline="") as stream:
        rows = []
        for raw in csv.DictReader(stream):
            for column in INT_FIELDS & raw.keys():
                raw[column] = int(raw[column]) if raw[column] else None
            for column in FLOAT_FIELDS & raw.keys():
                raw[column] = float(raw[column]) if raw[column] else None
            if "interpretation_support" in raw:
                raw["interpretation_support"] = raw["interpretation_support"] == "True"
            rows.append(raw)
    return rows


def forecast_record(out, role, case, part, config):
    prediction = predict_saved(case["fit"], part, config)
    target = out / "predictions" / f"{role}_{case['case_id']}.npy"
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, prediction, allow_pickle=False)
    os.replace(temporary, target)
    first = {k: v[:1024] for k, v in part.items()}
    replay = predict_saved(case["fit"], first, config)
    require(np.array_equal(replay, prediction[:1024]), f"{role} checkpoint reload mismatch: {case['case_id']}")
    proof = {"path": target.relative_to(out).as_posix(), "sha256": digest(target), "reload_exact": True,
             "reload_origins": 1024, "weight_sha256": case["weight"][1]}
    return prediction, proof


def timed_inference(case, part, config):
    rules = config["inference"]
    model = load_model(case["fit"], config)
    inputs = {key: value[:rules["batch_size"]] for key, value in part.items()}
    def predict():
        scale = inputs["scale"].astype(np.float32, copy=False)
        calendar = torch.from_numpy(inputs["calendar"]).to("cuda")
        history = torch.from_numpy(inputs["X"] / scale[:, None]).to("cuda")
        with torch.inference_mode():
            residual = model(history, calendar).cpu().numpy()
        return anchor_forecast(inputs["baseline"]) + scale[:, None] * residual

    require(np.array_equal(predict(), predict_model(model, inputs, rules["batch_size"])), "Timed path differs from forecast")
    for _ in range(rules["warmups"]):
        predict()
    values = []
    for _ in range(rules["repeats"]):
        torch.cuda.synchronize()
        start = perf_counter()
        predict()
        torch.cuda.synchronize()
        values.append((perf_counter() - start) * 1000)
    q25, median, q75 = np.quantile(values, [.25, .5, .75])
    return {"method": "tide", "seed": case["seed"], "case_id": case["case_id"], "backend": "CUDA",
            "batch_origins": rules["batch_size"], "warmups": rules["warmups"], "repeats": rules["repeats"],
            "median_batch_ms": float(median), "q25_batch_ms": float(q25), "q75_batch_ms": float(q75), "all_batch_ms": values}


def role_results(out, role, part, grouped, cases, config, parent_run, audit, metadata=None):
    aggregate = archived_table(parent_run, f"{role}_per_case.csv")
    sites = archived_table(parent_run, f"{role}_per_site.csv")
    anchor = independent(part, anchor_forecast(part["baseline"]), group_for_verification(part))
    prepared = group_for_verification(part)
    is_dev = role == DEV
    proof, efficiencies, traces = [], [], []
    if is_dev:
        condition_rows = archived_table(parent_run, "development_conditions.csv")
        building_rows = archived_table(parent_run, "development_per_building.csv")
        examples = read(parent_file(parent_run, "representative_forecasts.json"))
        _, group_labels, levels = assignments(part, grouped, metadata, audit["scale_cutoffs_kwh"], config,
                                               audit["fit_building_usage"])
        selected = example_indices(part, grouped, config)
        for site, idx in selected.items():
            sample = examples[site]
            require(sample["origin_s"] == int(part["origin_s"][idx]) and sample["building_id"] == part["building_id"][idx]
                    and np.array_equal(sample["observed_kwh"], part["y"][idx]), "Previously frozen forecast example differs")
    for case in cases:
        pred, receipt = forecast_record(out, role, case, part, config)
        common = {"role": role, "method": "tide", "seed": case["seed"], "case_id": case["case_id"],
                  "source_experiment": "135"}
        computed = scores(pred, part, grouped, config["horizons"])
        for horizon, by_building in computed.items():
            metrics, by_site = macro(by_building, grouped["sites"])
            if horizon == 24:
                error = compare(metrics, independent(part, pred, prepared), config)
            aggregate.append({**common, "horizon": horizon, "n_sites": len(by_site), "n_buildings": len(grouped["buildings"]),
                              "n_origins": len(pred), **metrics, "dual_score": dual(metrics, anchor) if horizon == 24 else None})
            for site, values in by_site.items():
                mask = grouped["sites"] == site
                sites.append({**common, "horizon": horizon, "site_id": site, "n_buildings": int(mask.sum()),
                              "n_origins": int(grouped["counts"][mask].sum()), **values})
            if is_dev:
                for i, building in enumerate(grouped["buildings"]):
                    building_rows.append({**common, "horizon": horizon, "site_id": grouped["sites"][i], "building_id": building,
                                          "n_origins": int(grouped["counts"][i]), **{k: v[i] for k, v in by_building.items()}})
        proof.append({**common, **receipt, "independent_abs_max": error})
        if is_dev:
            condition_rows.extend(summarize_conditions(computed[24], grouped, group_labels, levels, config, common))
            for site, idx in selected.items():
                examples[site]["predictions"].setdefault("tide", []).append({"seed": case["seed"], "kwh": pred[idx].tolist()})
        else:
            efficiencies.append(timed_inference(case, part, config))
            traces.extend({**common, **row} for row in case["fit"]["trace"])
    table(out / f"{role}_per_case.csv", aggregate)
    table(out / f"{role}_per_site.csv", sites)
    table(out / f"{role}_summary.csv", seed_summary(aggregate, ("role", "method", "horizon")))
    result = {"aggregate": [r for r in aggregate if r["horizon"] == 24],
              "sites": [r for r in sites if r["horizon"] == 24], "prediction_proofs": proof}
    if is_dev:
        table(out / "development_conditions.csv", condition_rows)
        table(out / "development_per_building.csv", building_rows)
        write(out / "representative_forecasts.json", examples)
        result.update(conditions=condition_rows, predictions=examples)
    else:
        historical = read(parent_file(parent_run, "inference.json"))
        write(out / "inference.json", {**historical, "cases": historical["cases"] + efficiencies,
                                       "historical_timers_from": "EXP134", "tide_timers_from": "EXP135 on matched device and input batch"})
        trajectories = archived_table(parent_run, "training_trajectories.csv") + traces
        table(out / "training_trajectories.csv", trajectories)
        result.update(trajectories=trajectories, efficiency=historical["cases"] + efficiencies)
    return result


def paired(development, monitor):
    result = []
    for block in (monitor, development):
        for level in ("aggregate", "sites"):
            rows = block[level]
            existing = {(r["method"], r["seed"], r.get("site_id")): r for r in rows}
            for row in rows:
                if row["method"] != "tide":
                    continue
                for reference in ("context_huber", "fredf_context"):
                    baseline = existing[reference, row["seed"], row.get("site_id")]
                    result.append({"role": row["role"], "level": level, "reference": reference, "seed": row["seed"],
                                   "site_id": row.get("site_id"),
                                   **{f"{key}_difference": row[key] - baseline[key] for key in METRICS}})
    return result


def comparison_summary(out, locked, monitor, development):
    pair = paired(development, monitor)
    moves, site_cost = transfer(locked, development["aggregate"], development["sites"])
    leave_one_out = leave_site_out(development["sites"])
    table(out / "paired_tide_context.csv", pair)
    table(out / "selection_transfer.csv", moves)
    table(out / "selection_by_site.csv", site_cost)
    table(out / "leave_one_development_site_out.csv", leave_one_out)
    means = {r["method"]: r for r in seed_summary(development["aggregate"], ("method",))}
    effects = {m: {key: 100 * (means["tide"][key] / means[m][key] - 1) for key in METRICS}
               for m in ("context_huber", "fredf_context", "ridge_balanced", "lstm_huber")}
    return {"development": means, "tide_pct_vs": effects, "paired": pair, "transfer": moves,
            "leave_site_out_winners": [row for row in leave_one_out if row["rank"] == 1],
            "choices": locked["choices"]}
