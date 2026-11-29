"""Replay a fixed case matrix and summarize exploratory development results."""

import logging
from statistics import mean
from time import perf_counter

import numpy as np

from artifact_audit import DEV, METRICS, development_index, development_prediction, digest, now, read, require, table, write
from inference import environment, reload_check, restore, time_inference
from metrics import compare, group_for_verification, independent, macro, scores, seed_summary, verify_tables
from role_data import add_features, anchor_forecast, load_role, role_isolation
from selection_analysis import build_lock, dual, leave_site_out, transfer
from subgroup_analysis import assignments, example_indices, summarize_conditions

LOG = logging.getLogger("exp134")


def forecast_array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def analyze_role(role, part, groups, audit, runs, config, out, index=None, metadata=None):
    horizons = config["horizons"]
    anchor = macro(scores(anchor_forecast(part["baseline"]), part, groups, [24])[24], groups["sites"])[0]
    aggregation, per_site, per_building, conditions = [], [], [], []
    reloads, consistency, timing, trajectories = [], [], [], []
    prepared = group_for_verification(part)
    context_features = len(audit["fit_features"]["categories"]) + 3
    chosen_examples = {}
    conditions_spec = None
    if role == DEV:
        scales, group_labels, levels = assignments(
            part, groups, metadata, audit["scale_cutoffs_kwh"], config, audit["fit_building_usage"],
        )
        conditions_spec = group_labels, levels
        site_examples = example_indices(part, groups, config)
        for site, i in site_examples.items():
            chosen_examples[site] = {
                "origin_s": int(part["origin_s"][i]), "building_id": str(part["building_id"][i]),
                "observed_kwh": part["y"][i].tolist(), "predictions": {},
            }
        table(out / "development_building_assignments.csv", [
            {"building_id": building, "site_id": groups["sites"][i], "origins": groups["counts"][i],
             "observed_history_scale_kwh": scales[i], "scale_group": group_labels["history_scale"][i],
             "building_use": group_labels["building_use"][i]}
            for i, building in enumerate(groups["buildings"])
        ])
    for case in audit["cases"]:
        case_id = case["case_id"]
        LOG.info("Recomputing %s %s", role, case_id)
        run = runs[case["source_exp"]]
        if role == DEV:
            spec, recorded = development_prediction(runs, index, case)
        else:
            spec = case["monitor"]
            recorded = run["monitor_index"][case_id]["monitor_full"]
        prediction = forecast_array(spec[0])
        computed = scores(prediction, part, groups, horizons)
        checked, delta = verify_tables(groups, computed, recorded, config)
        values24, _ = macro(computed[24], groups["sites"])
        independent_delta = compare(values24, independent(part, prediction, prepared), config)
        dual_value = dual(values24, anchor)
        if role == "monitor":
            require(abs(dual_value - case["historical_dual"]) <= 1e-11, f"Historical dual differs: {case_id}")
        common = {"role": role, "case_id": case_id, "method": case["method"], "seed": case["seed"],
                  "source_experiment": case["source_exp"]}
        consistency.append({**common, "path": spec[0], "sha256": spec[1], "historical_groups_checked": checked,
                            "historical_max_abs": delta, "independent_full_max_abs": independent_delta})
        model = restore(case, context_features)
        reloads.append({**common, **reload_check(case, model, part, prediction, config)})
        if role == "monitor":
            timing.append({**common, **time_inference(case, model, part, config)})
            if case["trace"]:
                trajectories.extend({**common, **row} for row in read(case["trace"][0]))
        del model
        for h, building_values in computed.items():
            summary, site_values = macro(building_values, groups["sites"])
            aggregation.append({
                **common, "horizon": h, "n_sites": len(site_values), "n_buildings": len(groups["buildings"]),
                "n_origins": len(part["y"]), **summary, "dual_score": dual_value if h == 24 else None,
            })
            for site, metrics in site_values.items():
                use = groups["sites"] == site
                per_site.append({**common, "horizon": h, "site_id": site, "n_buildings": int(use.sum()),
                                 "n_origins": int(groups["counts"][use].sum()), **metrics})
            if role == DEV:
                per_building.extend(
                    {**common, "horizon": h, "site_id": groups["sites"][i], "building_id": building,
                     "n_origins": groups["counts"][i], **{key: vector[i] for key, vector in building_values.items()}}
                    for i, building in enumerate(groups["buildings"])
                )
        if role == DEV:
            group_labels, levels = conditions_spec
            conditions.extend(summarize_conditions(computed[24], groups, group_labels, levels, config, common))
            if case["method"] in config["examples"]["methods"]:
                for site, i in site_examples.items():
                    method_predictions = chosen_examples[site]["predictions"].setdefault(case["method"], [])
                    method_predictions.append({"seed": case["seed"], "kwh": prediction[i].tolist()})
        del prediction
    table(out / f"{role}_per_case.csv", aggregation)
    table(out / f"{role}_per_site.csv", per_site)
    table(out / f"{role}_summary.csv", seed_summary(aggregation, ("role", "method", "horizon")))
    if role == DEV:
        table(out / "development_per_building.csv", per_building)
        table(out / "development_conditions.csv", conditions)
        write(out / "representative_forecasts.json", chosen_examples)
    return {
        "aggregate": [r for r in aggregation if r["horizon"] == 24],
        "sites": [r for r in per_site if r["horizon"] == 24],
        "conditions": conditions, "predictions": chosen_examples,
        "consistency": consistency, "reloads": reloads, "efficiency": timing, "trajectories": trajectories,
    }


def train_pair(development, monitor):
    output = []
    for block in (monitor, development):
        for keys, rows in (("aggregate", block["aggregate"]), ("sites", block["sites"])):
            control = {(r["seed"], r.get("site_id")): r for r in rows if r["method"] == "context_huber"}
            for row in rows:
                if row["method"] != "fredf_context":
                    continue
                baseline = control[(row["seed"], row.get("site_id"))]
                output.append({
                    "role": row["role"], "level": keys, "seed": row["seed"], "site_id": row.get("site_id"),
                    **{f"{key}_fredf_minus_context": row[key] - baseline[key] for key in METRICS},
                })
    return output


def run_analysis(config, audit, runs, out, audit_sha, source_sha):
    from plotting import draw_all
    from research_report import render_report

    start = perf_counter()
    runtime = environment()
    monitor, groups, receipt = load_role(config, "monitor")
    add_features(config, "monitor", monitor, groups, audit["fit_features"])
    role_isolation(audit["fit_receipt"], receipt)
    write(out / "access_monitor.json", receipt)
    monitored = analyze_role("monitor", monitor, groups, audit, runs, config, out)
    del monitor
    lock = build_lock(monitored["aggregate"], audit["cases"], config, audit_sha, source_sha)
    write(out / "selection_lock.json", lock)
    lock_sha = digest(out / "selection_lock.json")
    LOG.info("Monitor choice locked %s (%s)", lock["choices"], lock_sha)
    monitoring_seconds = perf_counter() - start
    dev, groups, receipt = load_role(config, DEV, (out, lock_sha))
    record_lock = {"selection_lock_sha256": lock_sha, **receipt}
    write(out / "access_external_development.json", record_lock)
    role_isolation(audit["fit_receipt"], audit["monitor_receipt"], receipt)
    require(not set(groups["buildings"]).intersection(audit["fit_receipt"]["building_ids"]),
            "Development buildings overlap fitting buildings")
    metadata = add_features(config, DEV, dev, groups, audit["fit_features"])
    index = development_index(runs, out, lock_sha)
    developed = analyze_role(DEV, dev, groups, audit, runs, config, out, index=index, metadata=metadata)
    del dev
    transfer_rows, transfer_sites = transfer(lock, developed["aggregate"], developed["sites"])
    leave = leave_site_out(developed["sites"])
    paired = train_pair(developed, monitored)
    table(out / "selection_transfer.csv", transfer_rows)
    table(out / "selection_by_site.csv", transfer_sites)
    table(out / "leave_one_development_site_out.csv", leave)
    table(out / "paired_context_fredf.csv", paired)
    table(out / "training_trajectories.csv", monitored["trajectories"])
    write(out / "inference.json", {"runtime": runtime, "scope": config["inference"]["scope"],
                                   "cases": monitored["efficiency"]})
    table(out / "inference.csv", [{k: v for k, v in row.items() if k != "all_batch_ms"} for row in monitored["efficiency"]])
    consistency = monitored["consistency"] + developed["consistency"]
    reloads = monitored["reloads"] + developed["reloads"]
    verification = {"recomputed_cases": len(consistency), "archived_groups": sum(r["historical_groups_checked"] for r in consistency),
                    "archived_max_abs": max(r["historical_max_abs"] for r in consistency),
                    "independent_full_max_abs": max(r["independent_full_max_abs"] for r in consistency),
                    "reload_cases": len(reloads), "bit_exact_reload_cases": sum(r["exact"] for r in reloads),
                    "reload_max_abs_kwh": max(r["max_abs_kwh"] for r in reloads)}
    write(out / "analysis_checks.json", {**verification, "consistency": consistency, "reloads": reloads})
    development_seconds = perf_counter() - start - monitoring_seconds
    tick = perf_counter()
    figures = draw_all(config, out, monitored, developed, transfer_rows)
    render_report(config, audit, out, monitored, developed, lock, transfer_rows, leave, paired, figures, verification)
    delivery_seconds = perf_counter() - tick
    summary = {
        "completed_at": now(), "methods": len(config["methods"]), "cases": len(audit["cases"]),
        "selection": lock["choices"], "selection_lock_sha256": lock_sha,
        "development_seed_mean": seed_summary(developed["aggregate"], ("method",)),
        "leave_site_out_winners": [row for row in leave if row["rank"] == 1],
        "transfer": transfer_rows, "figure_count": len(figures), "verify_scope": verification,
        "timing_seconds": {"monitor_replay_and_selection": monitoring_seconds,
                           "development_replay_and_tables": development_seconds, "plots_and_report": delivery_seconds,
                           "total": perf_counter() - start},
        "new_optimizer_updates": 0, "new_ridge_fits": 0, "final_test_loaded": False,
    }
    write(out / "summary.json", summary)
    return summary
