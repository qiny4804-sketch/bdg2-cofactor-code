"""Training-only independent replay of exported building weight formulas."""
from pathlib import Path

import numpy as np

from runtime import read, sha, write


def run_diagnostics(fits, cfg, out):
    options = cfg["building_risk"]
    epsilon = options["epsilon"]
    lower, upper = options["relative_cap"]
    rows = []
    signature = None
    reference_seen = {}
    for fit in fits:
        if fit["method"] not in cfg["new_methods"]:
            continue
        spec = fit["building_risk_profile"]
        path = Path(spec["path"])
        assert sha(path) == spec["sha256"] and spec["step"] == cfg["training"]["max_updates"]
        profile = read(path)
        assert profile["scope"] == "fit only"
        assert profile["adaptive"] == (fit["method"] == cfg["primary"])
        if signature is None:
            signature = profile["group_signature"]
        assert profile["group_signature"] == signature
        groups = profile["rows"]
        mass = np.asarray([x["sampling_mass"] for x in groups])[:, None]
        initial, last = [np.asarray([x[key] for x in groups]) for key in ("initial_risk", "terminal_risk")]
        actual_initial, actual_last = [np.asarray([x[key] for x in groups])
                                       for key in ("initial_weights", "terminal_weights")]
        assert np.all(np.isfinite(initial)) and np.all(np.isfinite(last))
        assert (initial >= 0).all() and (last >= 0).all()
        inv0 = 1. / np.sqrt(initial + epsilon**2)
        center = np.sum(mass * inv0, axis=0)
        for estimated, actual in ((initial, actual_initial), (last, actual_last)):
            capped = np.clip(1. / (center * np.sqrt(estimated + epsilon**2)), lower, upper)
            reconstructed = capped / np.sum(mass * capped, axis=0)
            assert np.allclose(reconstructed, actual, rtol=2e-6, atol=2e-7)
            assert np.allclose(np.sum(actual*mass, axis=0), 1., atol=2e-6)
            assert np.all(actual.max(0)/actual.min(0) <= upper/lower+2e-6)
        seen = tuple(x["sampled_exposures"] for x in groups)
        assert sum(seen) == fit["training_exposures"]
        assert reference_seen.setdefault(fit["seed"], seen) == seen
        time_series = []
        for trace in fit["trace"]:
            state = trace["building_risk"]
            assert state["exposures"] == trace["step"] * cfg["training"]["batch_size"]
            assert np.allclose(state["expected_weights"], 1., atol=2e-6)
            time_series.append(dict(step=trace["step"], **state))
        if profile["adaptive"]:
            assert not np.array_equal(initial, last)
        else:
            assert np.array_equal(initial, last) and np.array_equal(actual_initial, actual_last)
        rows.append(dict(method=fit["method"], seed=fit["seed"], adaptive=profile["adaptive"],
                         building_count=len(groups), seen_buildings=sum(v>0 for v in seen),
                         sample_exposures=sum(seen), terminal_monitor_selected_step=fit["selected_step"],
                         terminal_summary=profile["terminal_summary"], trace=time_series, profile=spec))
    assert len(rows) == len(cfg["seeds"])*len(cfg["new_methods"])
    write(out/"building_risk_diagnostics.json", dict(passed=True, role="fit", rows=rows,
         group_signature=signature, independent_float64_weight_reconstruction=True,
         exact_per_building_exposures_between_paired_methods=True, final_test_loaded=False,
         units=["normalized", "rescaled_kwh"], optimizer_terminal_step=cfg["training"]["max_updates"]))
