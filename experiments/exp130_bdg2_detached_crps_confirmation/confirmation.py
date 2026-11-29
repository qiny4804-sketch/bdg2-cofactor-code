"""Paired descriptive comparison of the frozen original and fresh seed blocks."""
from pathlib import Path

from aggregation import aggregate, compare, subset
from runtime import HERE, now, read, sha, write


def compare_seed_blocks(out, records, cfg):
    lock = read(out / "selection_commit.json")
    assert sha(out / "final_selection.json") == lock["selection_sha256"]
    provenance = read(HERE / "infrastructure_origin.json")["confirmation"]
    prior = Path(provenance["run"])
    for name, key in (
        ("source_manifest.json", "source_manifest_sha256"),
        ("output_manifest.json", "output_manifest_sha256"),
        ("evaluation_records.json", "evaluation_sha256"),
        ("selection_commit.json", "lock_sha256"),
    ):
        assert sha(prior / name) == provenance[key]
    manifest = read(prior / "output_manifest.json")["files"]
    assert manifest["evaluation_records.json"] == provenance["evaluation_sha256"]
    assert manifest["selection_commit.json"] == provenance["lock_sha256"]
    assert read(prior / "status.json")["state"] == "completed"

    role, budget = "external_development", cfg["training"]["max_updates"]
    methods = cfg["new_methods"]
    older = [r for r in read(prior / "evaluation_records.json") if r["method"] in methods and r["budget"] == budget]
    fresh = [r for r in records if r["method"] in methods and r["budget"] == budget]
    for rows, seeds in ((older, cfg["confirmation"]["past_seeds"]), (fresh, cfg["seeds"])):
        assert len(rows) == len(methods)*len(seeds)
        for method in methods:
            assert [r["seed"] for r in subset(rows, method, budget)] == seeds
    sums = {}
    for label, rows in (("exp129", older), ("exp130", fresh), ("combined_descriptive", older+fresh)):
        comparisons = {control: compare(rows, cfg["primary"], control, budget, role) for control in cfg["paired_controls"]}
        assert all(c["seed_paired"] for c in comparisons.values())
        sums[label] = dict(comparisons=comparisons,
                           forecasts={m: aggregate(rows, m, budget, role) for m in methods})
    result = dict(results=sums, scope="Equal model-seed means on the same exposed development sites",
                  prior_read_after_lock=True, selection_locked_at=lock["locked_at"], checked_at=now(),
                  source=provenance, final_test_loaded=False, combined_controls_advancement=False)
    write(out / "seed_confirmation.json", result)
    return result
