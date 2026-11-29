"""Run, resume, or independently verify the fixed BDG2 TiDE comparison."""

import argparse
import csv
import hashlib
import logging
import os
import shutil
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from time import perf_counter
from traceback import print_exc

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from artifact_audit import DEV, HERE, METRICS, ROOT, check_hash, digest, inside, now, read, require, source_check, verify_official, write
from comparison import archived_table, comparison_summary, parent, role_results
from metrics import compare, group_for_verification, independent
from models import Forecast, configure
from role_data import add_features, anchor_forecast, load_role, role_isolation
from selection import prefix_choice
from selection_analysis import build_lock, dual, ordered_scores
from trainer import fit_neural, predict_saved, training_stream

RESULTS = HERE / "results"


class Tee:
    def __init__(self, console, archive):
        self.console = console
        self.archive = archive

    def write(self, text):
        self.console.write(text)
        self.archive.write(text)
        return len(text)

    def flush(self):
        self.console.flush()
        self.archive.flush()


@contextmanager
def run_lock():
    import msvcrt

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / ".execution.lock").open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("Another EXP135 phase is still running") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def runtime():
    require(torch.cuda.is_available(), "Matched BDG2 run requires CUDA")
    require(os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8", "Unexpected CUDA workspace")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
            "python": sys.executable, "threads": torch.get_num_threads(), "tf32": False, "deterministic": True}


def fit_recipe(config, audit):
    recipe = config["training"]
    require(tuple(config["inputs"]["caches"]) == ("fit", "monitor", DEV), "Unexpected role in the cache allowlist")
    reference = next(row for row in audit["history"] if row["experiment"] == "EXP130")["training"]
    require(all(recipe[key] == value for key, value in reference.items()), "Training settings differ from the Context cohort")
    require(config["seeds"] == [58, 59, 60] and recipe["max_updates"] == 24000 and recipe["batch_size"] == 128,
            "Incorrect formal training budget")
    spec = config["model"]
    configure(len(audit["fit_features"]["categories"]) + 3, spec)


def synthetic(n, spec, context, seed):
    rng = np.random.default_rng(seed)
    history = rng.uniform(2, 10, (n, spec["history"])).astype(np.float32)
    scale = history.mean(axis=1, dtype=np.float64)
    anchor = history.reshape(n, 7, 24).mean(axis=1, dtype=np.float64)
    y = (anchor + rng.uniform(.1, 2.5, anchor.shape)).astype(np.float32)
    calendar = rng.uniform(-1, 1, (n, 24, spec["clock_features"] + context)).astype(np.float32)
    calendar[:, :, spec["clock_features"]:] = calendar[:, :1, spec["clock_features"]:]
    buildings = np.array([f"{seed}_{i % 4}" for i in range(n)])
    sites = np.array([f"site_{i % 2}" for i in range(n)])
    return {"X": history, "y": y, "calendar": calendar, "scale": scale, "baseline": anchor,
            "site_id": sites, "building_id": buildings, "origin_index": np.arange(n, dtype=np.int64)}


def preflight(config, out, environment):
    from plotting import COLORS

    parent_run, audit = parent(config)
    fit_recipe(config, audit)
    require(len(COLORS) == len(config["methods"]), "Plot matrix and comparison matrix differ")
    require(len(archived_table(parent_run, "monitor_per_case.csv")) == 31 * 3, "EXP134 monitor matrix differs")
    official = verify_official(config)
    configuration = {**config, "training": {**config["training"], "device": "cuda", "max_updates": 4,
                                             "batch_size": 8, "monitor_per_building": 2, "validation_every": 2,
                                             "cosine_total_updates": 4, "extra_validation_steps": []}}
    context = len(audit["fit_features"]["categories"]) + 3
    train = synthetic(64, config["model"], context, 11)
    monitor = synthetic(48, config["model"], context, 13)
    model = Forecast("tide").eval()
    with torch.no_grad():
        initial = model(torch.from_numpy(train["X"]), torch.from_numpy(train["calendar"]))
    require(initial.shape == (64, 24) and not torch.count_nonzero(initial), "Initial forecast must equal the shared anchor")
    fitted = fit_neural("tide", 58, train, monitor, configuration, out / "synthetic_fit")
    require(fitted["reload_prediction_exact"] and fitted["updates_completed"] == 4, "Synthetic fit checkpoint did not replay")
    require(all(np.isfinite(row["monitor_score"]) for row in fitted["trace"]), "Synthetic validation has a nonfinite score")
    write(out / "preflight.json", {"passed": True, "synthetic_updates": 4, "parameters": fitted["parameter_count"],
                                  "cuda": environment, "role_caches_opened": [], "official_hashes": official})
    print("Preflight passed with an exact CUDA reload and an audited comparison matrix", flush=True)


def monitor_lock(out, monitor, all_cases, config):
    lock = build_lock(monitor["aggregate"], all_cases, config, config["parent_delivery"]["sha256"],
                      digest(HERE / "source_manifest.json"))
    destination = out / "selection_lock.json"
    if destination.exists():
        previous = read(destination)
        # Resume may regenerate exactly the same predictions, but keeps the first committed lock.
        require({**lock, "locked_at": previous["locked_at"]} == previous, "Resume changes the committed comparison lock")
        lock = previous
    else:
        write(destination, lock)
    return lock, digest(destination)


def run(config, out, environment):
    from plotting import draw_all
    from report import render

    start = perf_counter()
    parent_run, audit = parent(config)
    fit_recipe(config, audit)
    official = verify_official(config)
    write(out / "official_source_checks.json", {"checks": official, "raw_target_csv_parsed": False})
    train, groups, fit_access = load_role(config, "fit")
    add_features(config, "fit", train, groups, audit["fit_features"])
    del groups
    monitor, groups, monitor_access = load_role(config, "monitor")
    add_features(config, "monitor", monitor, groups, audit["fit_features"])
    role_isolation(fit_access, monitor_access)
    write(out / "access_fit.json", fit_access)
    write(out / "access_monitor.json", monitor_access)
    access_seconds = perf_counter() - start
    cases = []
    truth = {r["seed"]: r["exposure_sha256"] for r in audit["cases"] if r["method"] == "context_huber"}
    train_start = perf_counter()
    for seed in config["seeds"]:
        fitdir = out / "fits" / f"seed_{seed}"
        print(f"BEGIN TiDE seed={seed} schedule=24000 batch=128", flush=True)
        fit_info = fit_neural("tide", seed, train, monitor, config, fitdir)
        fitted, checkpoint = prefix_choice(fit_info, config["training"]["max_updates"])
        require(fitted["exposure_sha256"] == truth[seed], f"Training exposures differ from Context for seed {seed}")
        require(fit_info["reload_prediction_exact"] and fitted["selected_step"] == fit_info["selected_step"],
                "Budget choice disagrees with historical monitor rule")
        weight = Path(fitted["weights_path"])
        check_hash(weight, checkpoint["checkpoint_sha256"])
        cases.append({"case_id": f"tide_seed{seed}_budget24000", "method": "tide", "seed": seed, "fit": fitted,
                      "weight": [weight.relative_to(out).as_posix(), checkpoint["checkpoint_sha256"]],
                      "selected_step": fitted["selected_step"]})
        write(out / "fit_progress.json", [{"seed": c["seed"], "selected_step": c["selected_step"],
                                           "completed_updates": c["fit"]["updates_completed"]} for c in cases])
        print(f"END TiDE seed={seed} selected_step={fitted['selected_step']} seconds={fitted['fit_seconds']:.2f}", flush=True)
    del train
    write(out / "cases.json", cases)
    seconds = {"source_and_inputs": access_seconds, "training_this_launch": perf_counter() - train_start,
               "training_recorded_fit_sum": sum(c["fit"]["fit_seconds"] for c in cases)}
    tick = perf_counter()
    (out / "predictions").mkdir(exist_ok=True)
    monitored = role_results(out, "monitor", monitor, groups, cases, config, parent_run, audit)
    del monitor, groups
    for case, proof in zip(cases, monitored["prediction_proofs"], strict=True):
        case["monitor"] = [proof["path"], proof["sha256"]]
    write(out / "cases.json", cases)
    locked, lock_sha = monitor_lock(out, monitored, audit["cases"] + cases, config)
    print(f"COMMITTED selection {lock_sha} {locked['choices']}", flush=True)
    seconds["monitor_selection"] = perf_counter() - tick
    tick = perf_counter()
    part, groups, access = load_role(config, DEV, (out, lock_sha))
    role_isolation(fit_access, monitor_access, access)
    require(not set(groups["buildings"]).intersection(audit["fit_receipt"]["building_ids"]), "Development buildings overlap fit")
    metadata = add_features(config, DEV, part, groups, audit["fit_features"])
    if not (out / "access_external_development.json").exists():
        write(out / "access_external_development.json", {**access, "selection_lock_sha256": lock_sha})
    developed = role_results(out, DEV, part, groups, cases, config, parent_run, audit, metadata)
    del part, groups
    summary = comparison_summary(out, locked, monitored, developed)
    seconds["development"] = perf_counter() - tick
    proof = monitored["prediction_proofs"] + developed["prediction_proofs"]
    write(out / "prediction_checks.json", proof)
    summary.update(new_neural_fits=len(cases), new_optimizer_updates=sum(c["fit"]["updates_completed"] for c in cases),
                   new_exposures=sum(c["fit"]["training_exposures"] for c in cases),
                   historical_instances=len(audit["cases"]), selection_lock_sha256=lock_sha,
                   final_test_loaded=False, runtime=environment)
    tick = perf_counter()
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    figures = draw_all(config, out, monitored, developed, summary["transfer"])
    render(out, config, audit, cases, monitored, developed, summary, figures)
    seconds["plots_and_report"] = perf_counter() - tick
    summary.update(figures=len(figures), timing_seconds=seconds)
    write(out / "summary.json", summary)
    print(f"Completed {summary['new_optimizer_updates']} updates, generated {len(figures)} English figures", flush=True)


def manifest(directory):
    return {p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name != "output_manifest.json"}


def verify(config, entry, out, environment):
    started = perf_counter()
    require(read(entry / "status.json")["state"] == "completed", "Formal result did not complete")
    check_hash(entry / "source_manifest.json", digest(HERE / "source_manifest.json"))
    stored = read(entry / "output_manifest.json")["files"]
    require(manifest(entry) == stored, "Formal output hash mismatch")
    parent_run, audit = parent(config)
    fit_recipe(config, audit)
    check_source = verify_official(config)
    lock = read(entry / "selection_lock.json")
    lock_sha = digest(entry / "selection_lock.json")
    access = read(entry / "access_external_development.json")
    require(access["selection_lock_sha256"] == lock_sha and lock["locked_at"] < access["loaded_at"], "Development bypassed lock")
    require(lock["audit_sha256"] == config["parent_delivery"]["sha256"] and
            lock["source_manifest_sha256"] == digest(HERE / "source_manifest.json"), "Comparison lock differs from inputs")
    cases = read(entry / "cases.json")
    require([c["seed"] for c in cases] == config["seeds"], "Incorrect seed set")
    reference = {r["seed"]: r for r in audit["cases"] if r["method"] == "context_huber"}
    fit, _, _ = load_role(config, "fit")
    exposure = []
    for case in cases:
        series = training_stream(fit, case["seed"], config)
        hash_state = hashlib.sha256()
        seen = np.zeros(len(fit["X"]), dtype=bool)
        for _ in range(config["training"]["max_updates"]):
            indices = next(series)
            hash_state.update(indices.astype("<i8").tobytes())
            seen[indices] = True
        digest_value = hash_state.hexdigest()
        require(digest_value == reference[case["seed"]]["exposure_sha256"] == case["fit"]["exposure_sha256"],
                f"Sampler audit differs for seed {case['seed']}")
        checks, choice = prefix_choice(case["fit"], config["training"]["max_updates"])
        require(case["selected_step"] == checks["selected_step"] and case["weight"][1] == choice["checkpoint_sha256"],
                "Independent checkpoint choice differs")
        check_hash(inside(entry, case["weight"][0]), case["weight"][1])
        exposure.append({"seed": case["seed"], "origins_seen": int(seen.sum()), "origins_fit": len(seen),
                         "training_exposures": case["fit"]["training_exposures"], "sha256": digest_value})
    del fit
    proofs = read(entry / "prediction_checks.json")
    n, max_delta = 0, 0.0
    new_monitor = []
    for role in ("monitor", DEV):
        part, groups, _ = load_role(config, role, (entry, lock_sha))
        add_features(config, role, part, groups, audit["fit_features"])
        prepared = group_for_verification(part)
        anchor = independent(part, anchor_forecast(part["baseline"]), prepared) if role == "monitor" else None
        expected = {(r["case_id"], int(r["horizon"])): r for r in csv.DictReader(
            (entry / f"{role}_per_case.csv").read_text(encoding="utf-8").splitlines())}
        for case in cases:
            proof = next(p for p in proofs if p["role"] == role and p["case_id"] == case["case_id"])
            file = inside(entry, proof["path"])
            check_hash(file, proof["sha256"])
            forecast = np.load(file, mmap_mode="r", allow_pickle=False)
            reloaded = predict_saved(case["fit"], {key: values[:1024] for key, values in part.items()}, config)
            require(np.array_equal(forecast[:1024], reloaded), f"Independent {role} replay differs")
            for horizon in config["horizons"]:
                actual = independent({**part, "y": part["y"][:, :horizon]}, forecast[:, :horizon], prepared)
                row = expected[case["case_id"], horizon]
                max_delta = max(max_delta, compare(actual, {key: float(row[key]) for key in METRICS}, config))
                n += 1
                if role == "monitor" and horizon == 24:
                    new_monitor.append({"method": "tide", **actual, "dual_score": dual(actual, anchor)})
        require(len({p["case_id"] for p in proofs if p["role"] == role and p["reload_exact"]}) == len(cases),
                "Missing exact reload evidence")
        del part, prepared
        print(f"Verified {role} prediction integrity and three horizons", flush=True)
    monitor_values = [r for r in archived_table(parent_run, "monitor_per_case.csv") if r["horizon"] == 24]
    rankings = ordered_scores(monitor_values + new_monitor)
    for rule, rows in rankings.items():
        expected = lock["scores"][rule]
        require([r["method"] for r in rows] == [e["method"] for e in expected] and
                all(np.isclose(r["score"], e["score"], rtol=1e-12, atol=1e-9)
                    for r, e in zip(rows, expected, strict=True)),
                "Independent comparison matrix yields a different monitor ordering")
    require({rule: scores[0]["method"] for rule, scores in rankings.items()} == lock["choices"], "Global selection does not replay")
    write(out / "verification.json", {"passed": True, "run": str(entry), "files_hashed": len(stored),
                                      "independent_horizon_groups": n, "max_absolute_metric_difference": max_delta,
                                      "exact_reloads": len(proofs), "matrix_selection_recomputed": lock["choices"],
                                      "exposures": exposure, "source_checks": check_source, "runtime": environment,
                                      "elapsed_seconds": perf_counter() - started, "final_test_loaded": False})
    print(f"Verified {len(stored)} files, {n} new metric groups and {len(proofs)} exact reloads", flush=True)


def latest():
    for path in sorted(RESULTS.glob("tide_*"), reverse=True):
        if (path / "status.json").is_file() and read(path / "status.json")["state"] == "completed":
            return path
    raise FileNotFoundError("No completed EXP135 formal run")


def incomplete():
    for path in sorted(RESULTS.glob("tide_*"), reverse=True):
        if (path / "status.json").is_file() and read(path / "status.json")["state"] != "completed":
            return path.name
    raise FileNotFoundError("No incomplete EXP135 formal run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--preflight", action="store_true")
    phase.add_argument("--verify", action="store_true")
    phase.add_argument("--resume", nargs="?", const="latest", help="Name of an incomplete result directory")
    parser.add_argument("--run-dir", help="Name of a completed directory to verify")
    args = parser.parse_args()
    label = "preflight" if args.preflight else "verify" if args.verify else "tide"
    config = source_check()
    for spec in config["adapted_sources"]:
        check_hash(inside(ROOT, spec["source"]), spec["sha256"])
    source_sha = digest(HERE / "source_manifest.json")
    with run_lock():
        target = incomplete() if args.resume == "latest" else args.resume
        output = inside(RESULTS, target) if target else RESULTS / f"{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        if args.resume:
            require(output.name.startswith("tide_") and read(output / "status.json")["state"] != "completed",
                    "Resume requires an incomplete formal experiment")
            check_hash(output / "source_manifest.json", source_sha)
        else:
            output.mkdir()
            shutil.copyfile(HERE / "source_manifest.json", output / "source_manifest.json")
        receipt = {"phase": label, "pid": os.getpid(), "started_at": now(), "path": str(output),
                   "pycharm_hosted": os.getenv("PYCHARM_HOSTED") == "1", "resumed": bool(args.resume),
                   "source_manifest_sha256": source_sha}
        write(output / f"execution_{datetime.now():%Y%m%d_%H%M%S_%f}.json", receipt)
        with (output / "console.log").open("a", encoding="utf-8", buffering=1) as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                print(f"EXP135 {label} PID={receipt['pid']} OUTPUT={output}", flush=True)
                write(output / "status.json", {**receipt, "state": "running"})
                try:
                    environment = runtime()
                    if args.preflight:
                        preflight(config, output, environment)
                    elif args.verify:
                        verify(config, inside(RESULTS, args.run_dir) if args.run_dir else latest(), output, environment)
                    else:
                        run(config, output, environment)
                except BaseException:
                    print_exc()
                    write(output / "status.json", {**receipt, "state": "failed", "ended_at": now()})
                    raise
                else:
                    write(output / "status.json", {**receipt, "state": "completed", "ended_at": now()})
                    print(f"EXP135 {label} completed", flush=True)
        write(output / "output_manifest.json", {"files": manifest(output)})


if __name__ == "__main__":
    main()
