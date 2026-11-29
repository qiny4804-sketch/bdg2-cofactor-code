"""Score and verify a frozen set of six BDG2 forecast arrays."""

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)
METRICS = ("kwh_rmse", "normalized_rmse")
METHODS = ("context_huber", "fredf_context")
LABELS = ("RMSE difference (kWh)", "Normalized RMSE difference (dimensionless)")
SIGNS = ("improved", "worsened", "equal")
COLORS = ("#173b64", "#aa5636", "#787878")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_files(root, entries):
    for name, expected in entries.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root.resolve()) and digest(path) == expected, f"Hash mismatch: {name}")


def unique_index(rows, keys):
    indexed = {tuple(row[k] for k in keys): row for row in rows}
    require(len(indexed) == len(rows), f"Duplicate keys for {keys}")
    return indexed


def admitted(archive, plan):
    check_files(archive, plan["inputs"])
    output = read(archive / "output_manifest.json")["files"]
    require(all(output[name] == sha for name, sha in plan["inputs"].items() if name != "output_manifest.json"),
            "Inputs differ from EXP139 output manifest")
    inputs = read(archive / "final_input_manifest.json")
    cache = "admitted_final_windows.npz"
    require(all(inputs["files"][name] == plan["inputs"][name] for name in (cache, "population.csv", "building_eligibility.csv"))
            and inputs["selection_lock_sha256"] == plan["inputs"]["selection_lock.json"], "Input lock mismatch")
    selection = read(archive / "selection_lock.json")
    require(selection["authorized_for"] == "locked_test" and selection["sites"] == list(plan["sites"]),
            "Selection role differs")
    expected_cases = {(m, s) for m in METHODS for s in plan["seeds"]}
    forecasts = unique_index([row for row in read(archive / "forecast_manifest.json")
                              if (row["method"], row["seed"]) in expected_cases], ("method", "seed"))
    locked = unique_index(selection["cases"], ("case_id",))
    require(forecasts.keys() == expected_cases, "Forecast pairs incomplete")
    for case in forecasts.values():
        entry = locked[case["case_id"],]
        require(entry["weight"] == case["weight"] and entry["method"] == case["method"]
                and entry["seed"] == case["seed"] and plan["inputs"][case["file"]] == case["sha256"],
                "Forecast differs from the selected case")
    with np.load(archive / cache, allow_pickle=False) as archive_data:
        part = {key: archive_data[key] for key in ("y", "scale", "building_id", "site_id", "origin_index", "origin_s")}
    y, scale, bid, site, oi, time = (part[key] for key in part)
    n = sum(values[1] for values in plan["sites"].values())
    h = plan["horizon"]
    require(y.shape == (n, h) and all(part[key].shape == (n,) for key in part if key != "y"),
            "Unexpected cache shape")
    require(np.isfinite(y).all() and (y >= 0).all() and np.isfinite(scale).all() and (scale >= 1).all(),
            "Invalid labels or scale")
    pop = {r["site_id"]: [int(r["n_eligible"]), int(r["n_origins"])] for r in table(archive / "population.csv")}
    require(pop == plan["sites"], "Unexpected population")
    eligible = unique_index([r for r in table(archive / "building_eligibility.csv") if r["eligible"].lower() == "true"],
                            ("building_id",))
    buildings, inverse, counts = np.unique(bid, return_inverse=True, return_counts=True)
    require(set(eligible) == {(b,) for b in buildings} and np.array_equal(bid, np.repeat(buildings, counts)),
            "Cache building blocks differ from ordered eligibility")
    starts = np.r_[0, np.cumsum(counts)]
    places = []
    for i, building in enumerate(buildings):
        row = eligible[building,]
        places.append(row["site_id"])
        block = slice(starts[i], starts[i + 1])
        require(counts[i] == int(row["valid_daily_windows"]) and np.all(site[block] == places[-1])
                and np.all(np.diff(time[block]) > 0), f"Invalid block: {building}")
    year_start = np.datetime64("2017-01-01T00:00:00", "s").astype(np.int64)
    archive_grid_start = np.datetime64("2016-01-01T00:00:00", "s").astype(np.int64)
    require(np.all(time == archive_grid_start + 3600 * oi.astype(np.int64)) and np.all(oi % 24 == 0)
            and np.all((time >= year_start + 3600 * 167) & (time + h * 3600 < year_start + 3600 * 8760)),
            "Origin keys differ from fixed daily grid")
    require(dict(Counter(places)) == {s: v[0] for s, v in pop.items()}
            and dict(Counter(site)) == {s: v[1] for s, v in pop.items()}, "Population mismatch after alignment")
    row_hash = hashlib.sha256()
    for key in ("building_id", "site_id", "origin_s", "origin_index"):
        row_hash.update(np.ascontiguousarray(part[key]))
    return part, buildings, inverse, counts, starts, np.asarray(places), forecasts, row_hash.hexdigest()


def score(archive, plan, independent=False):
    part, buildings, inverse, counts, starts, sites, forecasts, row_hash = admitted(archive, plan)
    case_ids = {entry["case_id"] for entry in forecasts.values()}
    from_case = lambda row: row["case_id"] in case_ids
    contributions = unique_index([r for r in table(archive / "building_contributions.csv") if from_case(r)],
                                 ("case_id", "building_id"))
    overall = unique_index([r for r in table(archive / "case_metrics.csv")
                            if from_case(r) and int(r["horizon"]) == plan["horizon"]], ("case_id",))
    by_site = unique_index([r for r in table(archive / "site_metrics.csv")
                            if from_case(r) and int(r["horizon"]) == plan["horizon"]], ("case_id", "site_id"))
    require(len(contributions) == len(buildings) * len(case_ids) and len(overall) == len(case_ids)
            and len(by_site) == len(case_ids) * len(plan["sites"]), "Frozen metric tables incomplete")
    checks = []
    values = {}
    examples = {}
    for site in plan["sites"]:
        i = int(np.flatnonzero(sites == site)[0])
        j = int(starts[i] + (counts[i] - 1) // 2)
        stamp = str(np.datetime64(int(part["origin_s"][j]), "s"))
        examples[site] = {"row": j, "building": str(buildings[i]), "origin": stamp, "observed": part["y"][j].tolist(),
                          "forecast": {m: [] for m in METHODS}}
    building_max = 0.0
    for (method, seed), entry in forecasts.items():
        case_id = entry["case_id"]
        pred = np.load(archive / entry["file"], allow_pickle=False, mmap_mode="r")
        require(pred.shape == part["y"].shape and len(pred) == entry["n_origins"] and np.isfinite(pred).all()
                and hashlib.sha256(np.ascontiguousarray(pred)).hexdigest() == entry["array_sha256"],
                f"Invalid archived array: {case_id}")
        error = pred.astype(np.float64) - part["y"]
        if independent:
            direct = np.array([
                [np.sqrt(np.mean(e ** 2)), np.sqrt(np.mean((e / part["scale"][a:b, None]) ** 2))]
                for a, b in zip(starts[:-1], starts[1:], strict=True) for e in [error[a:b]]
            ]).T
        else:
            sq = error ** 2
            direct = np.sqrt(np.array([np.bincount(inverse, weights=q.sum(axis=1)) for q in
                                       (sq, sq / part["scale"][:, None] ** 2)]) / (plan["horizon"] * counts))
        rows = [contributions[case_id, b] for b in buildings]
        require(all(r["site_id"] == s and r["method"] == method and int(r["seed"]) == seed
                    for r, s in zip(rows, sites, strict=True)), "Contribution identity mismatch")
        norm = np.array([float(r["normalized_additive_contribution"]) * len(plan["sites"]) * plan["sites"][s][0]
                         for r, s in zip(rows, sites, strict=True)])
        atol, rtol = plan["metric_atol"], plan["metric_rtol"]
        require(np.allclose(norm, direct[1], atol=atol, rtol=rtol), f"Normalized building recovery differs: {case_id}")
        building_max = max(building_max, float(np.max(np.abs(norm - direct[1]))))
        accepted = direct if independent else np.stack((direct[0], norm))
        values[method, seed] = accepted
        aggregates = {s: accepted[:, sites == s].mean(axis=1) for s in plan["sites"]}
        aggregates["Overall"] = np.mean(list(aggregates.values()), axis=0)
        for s, vector in aggregates.items():
            row = overall[case_id,] if s == "Overall" else by_site[case_id, s]
            require(row["method"] == method and int(row["seed"]) == seed, "Historical score identity mismatch")
            for key, val in zip(METRICS, vector, strict=True):
                archived = float(row[key])
                require(np.isclose(val, archived, atol=atol, rtol=rtol), f"Macro score differs: {case_id}/{s}/{key}")
                checks.append({"method": method, "seed": seed, "site": s, "metric": key,
                               "recomputed": float(val), "archived": archived, "absolute_difference": abs(val - archived)})
        for item in examples.values():
            item["forecast"][method].append({"seed": seed, "values": pred[item["row"]].tolist()})
    LOG.info("Aligned %d buildings and %d forecast origins; %d archived score checks", len(buildings), len(inverse), len(checks))
    return buildings, counts, sites, values, checks, building_max, row_hash, examples


def classify(x, tolerance):
    return np.where(x > tolerance, SIGNS[0], np.where(x < -tolerance, SIGNS[1], SIGNS[2]))


def building_tables(plan, scored):
    buildings, counts, sites, values = scored[:4]
    pairs = []
    means = []
    tol = plan["equality_atol"]
    for i, metric in enumerate(METRICS):
        base = np.stack([values[METHODS[0], s][i] for s in plan["seeds"]])
        candidate = np.stack([values[METHODS[1], s][i] for s in plan["seeds"]])
        delta = base - candidate
        effect = delta.mean(axis=0)
        votes = classify(delta, tol)
        for j, (building, site, count) in enumerate(zip(buildings, sites, counts, strict=True)):
            common = {"building_id": str(building), "site_id": str(site), "n_origins": int(count), "metric": metric}
            for k, seed in enumerate(plan["seeds"]):
                pairs.append({**common, "seed": seed, "context_rmse": float(base[k, j]), "fredf_rmse": float(candidate[k, j]),
                              "effect": float(delta[k, j]), "direction": str(votes[k, j])})
            weight = 1 / (len(plan["sites"]) * plan["sites"][site][0])
            means.append({**common, "context_rmse": float(base[:, j].mean()), "fredf_rmse": float(candidate[:, j].mean()),
                          "effect": float(effect[j]), "direction": str(classify(effect[j], tol)), "macro_weight": weight,
                          "macro_contribution": float(weight * effect[j]),
                          **{f"seeds_{sign}": int(np.count_nonzero(votes[:, j] == sign)) for sign in SIGNS}})
    return pairs, means


def describe(plan, pairs, means):
    stats = []
    seed_stats = []
    concentration = []
    for metric in METRICS:
        for site in ("Overall", *plan["sites"]):
            group = [row for row in means if row["metric"] == metric and (site == "Overall" or row["site_id"] == site)]
            n = len(group)
            pos, neg = ([r for r in group if r["direction"] == direction] for direction in SIGNS[:2])
            gross_up = sum(r["macro_contribution"] for r in pos)
            gross_down = -sum(r["macro_contribution"] for r in neg)
            net = sum(r["macro_contribution"] for r in group)
            effects = [r["effect"] for r in group]
            stats.append({"metric": metric, "site": site, "n_buildings": n, "building_mean_effect": float(np.mean(effects)),
                          "gross_improvement": gross_up, "gross_worsening": gross_down, "net_overall_contribution": net,
                          "near_equal_contribution": net - (gross_up - gross_down),
                          **{sign: sum(r["direction"] == sign for r in group) for sign in SIGNS},
                          **{f"all_seeds_{sign}": sum(r[f"seeds_{sign}"] == len(plan["seeds"]) for r in group) for sign in SIGNS},
                          "mixed_seeds": sum(max(r[f"seeds_{sign}"] for sign in SIGNS) < len(plan["seeds"]) for r in group),
                          **{f"q{q * 100:.0f}": float(v) for q, v in
                             zip(plan["quantiles"], np.quantile(effects, plan["quantiles"]), strict=True)}})
            for seed in plan["seeds"]:
                per_seed = [r for r in pairs if r["metric"] == metric and r["seed"] == seed
                            and (site == "Overall" or r["site_id"] == site)]
                seed_stats.append({"metric": metric, "site": site, "seed": seed, "n_buildings": len(per_seed),
                                   **{sign: sum(r["direction"] == sign for r in per_seed) for sign in SIGNS}})
            for direction, members, total in zip(SIGNS[:2], (pos, neg), (gross_up, gross_down), strict=True):
                ranked = sorted(members, key=lambda r: (-abs(r["macro_contribution"]), r["building_id"]))
                for k in plan["top_k"]:
                    top = ranked[:k]
                    amount = sum(abs(r["macro_contribution"]) for r in top)
                    concentration.append({"metric": metric, "site": site, "side": direction, "k": k,
                                          "n_included": len(top), "top_contribution": amount, "gross_side": total,
                                          "fraction_of_side": amount / total if total else None,
                                          "building_ids": "|".join(r["building_id"] for r in top)})
    return stats, seed_stats, concentration


def figures(out, plan, means, stats, examples):
    # Optional explicit dependency location for an IDE SDK with NumPy but no matplotlib.
    extra = os.environ.get("EXP141_PLOT_SITE_PACKAGES")
    if extra:
        sys.path.append(extra)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from PIL import Image
    from io import BytesIO

    def save(fig, name):
        fig.savefig(location / f"{name}.png", dpi=180)
        fig.savefig(location / f"{name}.pdf")
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=600)
        with Image.open(buffer) as source:
            source.convert("L").save(location / f"{name}.tif", dpi=(600, 600), compression="tiff_lzw")
        plt.close(fig)

    def title(fig, headline):
        fig.suptitle(headline + "\nBDG2 held-out sites, 24 h | Context minus Context + FreDF | paired seeds 58–60", fontsize=11)

    location = out / "figures"
    location.mkdir()
    sites = list(plan["sites"])
    groups = ("Overall", *sites)
    fig, axes = plt.subplots(3, 2, figsize=(9, 7), layout="constrained")
    for i, (metric, label) in enumerate(zip(METRICS, LABELS, strict=True)):
        for j, site in enumerate(sites):
            ax = axes[j, i]
            sorted_effects = np.sort([r["effect"] for r in means if r["site_id"] == site and r["metric"] == metric])
            order = np.arange(1, len(sorted_effects) + 1)
            ax.scatter(sorted_effects, order / len(order), color=COLORS[0], s=13)
            ax.axvline(0, color=COLORS[2], linestyle="--", linewidth=0.9)
            ax.set(title=f"{site} (n={len(order)})", xlabel=label, ylabel="Cumulative fraction", ylim=(-0.04, 1.06))
            ax.set_yticks([0, .5, 1])
    title(fig, "Distribution of paired building effects (positive favors FreDF)")
    save(fig, "01_building_distributions")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, metric, label in zip(axes, METRICS, LABELS, strict=True):
        rows = [r for r in stats if r["metric"] == metric]
        start = np.zeros(len(groups))
        for key, display, style, color in zip(
                ("all_seeds_improved", "all_seeds_worsened", "all_seeds_equal", "mixed_seeds"),
                ("All improve", "All worsen", "All equal", "Mixed directions"), ("", "///", "oo", "..."),
                (*COLORS, "#b5b5b5"), strict=True):
            width = np.array([r[key] for r in rows])
            ax.barh(groups, width, left=start, color=color, hatch=style, edgecolor="#fafafa", label=display)
            start += width
        ax.set(title=label, xlabel="Buildings")
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    title(fig, "Direction agreement across paired seeds")
    save(fig, "02_seed_agreement")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, metric, label in zip(axes, METRICS, LABELS, strict=True):
        rows = [r for r in stats if r["metric"] == metric]
        ax.barh(groups, [r["gross_improvement"] for r in rows], color=COLORS[0], label="Gross improvement")
        ax.barh(groups, [-r["gross_worsening"] for r in rows], color=COLORS[1], hatch="///",
                edgecolor="#fafafa", label="Gross worsening")
        ax.scatter([r["net_overall_contribution"] for r in rows], groups, color="#171717",
                   marker="D", s=20, zorder=3, label="Net")
        ax.axvline(0, color=COLORS[2], linewidth=0.7)
        ax.set(title=label, xlabel="Contribution to equal-site macro RMSE")
        ax.invert_yaxis()
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    title(fig, "Gross contributions and net effect")
    save(fig, "03_gross_contributions")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharex=True, layout="constrained")
    for ax, (site, row) in zip(axes, examples.items(), strict=True):
        hour = np.arange(1, plan["horizon"] + 1)
        ax.plot(hour, row["observed"], color="#121212", label="Observed")
        for method, label, color, style in zip(METHODS, ("Context", "Context + FreDF"), COLORS[:2], ("--", ":"),
                                                strict=True):
            values = np.array([v["values"] for v in row["forecast"][method]])
            ax.plot(hour, values.mean(axis=0), color=color, linestyle=style, linewidth=1.6, label=label)
        ax.set(title=f"{site}\n{row['building']}\n{row['origin'][:10]}", xlabel="Forecast hour", ylabel="Electricity (kWh)")
        ax.title.set_fontsize(8)
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Archived held-out forecasts | first eligible building and middle origin | mean of seeds 58–60",
                 fontsize=10)
    save(fig, "04_fixed_examples")
    return matplotlib.__version__


def report(out, stats, concentration):
    def number(value):
        return f"{value:.6g}"

    lines = [
        "# EXP141 逐建筑效应分析", "",
        "本分析使用 EXP139 已冻结的六份 24 h 预测，覆盖 Bobcat、Lamb、Peacock 的全部 182 栋合格建筑。"
        "差值为 Context 减去 Context + FreDF 的 RMSE，正值表示 FreDF 改善。先按种子配对，再对种子等权平均。"
        "原单位以 kWh 计，归一化差值无量纲。结果描述固定三站的历史表现。", "",
        "| 指标 | 站点 | 建筑数 | 改善／退步／相等 | 三种子一致改善／退步／相等 | Q25／中位数／Q75 |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for r in stats:
        a = "/".join(str(r[key]) for key in SIGNS)
        b = "/".join(str(r[f"all_seeds_{key}"]) for key in SIGNS)
        q = "/".join(number(r[key]) for key in ("q25", "q50", "q75"))
        lines.append(f"| {r['metric']} | {r['site']} | {r['n_buildings']} | {a} | {b} | {q} |")
    lines += ["", "计数和分位数以建筑为单位。Bobcat 每栋建筑占等站总分的 1/6，Lamb 每栋占 1/432，"
              "Peacock 每栋占 1/108。二者分别回答改善有多普遍和改善对冻结总体指标有多大影响。", "",
              "| 指标 | 站点 | 改善毛贡献 | 退步毛贡献绝对量 | 等站净贡献 |",
              "| --- | --- | ---: | ---: | ---: |"]
    for r in stats:
        lines.append(f"| {r['metric']} | {r['site']} | " + " | ".join(number(r[key]) for key in
                     ("gross_improvement", "gross_worsening", "net_overall_contribution")) + " |")
    lines += ["", "前五栋的集中度按方向分别计算，分母是对应方向的毛贡献。", ""]
    for r in concentration:
        if r["site"] == "Overall" and r["k"] == 5 and r["fraction_of_side"] is not None:
            lines.append(f"- {r['metric']}，{r['side']}，前 {r['n_included']} 栋占该侧 {r['fraction_of_side']:.2%}。")
    for name, description in (
            ("01_building_distributions", "三站所有建筑的经验累积分布。零线两侧对应退步与改善。"),
            ("02_seed_agreement", "横条长度是建筑数，区分三个种子方向一致和混合。"),
            ("03_gross_contributions", "各站条形按原等站宏指标贡献绘制，黑色菱形标记净效应。"),
            ("04_fixed_examples", "各站字典序首栋建筑的中位起点，展示观测和两方法三种子预测均值。")):
        lines.extend(["", f"![{name}](figures/{name}.png)", "", f"{description} [PDF](figures/{name}.pdf)"])
    lines += ["", "[逐种子配对](paired_buildings.csv) · [逐建筑种子均值](building_means.csv) · "
              "[完整分位数](site_distributions.csv) · [逐种子方向](seed_directions.csv) · "
              "[贡献集中度](concentration.csv) · [回聚数值核对](reaggregation.csv)", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--archive", type=Path, help="Exact allowlisted EXP139 files, with original relative names")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--run", type=Path, help="Specific completed run to verify; default is latest")
    args = parser.parse_args()
    manifest_path = HERE / "source_manifest.json"
    check_files(HERE, read(manifest_path)["files"])
    plan = read(HERE / "config.json")
    archive = args.archive if args.archive else HERE.parent.parent / plan["archive"]
    out = args.results / f"{args.phase}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%fZ}"
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "console.log", encoding="utf-8"), logging.StreamHandler()])
    start = perf_counter()
    info = {"phase": args.phase, "pid": os.getpid(), "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "pycharm_hosted": os.environ.get("PYCHARM_HOSTED") == "1"}
    LOG.info("EXP141 %s OUTPUT=%s", args.phase, out.resolve())
    try:
        scored = score(archive, plan, args.phase == "verify")
        _, _, _, _, checks, building_max, row_hash, examples = scored
        pairs, means = building_tables(plan, scored)
        stats, seed_stats, concentration = describe(plan, pairs, means)
        tables = dict(zip(("paired_buildings", "building_means", "site_distributions", "seed_directions",
                           "concentration", "reaggregation"), (pairs, means, stats, seed_stats, concentration, checks), strict=True))
        if args.phase == "run":
            for name, rows in tables.items():
                save_table(out / f"{name}.csv", rows)
            report(out, stats, concentration)
            info["matplotlib"] = figures(out, plan, means, stats, examples)
            write(out / "fixed_examples.json", examples)
            write(out / "sources.json", {"archive_files": plan["inputs"], "row_key_sha256": row_hash,
                                        "max_recovered_normalized_difference": building_max,
                                        "max_reaggregation_difference": max(r["absolute_difference"] for r in checks),
                                        "new_training_updates": 0, "new_forecasts": 0})
        else:
            run = args.run
            if run is None:
                run = max(p for p in args.results.glob("run_*") if (p / "output_manifest.json").is_file())
            manifest = read(run / "output_manifest.json")
            require(manifest["source_manifest_sha256"] == digest(manifest_path), "Run and Verify source differs")
            check_files(run, manifest["files"])
            require(read(run / "sources.json")["row_key_sha256"] == row_hash and read(run / "fixed_examples.json") == examples,
                    "Cache row keys or figure examples differ")
            differences = []
            for name, rows in tables.items():
                for actual, old in zip(rows, table(run / f"{name}.csv"), strict=True):
                    for key, value in actual.items():
                        if isinstance(value, float):
                            prior = float(old[key])
                            require(np.isclose(value, prior, atol=plan["metric_atol"], rtol=plan["metric_rtol"]),
                                    f"Independent {name}/{key} differs")
                            differences.append(abs(value - prior))
                        else:
                            require(("" if value is None else str(value)) == old[key], f"Independent {name}/{key} differs")
            write(out / "verification.json", {"passed": True, "verified_run": run.name, "verified_files": len(manifest["files"]),
                                             "paired_metric_rows": len(pairs), "macro_score_checks": len(checks),
                                             "row_key_sha256": row_hash, "max_independent_table_difference": max(differences),
                                             "max_recovered_normalized_difference": building_max,
                                             "max_reaggregation_difference": max(r["absolute_difference"] for r in checks)})
        LOG.info("EXP141 %s completed", args.phase)
    except Exception:
        LOG.exception("EXP141 %s failed", args.phase)
        write(out / "execution.json", {**info, "state": "failed", "elapsed_seconds": perf_counter() - start})
        raise
    write(out / "execution.json", {**info, "state": "completed", "elapsed_seconds": perf_counter() - start})
    write(out / "output_manifest.json", {"source_manifest_sha256": digest(manifest_path),
                                        "files": {p.relative_to(out).as_posix(): digest(p)
                                                  for p in sorted(out.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    main()
