"""English figures with all sites and predefined examples retained."""

from collections import defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

from artifact_audit import HERE, METRICS, read, require

os.environ.setdefault("MPLCONFIGDIR", str(HERE / "artifact_cache" / "matplotlib"))
render_spec = read(HERE / "config.json")["rendering"]
try:
    import matplotlib
except ModuleNotFoundError as error:
    if error.name != "matplotlib":
        raise
    sys.path.append(str(Path(render_spec["fallback_site_packages"])))
    import matplotlib
require(matplotlib.__version__ == render_spec["matplotlib_version"], "Unexpected Matplotlib version")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from metrics import seed_summary
from selection_analysis import ordered_scores

AXES = ("Macro RMSE (kWh)", "Normalized macro RMSE")
RULE_NAMES = {"kwh_rmse": "kWh RMSE", "normalized_rmse": "Normalized RMSE", "dual_score": "Dual score"}
COLORS = ("#65717e", "#526d80", "#8e7761", "#95989d", "#4278a2", "#315b83", "#835488", "#6851a0",
          "#a97137", "#ca8046", "#79584b", "#168578", "#ce6555", "#d22886")


def save(figure, out, name):
    for extension in ("png", "pdf", "svg"):
        figure.savefig(out / "figures" / f"{name}.{extension}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return name


def overall(out, dev, order, labels, colors):
    summary = {r["method"]: r for r in seed_summary(dev["aggregate"], ("method",))}
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 6.8), sharey=True, layout="constrained")
    y = np.arange(len(order))
    for ax, key, xlabel in zip(axs, METRICS, AXES, strict=True):
        for i, method in enumerate(order):
            row = summary[method]
            ax.errorbar(row[key], i, xerr=row[f"{key}_seed_sd"], fmt="o", color=colors[method], capsize=3)
        ax.set(xlabel=xlabel, yticks=y)
        ax.set_yticklabels([labels[method] for method in order])
        ax.grid(axis="x", alpha=.25)
    axs[0].invert_yaxis()
    fig.suptitle("24 h forecast error on exposed development sites\n"
                 "Equal site and building weights · mean ± seed SD where sampled", fontsize=15)
    return save(fig, out, "01_overall_comparison")


def site_heatmap(out, dev, order, labels):
    sites = sorted({r["site_id"] for r in dev["sites"]})
    metrics = {(r["method"], r["site_id"]): r for r in seed_summary(dev["sites"], ("method", "site_id"))}
    counts = {r["site_id"]: r["n_buildings"] for r in dev["sites"]}
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.4), sharey=True, layout="constrained")
    for ax, key in zip(axs, METRICS, strict=True):
        deltas = np.array([[100 * (metrics[method, site][key] / metrics["seven_day_mean", site][key] - 1)
                            for site in sites] for method in order])
        limit = max(1, np.abs(deltas).max())
        image = ax.imshow(deltas, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit), aspect="auto")
        for i, j in np.ndindex(deltas.shape):
            ax.text(j, i, f"{deltas[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(deltas[i, j]) > .55 * limit else "#222222")
        ax.set_xticks(range(len(sites)), [f"{s}\n(n={counts[s]})" for s in sites], rotation=14)
        ax.set_yticks(range(len(order)), [labels[m] for m in order])
        ax.set_title(RULE_NAMES[key])
        fig.colorbar(image, ax=ax, shrink=.72, label="Change vs seven-day mean (%)")
    fig.suptitle("Site-specific error changes on exposed development sites\n"
                 "Negative values indicate lower RMSE · n is the number of buildings", fontsize=15)
    return save(fig, out, "02_site_effects")


def ranks(out, monitor, dev, order, labels):
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 6.4), sharey=True, layout="constrained")
    mats = []
    for data in (monitor, dev):
        rankings = ordered_scores(data["aggregate"], METRICS)
        pos = {key: {r["method"]: i + 1 for i, r in enumerate(ranking)} for key, ranking in rankings.items()}
        mats.append(np.array([[pos[key][method] for key in METRICS] for method in order]))
    for ax, title, mat in zip(axs, ("Full monitor", "Exposed development"), mats, strict=True):
        ax.imshow(mat, cmap="Blues_r", vmin=1, vmax=len(order), aspect="auto")
        for i, j in np.ndindex(mat.shape):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="white" if mat[i, j] < 6 else "#222222")
        ax.set_xticks([0, 1], [RULE_NAMES[key] for key in METRICS])
        ax.set_yticks(range(len(order)), [labels[m] for m in order])
        ax.set_title(title)
    fig.suptitle("Metric-dependent method ranks for identical forecasts\n"
                 "Rank 1 indicates the lowest mean error", fontsize=15)
    return save(fig, out, "03_metric_ranks")


def conditions(out, dev, config, labels, stratum, file, title):
    rows = [r for r in dev["conditions"] if r["stratum"] == stratum]
    groups = list(dict.fromkeys(r["group"] for r in rows))
    summary = {(r["method"], r["group"]): r for r in seed_summary([r for r in rows if r["n_buildings"]], ("method", "group"))}
    support = {r["group"]: (r["n_buildings"], r["n_sites"], r["interpretation_support"]) for r in rows}
    fig, axs = plt.subplots(1, 2, figsize=(12.8, max(3.8, .49 * len(groups) + 2.2)), sharey=True, layout="constrained")
    contrasts = config["planned_contrasts"]
    contrast_colors = ("#168578", "#ce6555")
    for ax, key in zip(axs, METRICS, strict=True):
        for j, ((candidate, reference), color) in enumerate(zip(contrasts, contrast_colors, strict=True)):
            vals = [100 * (summary[candidate, g][key] / summary[reference, g][key] - 1) if support[g][0] else np.nan for g in groups]
            y = np.arange(len(groups)) + (.14 if j else -.14)
            for i, group in enumerate(groups):
                marker = "o" if support[group][2] else "x"
                ax.plot(vals[i], y[i], marker=marker, color=color, markersize=6)
            ax.plot([], [], color=color, marker="o", linestyle="none", label=f"{labels[candidate]} vs {labels[reference]}")
        ax.axvline(0, color="#232830", linewidth=.8)
        ax.grid(axis="x", alpha=.22)
        ax.set(xlabel=f"Change in {RULE_NAMES[key]} (%)", title=RULE_NAMES[key])
        ax.set_yticks(range(len(groups)), [f"{g.title()}  ·  {support[g][0]} buildings / {support[g][1]} sites" for g in groups])
    axs[0].invert_yaxis()
    axs[1].legend(loc="upper center", bbox_to_anchor=(.64, -.17), fontsize=8, frameon=False)
    fig.suptitle(f"{title} on exposed development sites\n"
                 "Negative values indicate improvement · × marks limited support", fontsize=14)
    return save(fig, out, file)


def learning(out, monitor, labels, colors):
    rows = monitor["trajectories"]
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 5.3), sharey=False, layout="constrained")
    for ax, key, title in zip(axs, ("train_monitor_score", "monitor_score"),
                               ("Fit diagnostic subset", "Full selection monitor"), strict=True):
        by_step = defaultdict(list)
        for row in rows:
            by_step[row["method"], row["step"]].append(row[key])
        for method in dict.fromkeys(row["method"] for row in rows):
            x = sorted(step for m, step in by_step if m == method)
            v = np.array([by_step[method, step] for step in x])
            ax.plot(x, np.mean(v, axis=1), color=colors[method], lw=1.6, label=labels[method])
            ax.fill_between(x, v.min(axis=1), v.max(axis=1), color=colors[method], alpha=.10, linewidth=0)
        ax.grid(alpha=.2)
        ax.set(xlabel="Optimizer updates", ylabel="Dual score vs seven-day mean", title=title)
    axs[1].legend(fontsize=8, ncol=2)
    fig.suptitle("Archived training and validation trajectories\n"
                 "Solid lines are seed means · shading is the seed range", fontsize=15)
    return save(fig, out, "06_training_validation")


def horizons(out, order, labels, colors):
    import csv
    with (out / "external_development_summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axs = plt.subplots(1, 2, figsize=(11.8, 5.4), layout="constrained")
    for ax, key, ylabel in zip(axs, METRICS, AXES, strict=True):
        for method in order:
            points = sorted((int(r["horizon"]), float(r[key])) for r in rows if r["method"] == method)
            x, y = zip(*points)
            ax.plot(x, y, "o-", linewidth=1.1, ms=3.4, label=labels[method], color=colors[method])
        ax.set(xlabel="Forecast prefix length (h)", ylabel=ylabel, xticks=[6, 12, 24])
        ax.grid(alpha=.2)
    axs[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    fig.suptitle("Forecast horizon and error on exposed development sites\n"
                 "Each point uses the first 6, 12 or 24 forecast hours · seed means", fontsize=15)
    return save(fig, out, "07_forecast_horizons")


def forecasts(out, dev, labels, colors, config):
    fig, axs = plt.subplots(3, 2, figsize=(12.5, 10), layout="constrained")
    x = np.arange(1, 25)
    for ax, (site, case) in zip(axs.flat, dev["predictions"].items()):
        ax.plot(x, case["observed_kwh"], color="#222222", lw=2.2, label="Observed")
        for m in config["examples"]["methods"]:
            arr = np.asarray([r["kwh"] for r in case["predictions"][m]])
            ax.plot(x, arr.mean(axis=0), lw=1.3, color=colors[m], label=labels[m])
            if len(arr) > 1:
                ax.fill_between(x, arr.min(axis=0), arr.max(axis=0), color=colors[m], alpha=.14, lw=0)
        date = datetime.fromtimestamp(case["origin_s"], timezone.utc).strftime("%Y-%m-%d %H:%M")
        ax.set(title=f"{site} · {case['building_id']}\nOrigin {date}", xlabel="Lead time (h)", ylabel="Hourly electricity (kWh)")
        ax.set_xticks([1, 6, 12, 18, 24])
        ax.grid(alpha=.18)
    axs.flat[-1].axis("off")
    handles, names = axs.flat[0].get_legend_handles_labels()
    axs.flat[-1].legend(handles, names, loc="center", frameon=False)
    fig.suptitle("Fixed forecast examples from all exposed development sites\n"
                 "First eligible building by ID · chronological median origin · seed mean and range", fontsize=15)
    return save(fig, out, "08_fixed_forecasts")


def transfer_plot(out, rows, labels):
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 4), sharey=True, layout="constrained")
    for ax, key in zip(axs, RULE_NAMES, strict=True):
        values = [row for row in rows if row["development_metric"] == key]
        y = np.arange(len(values))
        regret = [row["regret_pct"] for row in values]
        ax.barh(y, regret, color=["#49739c", "#168578", "#cf735b"], alpha=.74)
        ax.scatter(regret, y, marker="o", color="#26333e", s=18, zorder=3)
        for yi, value in enumerate(regret):
            ax.annotate(f"{value:.3f}%", (value, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_xlim(-.06 * max(1, max(regret)), 1.36 * max(.05, max(regret)))
        ax.set_yticks(y, [f"{RULE_NAMES[row['rule']]} → {labels[row['choice']]}" for row in values])
        ax.set(xlabel="Increase vs development best (%)", title=RULE_NAMES[key])
        ax.grid(axis="x", alpha=.24)
    axs[0].invert_yaxis()
    fig.suptitle("Transfer of monitor-based choices to exposed development sites\n"
                 "Only the selection rule varies · development best is retrospective", fontsize=14)
    return save(fig, out, "09_selection_transfer")


def timing(out, monitor, order, labels, colors):
    fig, ax = plt.subplots(figsize=(8.6, 5.9), layout="constrained")
    cases = monitor["efficiency"]
    for i, method in enumerate(order):
        vals = [row for row in cases if row["method"] == method]
        values = np.asarray([row["median_batch_ms"] for row in vals])
        ax.plot([values.min(), values.max()], [i, i], color=colors[method], lw=2)
        ax.scatter(values, np.full(len(values), i), color=colors[method], s=25, zorder=3)
        ax.text(values.max() * 1.18, i, vals[0]["backend"], fontsize=8, va="center")
    ax.set_yticks(range(len(order)), [labels[m] for m in order])
    ax.set(xscale="log", xlabel="Median time per batch of 128 origins (ms, log scale)")
    ax.margins(x=.19)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    fig.suptitle("Inference latency on full-monitor inputs\n"
                 "Prebuilt CPU windows to raw kWh CPU output · one point per archived case", fontsize=14)
    return save(fig, out, "10_inference_efficiency")


def draw_all(config, out, monitor, dev, transfer_rows):
    (out / "figures").mkdir()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})
    order = [m["id"] for m in config["methods"]]
    labels = {m["id"]: m["label"] for m in config["methods"]}
    colors = dict(zip(order, COLORS, strict=True))
    return [
        overall(out, dev, order, labels, colors),
        site_heatmap(out, dev, order, labels),
        ranks(out, monitor, dev, order, labels),
        conditions(out, dev, config, labels, "history_scale", "04_scale_conditions", "History-scale effects"),
        conditions(out, dev, config, labels, "building_use", "05_building_use", "Building-use effects"),
        learning(out, monitor, labels, colors),
        horizons(out, order, labels, colors),
        forecasts(out, dev, labels, colors, config),
        transfer_plot(out, transfer_rows, labels),
        timing(out, monitor, order, labels, colors),
    ]
