"""English figures for the nonnegative-output audit."""

import os
import sys
from pathlib import Path

import numpy as np

from artifact_audit import HERE, METRICS, read, require

os.environ.setdefault("MPLCONFIGDIR", str(HERE / "artifact_cache" / "matplotlib"))
render = read(HERE / "config.json")["rendering"]
try:
    import matplotlib
except ModuleNotFoundError as error:
    if error.name != "matplotlib":
        raise
    sys.path.append(render["fallback_site_packages"])
    import matplotlib
require(matplotlib.__version__ == render["matplotlib_version"], "Unexpected Matplotlib version")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none"})

COLORS = ("#226684", "#a34f3e")
UNITS = ("Macro RMSE (kWh)", "Normalized macro RMSE")


def save(fig, out, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_negatives(out, plan, summary, labels):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    sites = ["Overall", "Bobcat", "Lamb", "Peacock"]
    y = np.arange(len(sites))
    for i, (method, color) in enumerate(zip(plan["focus"], COLORS, strict=True)):
        rows = [summary["archived_negative_rates"][method][site] for site in sites]
        avg = np.array([row["mean_pct"] for row in rows])
        ranges = [avg - [r["min_pct"] for r in rows], [r["max_pct"] for r in rows] - avg]
        ax.errorbar(avg, y + (-.14 if i == 0 else .14), xerr=ranges, fmt="o" if i == 0 else "s", capsize=4,
                    color=color, label=labels[method])
    ax.set(yticks=y, yticklabels=sites, xlim=(-.7, 29), xlabel="Hourly forecasts below 0 kWh (%)",
           title="Archived held-out predictions · 24 h horizon\nSeed means and ranges, with no output transformation")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower right")
    save(fig, out, "01_heldout_negative_rates")


def plot_development(out, plan, summary, labels):
    methods = [m["id"] for m in plan["methods"]]
    tab = summary["dev_method_24h"]
    y = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True, layout="constrained")
    for ax, metric, unit in zip(axes, METRICS, UNITS, strict=True):
        original = np.array([tab[m][f"original_{metric}"] for m in methods])
        projected = np.array([tab[m][f"projected_{metric}"] for m in methods])
        relative = 100 * (projected - original) / original
        ax.barh(y, relative, color=[COLORS[1] if m == plan["focus"][1] else COLORS[0] for m in methods])
        ax.axvline(0, color="#333333", lw=.8)
        ax.set(yticks=y, yticklabels=[labels[m] for m in methods], xlabel="Change after applying max(forecast, 0) (%)", title=unit)
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Fixed zero projection on five exposed development sites\n24 h forecasts, mean across seeds where applicable")
    save(fig, out, "02_development_projection")


def plot_examples(out, plan, examples, labels):
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True, layout="constrained")
    leads = np.arange(1, 25)
    focus = plan["focus"][1]
    for ax, example in zip(axes.flat, examples):
        ax.plot(leads, example["observed"], color="#111111", lw=1.8, label="Observed")
        reference = next(r for r in example["forecasts"] if r["method"] == "weekly_seasonal")
        ax.plot(leads, reference["original"], color="#747474", lw=1.2, label="Weekly seasonal")
        for mode, line in (("original", "-"), ("projected", "--")):
            arr = np.array([r[mode] for r in example["forecasts"] if r["method"] == focus])
            ax.fill_between(leads, arr.min(axis=0), arr.max(axis=0), color=COLORS[mode == "projected"], alpha=.09)
            ax.plot(leads, arr.mean(axis=0), line, color=COLORS[mode == "projected"], lw=1.4,
                    label=f"{labels[focus]} {mode}")
        ax.set(title=f"{example['building']}\nOrigin {example['origin'].replace('T', ' ')}", ylabel="Hourly electricity (kWh)",
               xticks=[1, 6, 12, 18, 24], xlabel="Forecast lead (h)")
        ax.grid(alpha=.15)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.suptitle("Fixed development examples · First eligible building and earlier median origin\nSeed means with shaded seed ranges")
    save(fig, out, "03_development_fixed_examples")


def figures_and_report(out, plan, summary, examples):
    directory = out / "figures"
    directory.mkdir()
    labels = {m["id"]: m["label"] for m in plan["methods"]}
    plot_negatives(directory, plan, summary, labels)
    plot_development(directory, plan, summary, labels)
    plot_examples(directory, plan, examples, labels)
    body = ["# EXP140 预测非负性审计与开发集敏感性", "",
            "开发集在相同 34 组历史预测上比较原输出和统一截零输出。终测部分为已冻结预测的事后诊断，负值比例按预测点计，权重敏感性由既有逐站分数计算。", "",
            "| 开发集方法 | 原单位原输出 | 原单位截零 | 归一化原输出 | 归一化截零 |",
            "| --- | ---: | ---: | ---: | ---: |"]
    table = summary["dev_method_24h"]
    for method, values in table.items():
        cols = [f"{values[f'{state}_{key}']:.6f}" for key in METRICS for state in ("original", "projected")]
        body.append("| " + " | ".join([labels[method], *cols]) + " |")
    body.extend(["", "[开发集全部种子](development_case_scores.csv) · [原与截零排名](development_method_scores.csv) · [终测负值计数](heldout_negative_counts.csv) · [终测权重敏感性](heldout_weight_sensitivity.csv)", ""])
    for name, alt, explanation in (
        ("01_heldout_negative_rates", "原终测预测的负值比例", "每组点为三个种子均值，横线为三种子范围。总体以所有小时预测点为分母。"),
        ("02_development_projection", "开发集统一截零的误差变化", "条形为每种方法截零前后的相对变化。标签均非负时，平方误差的点级收益由投影性质保证。"),
        ("03_development_fixed_examples", "固定开发样例的真实值与预测", "按站点字典序首栋合格建筑和较早时间中位起点选取，图中线和阴影分别为种子均值与范围。"),
    ):
        body.extend([f"![{alt}](figures/{name}.png)", "", f"{explanation} [PDF](figures/{name}.pdf) · [SVG](figures/{name}.svg)", ""])
    (Path(out) / "REPORT.md").write_text("\n".join(body), encoding="utf-8")
