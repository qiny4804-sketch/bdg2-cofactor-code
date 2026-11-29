"""Render audited replay evidence on the exposed development population."""

import os
import sys
from pathlib import Path
from statistics import mean

import numpy as np

from artifact_audit import HERE, METRICS, require
from metrics import seed_summary

METHODS_TO_PLOT = ("weekly_seasonal", "ridge_balanced", "context_huber", "fredf_context", "tide")
AXIS = ("24 h macro RMSE (kWh)", "24 h normalized macro RMSE")


def plotting(config):
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / "artifact_cache" / "matplotlib"))
    try:
        import matplotlib
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        sys.path.append(str(Path(config["rendering"]["fallback_site_packages"])))
        import matplotlib
    require(matplotlib.__version__ == config["rendering"]["matplotlib_version"], "Unexpected Matplotlib")
    matplotlib.use("Agg")
    matplotlib.set_loglevel("warning")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    return plt


def save(plt, figure, folder, name):
    for extension in ("png", "pdf", "svg"):
        figure.savefig(folder / f"{name}.{extension}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def figures(config, out, metrics, examples):
    labels = {m["id"]: m["label"] for m in config["methods"]}
    plt = plotting(config)
    folder = out / "figures"
    folder.mkdir()
    methods = list(labels)
    total = {r["method"]: r for r in seed_summary([r for r in metrics if r["horizon"] == 24], ("method",))}
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11.5, 6.4), layout="constrained")
    for ax, key, title in zip(axes, METRICS, AXIS, strict=True):
        for i, method in enumerate(methods):
            row = total[method]
            ax.errorbar(row[key], i, xerr=row[key + "_seed_sd"], fmt="o", capsize=3,
                        color="#a34256" if method == "fredf_context" else "#51758b")
        ax.set(yticks=range(len(methods)), yticklabels=list(labels.values()), xlabel=title)
        ax.grid(axis="x", alpha=.24)
    axes[0].invert_yaxis()
    fig.suptitle("Full prediction replay on exposed development buildings\nSeed means and sample standard deviations", fontsize=14)
    save(plt, fig, folder, "01_replayed_development_scores")

    fig, axes = plt.subplots(3, 2, figsize=(12, 9.7), layout="constrained")
    colors = ("#627583", "#4d76a2", "#168578", "#ca6755", "#a64d89")
    x = np.arange(1, 25)
    for ax, (site, row) in zip(axes.flat, examples.items()):
        ax.plot(x, row["observed_kwh"], color="#222222", lw=2, label="Observed")
        for method, color in zip(METHODS_TO_PLOT, colors, strict=True):
            forecasts = np.asarray(row["cases"][method])
            ax.plot(x, forecasts.mean(axis=0), lw=1.3, color=color, label=labels[method])
            if len(forecasts) > 1:
                ax.fill_between(x, forecasts.min(axis=0), forecasts.max(axis=0), color=color, alpha=.13, lw=0)
        ax.set(title=f"{site} · {row['building_id']}\nOrigin {row['origin']}", xlabel="Forecast lead (h)",
               ylabel="Hourly electricity (kWh)", xticks=[1, 6, 12, 18, 24])
        ax.grid(alpha=.18)
    handles, names = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles, names, loc="center", frameon=False)
    fig.suptitle("Fixed development examples from reloaded models\nFirst building ID · earlier median origin · seed mean and range", fontsize=14)
    save(plt, fig, folder, "02_replayed_fixed_examples")


def evidence(config, metrics, sites):
    p = config["primary_evaluation"]
    rows = [r for r in metrics if r["horizon"] == 24]
    scores = {r["method"]: r for r in seed_summary(rows, ("method",))}
    a, b = p["focus"], p["matched_reference"]
    raw, linear = p["primary_metric"], p["linear_reference"]
    pairs = []
    by_seed = {(r["method"], r["seed"]): r for r in rows}
    for seed in (58, 59, 60):
        pairs.append({"seed": seed, **{key + "_difference": by_seed[a, seed][key] - by_seed[b, seed][key] for key in METRICS}})
    sd = {(r["method"], r["site_id"]): r for r in seed_summary([r for r in sites if r["horizon"] == 24],
                                                                ("method", "site_id"))}
    site_deltas = {s: sd[a, s][raw] - sd[b, s][raw] for s in config["sites_dev"]}
    return {"primary_rehearsal_effect_pct": 100 * (scores[a][raw] / scores[b][raw] - 1),
            "context_vs_linear_pct": 100 * (scores[b][raw] / scores[linear][raw] - 1),
            "paired_seeds": pairs, "per_site_difference_kwh": site_deltas,
            "dev_rank_of_monitor_selection": {key: sorted(scores, key=lambda m: (scores[m][key], m)).index(a) + 1
                                             for key in METRICS}}


def write_report(config, out, summary, upstream_curves):
    n = summary["cases"]
    evidence = summary["diagnostic_on_exposed_development"]
    site_count = sum(v < 0 for v in evidence["per_site_difference_kwh"].values())
    text = [
        "# EXP138 独立验证前的全量推理预演", "",
        "用已暴露的五个开发站验证真实模型载入、特征组装、原单位预测、统计与封存逻辑。"
        "本轮原有预测作等价性参考，独立测试站继续封存。", "",
        f"完整重载 {n} 个冻结实例，逐一复算 {summary['origins']:,} 个窗口的 24 小时预测。"
        f" 共比较 {summary['hourly_values']:,} 个预测值，{summary['bit_exact_cases']}/{n} 个实例逐位一致，"
        f"最大绝对偏差 {summary['max_difference_kwh']:.6g} kWh。"
        "每个实例均保存来源与重放数组 SHA-256。", "",
        "## 开发集复现结果", "",
        f"Context + FreDF 相对同骨干 Context 的 24 小时原单位宏 RMSE 变化为 "
        f"{evidence['primary_rehearsal_effect_pct']:+.3f}%，{site_count}/{len(evidence['per_site_difference_kwh'])} 个站点改善。"
        f"Context 对 Balanced Ridge 的变化为 {evidence['context_vs_linear_pct']:+.3f}%。"
        "这些数值复现历史暴露开发集，供校验后续计算和展示链路。", "",
        "![全量复现开发评分](figures/01_replayed_development_scores.png)", "",
        "点为方法各种子的均值，误差条为种子样本标准差。 [PDF](figures/01_replayed_development_scores.pdf) · "
        "[SVG](figures/01_replayed_development_scores.svg)", "",
        "![固定样本实测和重放预测](figures/02_replayed_fixed_examples.png)", "",
        "每个站按建筑标识符和时间中位选取固定样本，图中保留条件差异及预测误差。 [PDF](figures/02_replayed_fixed_examples.pdf) · "
        "[SVG](figures/02_replayed_fixed_examples.svg)", "",
        "### 已核验的训练与验证曲线",
        "",
        f"![历史训练验证轨迹]({os.path.relpath(upstream_curves, out).replace(os.sep, '/')})", "",
        "该曲线引自冻结的 EXP135，本轮新增训练为零。", "",
        "## 独立验证预提交", "",
        "已登记比较集、权重、主次指标、支持条件、方向判据、敏感性展示与停止规则。"
        "本轮执行入口仅开放已暴露开发缓存。最终样本的来源哈希及正式运行须在获得授权后另行锁定。", "",
        "[独立验证方案](../../FINAL_VALIDATION_PLAN.md) · [权重与研究主张预提交](selection_lock.json) · "
        "[全量重放证据](replay_receipts.json) · [逐站结果](site_metrics.csv) · [尺度交叉结果](scale_slices.csv)",
    ]
    (out / "REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")
