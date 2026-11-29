"""Render scores, paired site differences and fixed-sample forecasts."""

import os
import sys
from pathlib import Path
from statistics import mean

import numpy as np

from artifact_audit import HERE, METRICS, require
from evaluate import EXAMPLES

METRIC_TEXT = {"kwh_rmse": "Macro RMSE (kWh)", "normalized_rmse": "Normalized macro RMSE", "dual_score": "Dual score"}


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


def save(plt, fig, path, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path / f"{name}.{ext}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(config, out, summary, examples, floors, formal):
    plt = plotting(config)
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    labels = {m["id"]: m["label"] for m in config["methods"]}
    keys = list(labels)
    title = "Independent held-out sites" if formal else "Exposed development rehearsal"
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 6.6), sharey=True, layout="constrained")
    for ax, key in zip(axs, METRICS, strict=True):
        for i, m in enumerate(keys):
            row = summary["method_24h"][m]
            ax.errorbar(row[key], i, xerr=row[key + "_seed_sd"], fmt="o", capsize=3,
                        color="#ad4e5c" if m == "fredf_context" else "#51758b")
        ax.set(yticks=range(len(keys)), yticklabels=list(labels.values()), xlabel=METRIC_TEXT[key])
        ax.grid(axis="x", alpha=.23)
    axs[0].invert_yaxis()
    fig.suptitle(f"24 h forecast comparison · {title}\nSeed means and sample standard deviations", fontsize=14)
    save(plt, fig, folder, "01_overall_forecast_errors")

    site = summary["site_differences"]
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.1), sharey=True, layout="constrained")
    for ax, key in zip(axs, METRICS, strict=True):
        values = [r[key + "_difference"] for r in site]
        ax.barh(range(len(site)), values, color=["#288473" if v < 0 else "#bd6a55" for v in values])
        ax.set(yticks=range(len(site)), yticklabels=[r["site_id"] for r in site], xlabel=METRIC_TEXT[key] + " difference")
        ax.axvline(0, color="#25323a", lw=.8)
        ax.grid(axis="x", alpha=.21)
    axs[0].invert_yaxis()
    fig.suptitle(f"Context + FreDF minus matched Context · {title}\nNegative values indicate a lower error", fontsize=14)
    save(plt, fig, folder, "02_paired_site_differences")

    nrows = (len(examples) + 2) // 2
    fig, axs = plt.subplots(nrows, 2, figsize=(12, 3.45 * nrows), layout="constrained", squeeze=False)
    colors = ("#667782", "#47759c", "#168578", "#c76256", "#9c4f89")
    for ax, (location, item) in zip(axs.flat, examples.items()):
        x = range(1, 25)
        ax.plot(x, item["observed_kwh"], color="#222222", linewidth=2, label="Observed")
        for model, c in zip(EXAMPLES, colors, strict=True):
            values = np.asarray(item["methods"][model])
            ax.plot(x, values.mean(axis=0), color=c, label=labels[model], linewidth=1.3)
            if len(values) > 1:
                ax.fill_between(x, values.min(axis=0), values.max(axis=0), color=c, alpha=.14, lw=0)
        ax.set(title=f"{location} · {item['building_id']}\nOrigin {item['origin']}", xlabel="Forecast lead (h)",
               ylabel="Hourly electricity (kWh)", xticks=[1, 6, 12, 18, 24])
        ax.grid(alpha=.18)
    for ax in list(axs.flat)[len(examples):]:
        ax.axis("off")
    axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.suptitle(f"Fixed rolling-origin examples · {title}\nFirst eligible building · temporal median · seed mean and range", fontsize=14)
    save(plt, fig, folder, "03_fixed_rolling_examples")

    ranks = []
    for f in config["floors_kwh"]:
        rows = [r for r in floors if r["floor_kwh"] == f]
        means = {m: mean(r["normalized_rmse"] for r in rows if r["method"] == m) for m in keys}
        order = sorted(keys, key=lambda m: (means[m], m))
        ranks.append([order.index(m) + 1 for m in keys])
    levels = np.array(ranks).T
    fig, ax = plt.subplots(figsize=(9.2, 6.3), layout="constrained")
    ax.imshow(levels, cmap="Blues_r", vmin=1, vmax=len(keys), aspect="auto")
    for i, j in np.ndindex(levels.shape):
        ax.text(j, i, str(levels[i, j]), color="white" if levels[i, j] < 6 else "#252626", ha="center", va="center")
    ax.set(xticks=range(len(config["floors_kwh"])), xticklabels=config["floors_kwh"],
           yticks=range(len(keys)), yticklabels=list(labels.values()), xlabel="Normalization floor (kWh)")
    fig.suptitle(f"Rank sensitivity to the fixed normalization floors\n{title} · rank 1 represents the lowest error", fontsize=14)
    save(plt, fig, folder, "04_floor_rank_sensitivity")


def write_report(config, out, summary, curves, formal):
    label = {m["id"]: m["label"] for m in config["methods"]}
    measurements = summary["results"]
    site = summary["support"]
    title = "首次独立站点终测" if formal else "原始数据重建和终测入口预检"
    verdict = "达到预定方向判据" if measurements["primary_supported"] else "未达到预定方向判据"
    text = [
        f"# EXP139 {title}", "",
        f"使用 EXP138 冻结的 14 个方法、34 组权重或基线规则。覆盖 {len(site)} 站、"
        f"{sum(s['n_eligible'] for s in site)} 栋合格建筑和 {sum(s['n_origins'] for s in site):,} 个预测窗口。"
        "源 CSV 仅将本轮分区及 2017 年的目标计量数值转换，训练与参数选择沿用历史锁。", "",
        "## 主方向和公平对照", "",
        f"Context + FreDF 对同骨干 Context 的 24 h 原单位宏 RMSE 变化为 "
        f"{measurements['primary_aggregate_kwh_change_pct']:+.3f}%。"
        f" {measurements['site_improvements']}/{len(site)} 个站点降低，"
        f"{measurements['paired_seed_improvements']}/3 个匹配种子降低。"
        + (f" 本次正式结果{verdict}。" if formal else " 此处属于已暴露开发预检。"),
        "",
        "| 方法 | 原单位宏 RMSE (kWh) | 归一化宏 RMSE |", "| --- | ---: | ---: |",
    ]
    for m in config["methods"]:
        result = measurements["method_24h"][m["id"]]
        text.append(f"| {m['label']} | {result['kwh_rmse']:.6f} | {result['normalized_rmse']:.6f} |")
    text.extend(["", "| 站点 | 合格建筑 | 窗口 | FreDF 减 Context 原单位 (kWh) |",
                 "| --- | ---: | ---: | ---: |"])
    for s, diff in zip(site, measurements["site_differences"], strict=True):
        text.append(f"| {s['site_id']} | {s['n_eligible']} | {s['n_origins']} | {diff['kwh_rmse_difference']:+.6f} |")
    text.extend(["", "## 分层和冻结选型", "",
                 "| 指标 | 选中模型排名 | 回顾性最优 | 选择代价 |", "| --- | ---: | --- | ---: |"])
    for row in measurements["selection_transfer"]:
        if row["scope"] == "Overall":
            text.append(f"| {METRIC_TEXT[row['metric']]} | {row['retrospective_rank']} | {label[row['retrospective_best']]} | "
                        f"{row['regret_pct']:.3f}% |")
    text.extend(["", "需有至少 10 栋建筑的站点和尺度交叉组才纳入方向汇总。"
                 "全组、低支持、阶次差异及不利站点均保留。", "",
                 "[范围与样本准入](population.csv) · [权重锁](selection_lock.json) · [各站及聚合选型代价](selection_transfer.csv) · "
                 "[站内规模效应](scale_effects.csv) · [低高尺度方向](scale_low_vs_high.csv) · [逐建筑贡献](building_contributions.csv)", "",
                 "## 英文结果图", ""])
    for stem, name, caption in (
        ("01_overall_forecast_errors", "总体公平比较", "各模型同窗口计分，误差条是种子样本标准差。"),
        ("02_paired_site_differences", "同骨干逐站差值", "负数代表 FreDF 的误差低于 Context。"),
        ("03_fixed_rolling_examples", "真实值和固定预测曲线", "沿用建筑标识与时间中位规则；阴影为种子范围。"),
        ("04_floor_rank_sensitivity", "六档分母敏感性", "完整样本上的各档归一化排名。"),
    ):
        text.extend([f"### {name}", "", f"![{name}](figures/{stem}.png)", "",
                     f"{caption} [PDF](figures/{stem}.pdf) · [SVG](figures/{stem}.svg)", ""])
    text.extend(["### 既有训练验证曲线", "",
                 f"![历史训练和监控]( {os.path.relpath(curves, out).replace(os.sep, '/')} )".replace("]( ", "](").replace(" )", ")"),
                 "", "该图引用冻结 EXP135 历史训练记录。本轮没有新增训练。", "",
                 "只有三个预定最终站。方向一致性以这三个站和已锁定种子报告。"])
    (out / "REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")
