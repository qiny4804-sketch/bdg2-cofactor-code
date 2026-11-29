"""Draw and explain the matched building and site sensitivity analyses."""

import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from artifact_audit import HERE, METRICS, require
from selection_analysis import RULES

NAMES = {"kwh_rmse": "Macro RMSE (kWh)", "normalized_rmse": "Normalized macro RMSE", "dual_score": "Dual score"}
LEVELS = {0: "Full", 1: "Drop 1 site", 2: "Drop 2 sites"}


def graphics(config):
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / "artifact_cache" / "matplotlib"))
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        sys.path.append(str(Path(config["rendering"]["fallback_site_packages"])))
        import matplotlib
    require(matplotlib.__version__ == config["rendering"]["matplotlib_version"], "Unmatched report renderer")
    matplotlib.use("Agg")
    matplotlib.set_loglevel("warning")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.axisbelow": True,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    return plt


def export(plt, fig, out, name):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{extension}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def publication_summary(concentration, development, conditions, pairs, transfer, config):
    leaders = [r for r in development if r["rank"] == 1]
    dev_counts = {metric: {
        scope: dict(Counter(row["method"] for row in leaders if row["scope"] == scope and row["metric"] == metric))
        for scope in ("all", "site", "building")} for metric in METRICS}
    dev_full = {row["metric"]: row["method"] for row in leaders if row["scope"] == "all"}
    support = {}
    for contrast in config["contrasts"]:
        cohort = [r for r in conditions if r["contrast"] == contrast["id"]]
        matrix = {(r["site_id"], r["scale_group"], r["metric"]): r for r in cohort}
        relevant = {}
        for scale in config["groups"]["labels"]:
            for metric in METRICS:
                rows = [r for r in cohort if r["metric"] == metric and r["scale_group"] == scale and r["eligible"]
                        and r["effect_pct"] is not None]
                all_paired = [
                    r for r in rows if all(q["paired_difference"] < 0 for q in pairs if q["contrast"] == contrast["id"]
                                           and q["site_id"] == r["site_id"] and q["scale_group"] == scale
                                           and q["metric"] == metric)
                ] if contrast["paired_seeds"] else []
                relevant[f"{scale}_{metric}"] = {
                    "sites": len(rows), "improved": sum(r["effect_pct"] < 0 for r in rows),
                    "all_paired_seeds_improved": len(all_paired) if contrast["paired_seeds"] else None,
                    "range_pct": [min(r["effect_pct"] for r in rows), max(r["effect_pct"] for r in rows)] if rows else None,
                }
        slope = {}
        for metric in METRICS:
            available = []
            for site in config["dev_sites"]:
                low, high = (matrix[site, group, metric] for group in ("Low", "High"))
                if all(r["eligible"] and r["effect_pct"] is not None for r in (low, high)):
                    available.append({"site": site, "low_minus_high_pp": low["effect_pct"] - high["effect_pct"]})
            slope[metric] = available
        support[contrast["id"]] = {"strata": relevant, "within_site_low_minus_high": slope}
    monitor = {}
    for count in config["primary_omissions"] + config["secondary_omissions"]:
        monitor[str(count)] = {}
        for rule in RULES:
            rowset = [r for r in transfer if r["omissions"] == count and r["selector"] == rule]
            picks = [r for r in rowset if r["development_metric"] == rule]
            monitor[str(count)][rule] = {
                "counts": dict(Counter(r["selected_method"] for r in picks)),
                "worst_development_regret_pct": {m: max(r["regret_pct"] for r in rowset if r["development_metric"] == m)
                                                for m in RULES},
            }
    return {"development_leader_counts": dev_counts, "development_leaders": dev_full, "scale_stability": support,
            "focus_concentration": [r for r in concentration if r["method"] == config["focus_method"]],
            "monitor_stability": monitor, "final_test_loaded": False, "new_fits": 0}


def draw_figures(plt, out, labels, concentration, conditions, summary, config):
    out.mkdir()
    fig, axs = plt.subplots(1, 2, sharey=True, figsize=(11.7, 6.2), layout="constrained")
    names = list(labels)
    y = np.arange(len(names))
    for ax, metric in zip(axs, METRICS, strict=True):
        records = {r["method"]: r for r in concentration if r["metric"] == metric and r["horizon"] == config["horizon"]}
        building = np.array([records[m]["building_fraction"] * 100 for m in names])
        site = np.array([records[m]["site_fraction"] * 100 for m in names])
        ax.barh(y, building, color="#a14342", label="Largest building")
        ax.barh(y, site - building, left=building, color="#e1a276", label="Other buildings in its site")
        ax.barh(y, 100 - site, left=site, color="#567f94", label="Other sites")
        ax.set(yticks=y, yticklabels=[labels[m] for m in names], title=NAMES[metric], xlim=(0, 100),
               xlabel="Share of the original macro RMSE (%)")
        ax.grid(axis="x", alpha=.2)
    axs[0].invert_yaxis()
    axs[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Building contributions to 24 h error on exposed development sites"
                 "\nAll buildings contribute to the original scores", fontsize=14)
    export(plt, fig, out, "01_error_concentration")

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True, layout="constrained")
    colors = dict(zip(names, plt.get_cmap("tab20")(np.linspace(0, 1, len(names))), strict=True))
    scopes = ("all", "site", "building")
    totals = (1, len(config["dev_sites"]), 441)
    for ax, metric in zip(axs, METRICS, strict=True):
        left = np.zeros(3)
        groups = summary["development_leader_counts"][metric]
        for method, label in labels.items():
            counts = [groups[scope].get(method, 0) for scope in scopes]
            if any(counts):
                width = np.array(counts) / totals * 100
                ax.barh(range(3), width, left=left, color=colors[method], label=label)
                for row, n in enumerate(counts):
                    if width[row] >= 10:
                        ax.text(left[row] + width[row] / 2, row, f"{n}/{totals[row]}", ha="center", va="center")
                left += width
        ax.set(title=NAMES[metric], xlim=(0, 100), xlabel="Scenarios where method ranked first (%)",
               yticks=range(3), yticklabels=["All buildings", "Drop one site", "Drop one building"])
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), fontsize=8, frameon=False)
        ax.grid(axis="x", alpha=.2)
    axs[0].invert_yaxis()
    fig.suptitle("Development rank stability under exhaustive deletions"
                 "\nDeletion results are diagnostics of the original population", fontsize=14)
    export(plt, fig, out, "02_development_rank_stability")

    fig, axs = plt.subplots(len(config["contrasts"]), 2, figsize=(12, 10.6), layout="constrained")
    for r, contrast in enumerate(config["contrasts"]):
        for col, metric in enumerate(METRICS):
            ax = axs[r, col]
            cell = {(x["site_id"], x["scale_group"]): x for x in conditions if x["metric"] == metric
                    and x["contrast"] == contrast["id"]}
            sites, groups = config["dev_sites"], config["groups"]["labels"]
            values = np.array([[cell[s, g]["effect_pct"] for g in groups] for s in sites], dtype=float)
            limit = max(1., np.nanmax(np.abs(values)))
            img = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
            for i, site in enumerate(sites):
                for j, group in enumerate(groups):
                    item = cell[site, group]
                    value = item["effect_pct"]
                    text = "NA" if value is None else f"{value:+.2f}%"
                    support = f"n={item['n_buildings']}" + ("" if item["eligible"] else " *")
                    ax.text(j, i, f"{text}\n{support}", fontsize=8.5, ha="center", va="center",
                            color="white" if value is not None and abs(value) > .61 * limit else "#182333")
            ax.set(yticks=range(len(sites)), yticklabels=sites, xticks=range(3), xticklabels=groups)
            ax.set_title(f"{labels[contrast['candidate']]} vs {labels[contrast['reference']]} · {NAMES[metric]}", fontsize=9)
            fig.colorbar(img, ax=ax, shrink=.75, label="Error change (%)")
    fig.suptitle("Forecast contrasts within each site and observed load group"
                 "\nNegative values favor the first method · * fewer than 10 buildings", fontsize=14)
    export(plt, fig, out, "03_site_scale_robustness")

    fig, axs = plt.subplots(1, 3, figsize=(13.1, 4.2), sharey=True, layout="constrained")
    for ax, rule in zip(axs, RULES, strict=True):
        counts = [summary["monitor_stability"][str(n)][rule]["counts"] for n in LEVELS]
        left = np.zeros(3)
        for method in labels:
            width = np.array([b.get(method, 0) for b in counts])
            if width.any():
                ax.barh(range(3), width, left=left, color=colors[method], label=labels[method])
                for i, n in enumerate(width):
                    if n:
                        ax.text(left[i] + n / 2, i, str(n), ha="center", va="center", fontsize=9)
                left += width
        ax.set(title=NAMES[rule], xlabel="Monitor subsets", yticks=range(3), yticklabels=list(LEVELS.values()))
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), fontsize=8, frameon=False)
        ax.grid(axis="x", alpha=.25)
    axs[0].invert_yaxis()
    fig.suptitle("Global selection under changes in monitor site coverage"
                 "\nFixed weights and methods · labels show counts", fontsize=14)
    export(plt, fig, out, "04_monitor_site_composition")


def report(config, out, summary, verified_fit, inherited_figures):
    labels = {m["id"]: m["label"] for m in config["methods"]}
    focus = labels[config["focus_method"]]
    lines = [
        "# EXP136 跨建筑负荷预测稳健性实证",
        "",
        "分析复用 EXP135 通过核验的 14 个方法和 34 个锁定实例。"
        " 本轮的所有删除情形都用于敏感性分析，主表继续使用完整开发集。"
        " 开发五站均已暴露，完整 monitor 曾参与各神经实例的历史选权。"
        " 最终三站封存，本轮新增训练与预测为零。",
        "",
        "## RQ1 误差集中与排名稳定性",
        "",
        f"对 {focus}，最大单栋建筑对原始宏 RMSE 的加权贡献在三个时域如下。"
        " 占比基于站点等权、站内建筑等权，随误差尺度和时域而变。",
        "",
        "| 时域 | 指标 | 主要贡献建筑 | 建筑占比 | 该站占比 |",
        "| ---: | --- | --- | ---: | ---: |",
    ]
    for r in summary["focus_concentration"]:
        lines.append(f"| {r['horizon']} h | {NAMES[r['metric']]} | {r['building_id']} | "
                     f"{100*r['building_fraction']:.2f}% | {100*r['site_fraction']:.2f}% |")
    lines.extend(["", "| 指标 | 完整开发最佳 | 逐一删除一个站点 | 逐一删除一栋建筑 |",
                  "| --- | --- | --- | --- |"])
    for metric, counts in summary["development_leader_counts"].items():
        text = ["、".join(f"{labels[m]} {n}/{limit}" for m, n in counts[scope].items())
                for scope, limit in (("site", len(config["dev_sites"])), ("building", 441))]
        lines.append(f"| {NAMES[metric]} | {labels[summary['development_leaders'][metric]]} | {text[0]} | {text[1]} |")
    window = summary["window_diagnostic"]
    lines.extend([
        "",
        f"对 {window['building_id']} 的原始开发缓存和三组固定预测复算，"
        f"该建筑共有 {window['origins']} 个预测窗口，其中 {window['scale_floor_origins']} 个的历史尺度等于 1 kWh。"
        f" 这些窗口占该建筑归一化平方误差的 {100*window['scale_floor_squared_error_share']:.2f}%。"
        f" 最大单个归一化误差项为第 {window['largest_error_horizon']} 小时，"
        f"观测目标为 {window['largest_error_target_kwh']:.3f} kWh，"
        f"该窗口的 168 h 历史均值为 {window['largest_origin_history_kwh_mean']:.4f} kWh，"
        f"该项占建筑归一化平方误差的 {100*window['largest_origin_hour_error_share']:.2f}%。"
        " 结论限于缓存核验，保留该建筑全部窗口。 [窗口核验](window_diagnostic.json)",
        "", "## RQ2 尺度条件在站点内的稳定性", "",
        f"历史尺度切点为 {verified_fit[0]:.4f} 和 {verified_fit[1]:.4f} kWh，来自拟合建筑。"
        " 每个站点与尺度交叉组至少有 10 栋建筑才计入方向汇总。"
        " 全部组和种子结果仍列在 CSV，模型间 seed SD 与留出站点差异承担不同解释。",
        "", "| 对照 | 尺度组 | kWh 改善站点数 | nRMSE 改善站点数 |",
        "| --- | --- | ---: | ---: |",
    ])
    for profile in config["contrasts"]:
        content = summary["scale_stability"][profile["id"]]["strata"]
        for group in config["groups"]["labels"]:
            a, b = (content[f"{group}_{m}"] for m in METRICS)
            label = f"{labels[profile['candidate']]} vs {labels[profile['reference']]}"
            lines.append(f"| {label} | {group} | {a['improved']}/{a['sites']} | {b['improved']}/{b['sites']} |")
    lines.extend([
        "",
        "这里每个站点单独比较相同建筑。对两个有匹配训练序列的对照，留存全部种子差值和全种子改善计数。"
        " 逐站规模差异属于观察性结果。",
        "",
        "## RQ3 监控站点构成与全局选型",
        "",
        "完整、删除一个站、删除两个站使用同一批历史权重。双指标在各子集中以同一子集的七日均值为锚点。"
        " 演算在读取开发表之前锁定。子集之间共享站点与模型，这里的次数描述枚举敏感性。",
        "",
        "| monitor 范围 | 规则 | 选中次数 | 开发 kWh 最大代价 | 开发 nRMSE 最大代价 |",
        "| --- | --- | --- | ---: | ---: |",
    ])
    for size, by_rule in summary["monitor_stability"].items():
        for rule, record in by_rule.items():
            methods = "、".join(f"{labels[m]} × {n}" for m, n in record["counts"].items())
            costs = record["worst_development_regret_pct"]
            lines.append(f"| {LEVELS[int(size)]} | {NAMES[rule]} | {methods} | "
                         f"{costs['kwh_rmse']:.3f}% | {costs['normalized_rmse']:.3f}% |")
    lines.extend([
        "",
        "开发代价以相同候选集的开发回顾性最优为参照。"
        " 逐站预测差异、分层方向及聚合指标集中度可以用于论文的实证解释。"
        " 不同 monitor 规则的独立迁移效果仍有待封存站证据。",
        "",
        "## 英文结果图",
        "",
    ])
    figures = {
        "01_error_concentration": ("误差来源", "区分最大建筑、该站其他建筑和其他站的原始指标贡献。"),
        "02_development_rank_stability": ("排名敏感性", "比较全数据及全部逐站、逐建筑删除情形的第一名。"),
        "03_site_scale_robustness": ("站内尺度效应", "保留低支持与退步格子，每一格标注建筑数。"),
        "04_monitor_site_composition": ("监控站点构成", "显示三项规则与全部固定省略情形下的选中次数。"),
    }
    for stem, (title, note) in figures.items():
        lines.extend([f"### {title}", "", f"![{title}](figures/{stem}.png)", "",
                      f"{note} [PDF](figures/{stem}.pdf) · [SVG](figures/{stem}.svg)", ""])
    for title, path in inherited_figures:
        lines.extend([f"### {title}", "", f"![{title}]({os.path.relpath(path, out).replace(os.sep, '/')})", "",
                      "引用 EXP135 冻结原图。", ""])
    lines.extend([
        "[锁定规则](composition_lock.json) · [输入核验](input_receipt.json) · [逐建筑贡献](building_contributions.csv) · "
        "[删除敏感性](development_perturbations.csv) · [分层配对差值](site_scale_pairs.csv) · [选型迁移全表](monitor_transfer.csv)",
    ])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
