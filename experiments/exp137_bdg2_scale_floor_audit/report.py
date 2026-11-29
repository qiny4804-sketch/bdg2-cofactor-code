"""Export the source trace and normalization sensitivity evidence."""

import os
import sys
from pathlib import Path
from statistics import mean

import numpy as np

from artifact_audit import HERE, require


def graphics(config):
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

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.axisbelow": True, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    return plt


def save(plt, figure, out, name):
    for extension in ("png", "pdf", "svg"):
        figure.savefig(out / f"{name}.{extension}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def summarize(floors, monitor, dev, scores, choices, transfer_rows, config):
    output = []
    for floor in floors:
        key = str(floor)
        chosen = choices[key]["normalized_rmse"]
        selected = next(r for r in transfer_rows if r["floor_kwh"] == floor and
                        r["selector"] == "normalized_rmse" and r["metric"] == "normalized_rmse")
        focus = [r for r in scores if r["floor_kwh"] == floor and r["method"] == config["focus_method"]]
        output.append({"floor_kwh": floor, "monitor_winner_raw": choices[key]["kwh_rmse"],
                       "monitor_winner_norm": chosen, "monitor_winner_dual": choices[key]["dual_score"],
                       "dev_winner_norm": dev[key]["normalized_rmse"][0]["method"],
                       "dev_norm_rank_of_monitor_norm_choice": selected["development_rank"],
                       "dev_norm_regret_pct": selected["regret_pct"], "dev_at_floor": focus[0]["n_windows_at_or_below_floor"],
                       "dev_focus_fraction": mean(r["focus_normalized_fraction"] for r in focus),
                       "monitor_margin_norm": monitor[key]["normalized_rmse"][1]["score"] - monitor[key]["normalized_rmse"][0]["score"]})
    return output


def render(config, out, monitor, development, development_scores, trace, source, summary):
    plt = graphics(config)
    folder = out / "figures"
    folder.mkdir()
    floors = config["floors_kwh"]
    names = {m["id"]: m["label"] for m in config["methods"]}
    colors = dict(zip(names, plt.get_cmap("tab20")(np.linspace(0, 1, len(names))), strict=True))
    lead = [r["relative_hour"] for r in trace]
    cache = [r["cache_kwh"] for r in trace]
    raw = [np.nan if r["raw_csv_kwh"] is None else r["raw_csv_kwh"] for r in trace]
    fig, ax = plt.subplots(figsize=(10.4, 4.3), layout="constrained")
    ax.plot(lead, cache, color="#3e6783", lw=1.5, label="Frozen cache")
    ax.plot(lead, raw, ".", color="#db6c4d", ms=3, label="Official CSV")
    ax.axvline(.5, ls="--", c="#242f37", linewidth=.9)
    ax.axvspan(.5, 24.5, color="#e7a261", alpha=.11, label="24 h forecast target")
    event = source["focus_hour"]
    ax.set(xlabel="Hours relative to forecast origin", ylabel="Hourly electricity (kWh, symmetric log)",
           yscale="symlog", xlim=(lead[0] - 3, 28))
    ax.annotate(f"{event['cache_kwh']:,.0f} kWh at lead {event['relative_hour']} h",
                (event["relative_hour"], event["cache_kwh"]), xytext=(-125, -17),
                textcoords="offset points", arrowprops={"arrowstyle": "-"}, fontsize=9)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=.2)
    fig.suptitle(f"Source trace of {source['building_id']}\nDevelopment origin {source['origin'][:16].replace('T', ' ')}")
    save(plt, fig, folder, "01_official_meter_trace")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12.8, 7.5), layout="constrained")
    for ax, rankings, title in zip(axes, (monitor, development), ("Full monitor", "Exposed development"), strict=True):
        positions = {key: {r["method"]: j for j, r in enumerate(items["normalized_rmse"], 1)}
                     for key, items in rankings.items()}
        data = np.array([[positions[str(f)][m] for f in floors] for m in names])
        ax.imshow(data, cmap="Blues_r", vmin=1, vmax=len(names), aspect="auto")
        for i, j in np.ndindex(data.shape):
            value = data[i, j]
            ax.text(j, i, str(value), ha="center", va="center", color="white" if value < 6 else "#282c30")
        ax.set(title=title, xticks=range(len(floors)), xticklabels=floors, xlabel="Normalization floor (kWh)",
               yticks=range(len(names)), yticklabels=list(names.values()))
    fig.suptitle("Normalized RMSE rank under fixed denominator floors\nRank 1 is best · fixed windows, predictions and weights", fontsize=14)
    save(plt, fig, folder, "02_normalized_rank_sensitivity")
    fig, ax = plt.subplots(figsize=(9.4, 4.5), layout="constrained")
    for key in names:
        values = [100 * mean(r["focus_normalized_fraction"] for r in development_scores
                             if r["method"] == key and r["floor_kwh"] == f) for f in floors]
        main = key == config["focus_method"]
        ax.plot(floors, values, "-o" if main else "-", color=colors[key] if main else "#697782",
                alpha=1 if main else .38, lw=2.6 if main else 1, label=names[key] if main else None)
    ax.set(xscale="log", xticks=floors, xticklabels=floors, ylim=(0, 100), xlabel="Normalization floor (kWh)",
           ylabel="Building share of normalized macro RMSE (%)")
    ax.grid(alpha=.22)
    ax.legend(frameon=False)
    fig.suptitle(f"Influence of {source['building_id']} after denominator changes\n"
                 "Exposed development · highlighted method and 13 comparison methods")
    save(plt, fig, folder, "03_building_share_by_floor")
    first, last = summary[0], summary[-1]
    match = source["focus_hour"]
    same = match["matches"]
    note = (
        f"第 {match['relative_hour']} 小时的 {match['cache_kwh']:,.0f} kWh 缓存值与同小时官方 CSV 数值一致。"
        if same else f"第 {match['relative_hour']} 小时的缓存值为 {match['cache_kwh']:,.0f} kWh，官方列值为 {match['raw_csv_kwh']}，需要继续核对。"
    )
    text = [
        "# EXP137 原始观测追溯及归一化下限敏感性", "",
        "本轮复用 EXP135 的 14 个方法、34 组已锁定预测。"
        "沿用原 24 h 原单位指标和 1 kWh 归一化口径作主比较。其余五档为预先固定的敏感性分析。所有分析纳入完整窗口和建筑。", "",
        "## 从缓存追溯原始计量", "",
        f"开发建筑 {source['building_id']} 的冻结窗口中，{source['history_matching_hours']}/168 个历史小时和 "
        f"{source['target_matching_hours']}/24 个未来小时与核验过 SHA-256 的官方电力 CSV 一致。"
        f"{note} 原始文件中仅解析该开发建筑电力列。观测形成原因仍未知。", "",
        "## 固定归一化下限后的模型排序", "",
        f"{names[config['focus_method']]} 的该建筑在 {first['floor_kwh']} kWh 下限下占归一化宏 RMSE 的 "
        f"{100*first['dev_focus_fraction']:.2f}%，在 {last['floor_kwh']} kWh 下限下占 "
        f"{100*last['dev_focus_fraction']:.2f}%。指标数值的下降受分母变化驱动，各档比较应以排序、集中度和相对代价解释。", "",
        "| 下限（kWh） | monitor 归一化第一 | monitor 双指标第一 | 开发归一化第一 | 监控归一化选择的开发代价 | 开发达到或低于下限的窗口 |",
        "| ---: | --- | --- | --- | ---: | ---: |",
    ]
    for r in summary:
        text.append(f"| {r['floor_kwh']} | {names[r['monitor_winner_norm']]} | {names[r['monitor_winner_dual']]} | "
                    f"{names[r['dev_winner_norm']]} | {r['dev_norm_regret_pct']:.3f}% | {r['dev_at_floor']:,} |")
    text.extend(["", "每档先在完整 monitor 内确定三类全局选择，再用暴露开发集回顾性核对。"
                 "已暴露开发集支持描述性敏感性结论。各下限的独立跨站表现仍待验证。", "",
                 "[原始逐小时核验](source_trace.csv) · [各档完整计分](floor_scores.csv) · "
                 "[跨集选型代价](selection_transfer.csv) · [冻结选型](composition_lock.json)", "", "## 英文结果图", ""])
    for stem, title, caption in (
        ("01_official_meter_trace", "原始计量对照", "蓝线和橙点分别表示缓存和 CSV。阴影区为未来目标。"),
        ("02_normalized_rank_sensitivity", "归一化排名", "同一组 14 种方法在各预定下限分别排名。"),
        ("03_building_share_by_floor", "建筑贡献变化", "覆盖全部方法，单独标注预设关注方法。"),
    ):
        text.extend([f"### {title}", "", f"![{title}](figures/{stem}.png)", "",
                     f"{caption} [PDF](figures/{stem}.pdf) · [SVG](figures/{stem}.svg)", ""])
    (out / "REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")
