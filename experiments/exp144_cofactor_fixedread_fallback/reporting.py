"""Results, charts and the deployment decision for the weekly selector."""

from collections import Counter
import os
import sys

import numpy as np

SELECTOR = "weekly_selector"
LEGACY_SELECTOR = "weekly_selector_7day"
LABEL = {
    "weekly_seasonal": "Weekly seasonal", "seven_day_mean": "7-day mean",
    "daily_seasonal": "Daily seasonal", "persistence": "Persistence",
    "ridge_balanced": "Balanced Ridge", "tcn_huber": "TCN", "fixed_clean": "FixedRead",
    "context_huber": "Context", "fredf_context": "Context + FreDF",
    SELECTOR: "Weekly / FixedRead fallback", LEGACY_SELECTOR: "Weekly / 7-day fallback",
}


def describe(plan, tables):
    _, methods, assets, choices = tables
    results = []
    benchmark = plan["benchmark"]
    source = plan["source_choice"]
    for year in plan["years"]:
        ranked = sorted([r for r in methods if r["year"] == year and r["cohort"] == "all"],
                        key=lambda r: r["rmse_kwh"])
        index = {r["method"]: r for r in ranked}
        weekly, base = index[SELECTOR], index[benchmark]
        fixed_winner = next(r for r in ranked if r["method"] in plan["methods"])
        rel = {ref: 100 * (weekly["rmse_kwh"] / index[ref]["rmse_kwh"] - 1) for ref in (benchmark, source)}
        per_asset = {(r["asset"], r["method"]): r["rmse_kwh"]
                     for r in assets if r["year"] == year and r["cohort"] == "all"}
        differences = [{"asset": asset, "difference_kwh": value - per_asset[asset, benchmark]}
                       for (asset, method), value in per_asset.items() if method == SELECTOR]
        schedule = [r for r in choices if r["year"] == year and r["policy"] == SELECTOR]
        usage = Counter()
        for day in schedule:
            usage[day["selected_method"]] += day["scored_origins"]
        results.append({
            "year": year, "methods": ranked, "assets": weekly["assets"], "origins": weekly["origins"],
            "fixed_best": fixed_winner["method"], "weekly_rmse": weekly["rmse_kwh"], "fixed_rmse": base["rmse_kwh"],
            "weekly_mae": weekly["mae_kwh"], "fixed_mae": base["mae_kwh"], "relative_rmse_percent": rel,
            "legacy_weekly_rmse": index[LEGACY_SELECTOR]["rmse_kwh"],
            "legacy_weekly_mae": index[LEGACY_SELECTOR]["mae_kwh"],
            "mature_metrics": {r["method"]: r for r in methods if r["year"] == year and r["cohort"] == "mature"},
            "improved_assets_vs_benchmark": sum(r["difference_kwh"] < 0 for r in differences),
            "asset_differences": differences, "decisions": len(schedule),
            "fallback_origins": sum(r["scored_origins"] for r in schedule if r["fallback"]),
            "changes": sum(r["changed"] for r in schedule),
            "method_usage_origins": dict(usage),
            "passed_upgrade": weekly["rmse_kwh"] < base["rmse_kwh"] and weekly["mae_kwh"] <= base["mae_kwh"],
        })
    return {"years": results, "promote_weekly": all(r["passed_upgrade"] for r in results),
            "benchmark": benchmark, "source_choice": source}


def publish(out, plan, summary, example):
    fallback = os.environ.get("EXP144_PLOT_SITE_PACKAGES")
    if fallback:
        sys.path.append(fallback)
    os.environ.setdefault("MPLCONFIGDIR", str(out / "matplotlib_cache"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = out / "figures"
    figures.mkdir()
    colors = {SELECTOR: "#047B83", LEGACY_SELECTOR: "#B16A2A", plan["benchmark"]: "#29496C",
              plan["source_choice"]: "#727A86"}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "font.size": 10, "pdf.fonttype": 42})

    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(figures / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.7, 5.0), layout="constrained")
    largest = max(r["rmse_kwh"] for year in summary["years"] for r in year["methods"])
    for ax, year in zip((axis,), summary["years"], strict=True):
        rows = year["methods"]
        ax.barh([LABEL[r["method"]] for r in rows], [r["rmse_kwh"] for r in rows],
                color=[colors.get(r["method"], "#B5C2CA") for r in rows])
        for i, row in enumerate(rows):
            ax.annotate(f'{row["rmse_kwh"]:.2f}', (row["rmse_kwh"], i), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.15 * largest)
        ax.set_title(f'{year["year"]} · {year["assets"]} metering assets', loc="left")
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.set_xlabel("Asset-macro RMSE (kWh)")
    fig.suptitle("Drammen midnight forecasts | 24 h | fitted methods use three-seed means")
    save(fig, "annual_method_comparison")

    fig, ax = plt.subplots(figsize=(8.5, 4.1), layout="constrained")
    for i, y in enumerate(summary["years"], start=1):
        values = sorted(r["difference_kwh"] for r in y["asset_differences"])
        jitter = np.linspace(-0.13, 0.13, len(values))
        ax.scatter(values, i + jitter, color=colors[SELECTOR], alpha=.45, s=19)
        ax.scatter(np.mean(values), i, marker="D", color="#172A36", s=55,
                   label="Asset mean" if i == 1 else None)
    ax.axvline(0, linestyle=":", color="#56636B")
    ax.set_yticks([1], [f'{y["year"]}  ({y["improved_assets_vs_benchmark"]}/{y["assets"]} lower)'
                        for y in summary["years"]])
    ax.set_xlabel("Weekly / FixedRead fallback − fixed FixedRead RMSE (kWh)")
    ax.set_title("Paired errors for the same metering assets", loc="left")
    ax.legend(loc="best", frameon=False)
    save(fig, "asset_paired_effects")

    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    hours = np.arange(1, 25)
    ax.plot(hours, example["observed"], color="#192830", linewidth=2.5, label="Observed")
    groups = {}
    curve_labels = {SELECTOR: "Weekly / FixedRead", LEGACY_SELECTOR: "Weekly / 7-day", **{
        key: LABEL[key] for key in (plan["benchmark"], plan["source_choice"])}}
    for method, values in example["predicted"].items():
        groups.setdefault(tuple(values), []).append(method)
    for values, methods in groups.items():
        ax.plot(hours, values, color=colors[methods[0]], linewidth=1.6,
                label=" & ".join(curve_labels[m] for m in methods))
    fig.suptitle(f'Drammen asset {example["asset"]} | {example["issue"][:10]} 00:00 (UTC+01:00)', fontweight="bold")
    ax.set_xlabel("Forecast lead (h)")
    ax.set_ylabel("Imported electricity (kWh per hour)")
    ax.set_xticks((1, 4, 8, 12, 16, 20, 24))
    ax.grid(alpha=.18)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False, fontsize=8)
    save(fig, "fixed_case_forecast")

    upgrade = "2018年回放达到启用周选型的指标" if summary["promote_weekly"] else "固定发布继续采用FixedRead"
    lines = [
        "# EXP144 Drammen FixedRead 回退与周选型", "",
        f"**{upgrade}。** 本轮使用前两轮未评分的Drammen 2018年00:00发报，沿用同一批BDG2冻结权重。"
        "按表每周从已结算的预测中选模型。近期已结算日不足14天时，改用FixedRead。", "",
        "## 实测效果", "",
        "| 年份 | 电表资产 | 起点 | 固定FixedRead RMSE（kWh） | 新周选型 RMSE（kWh） | 原周选型 RMSE（kWh） | 新周选型相对固定 | 改善资产 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for y in summary["years"]:
        rel = y["relative_rmse_percent"]
        lines.append(f'| {y["year"]} | {y["assets"]} | {y["origins"]:,} | {y["fixed_rmse"]:.4f} | {y["weekly_rmse"]:.4f} | '
                     f'{y["legacy_weekly_rmse"]:.4f} | {rel[plan["benchmark"]]:+.2f}% | '
                     f'{y["improved_assets_vs_benchmark"]}/{y["assets"]} |')
    lines += ["", "![全方法2018年原单位RMSE](figures/annual_method_comparison.png)", "",
              "色条标出两种周选型及固定对照。误差按电表资产等权，拟合方法采用三种子均值预测。", "",
              "![相对FixedRead的逐表配对误差](figures/asset_paired_effects.png)", "",
              "每点为一个电表资产，差值低于零对应新周选型误差降低。菱形是资产等权均值。", "",
              "## 冷启动与成熟期", ""]
    for y in summary["years"]:
        popular = sorted(y["method_usage_origins"].items(), key=lambda row: row[1], reverse=True)[:3]
        usage = "、".join(f"{LABEL[m]} {100*n/y['origins']:.1f}%" for m, n in popular)
        base, warm = (y["mature_metrics"][name] for name in (plan["benchmark"], SELECTOR))
        lines.append(f'- 共记录{y["decisions"]:,}个按表刷新，切换{y["changes"]:,}次，'
                     f'{y["fallback_origins"]:,}个起点因历史不足回退。使用最多的三个方法为{usage}。')
        lines.append(f'- 共同的{warm["origins"]:,}个成熟起点上，固定FixedRead和两种周选型的RMSE分别为'
                     f'{base["rmse_kwh"]:.4f}、{warm["rmse_kwh"]:.4f} kWh。两种周选型成熟预测逐点相同。'
                     f'全队列固定FixedRead和新周选型MAE分别为{y["fixed_mae"]:.4f}、{y["weekly_mae"]:.4f} kWh。')
    lines += ["", "![固定案例逐小时实测和预测](figures/fixed_case_forecast.png)", "",
              f'资产{example["asset"]}与日期{example["issue"][:10]}按协议中位位置选取。逐点相同的曲线在图例合并标记。', "",
              "## 运行方式", "",
              "在00:00记录未来24小时的冻结候选预报。每天结算已结束且读数齐备的预报，周一从最近28天的成熟记录更新所选方法。"
              "历史少于14个有效日时，新策略用FixedRead，原策略用七日均值。", "",
              "[冻结协议](../../PROTOCOL.md) · [全方法指标](method_metrics.csv) · [逐资产指标](asset_metrics.csv) · "
              "[逐周决策](weekly_decisions.csv) · [比例与总计](summary.json)", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
