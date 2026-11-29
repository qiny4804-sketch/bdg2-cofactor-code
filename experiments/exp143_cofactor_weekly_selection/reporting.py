"""Results, charts and the deployment decision for the weekly selector."""

from collections import Counter
import os
import sys

import numpy as np

SELECTOR = "weekly_selector"
LABEL = {
    "weekly_seasonal": "Weekly seasonal", "seven_day_mean": "7-day mean",
    "daily_seasonal": "Daily seasonal", "persistence": "Persistence",
    "ridge_balanced": "Balanced Ridge", "tcn_huber": "TCN", "fixed_clean": "FixedRead",
    "context_huber": "Context", "fredf_context": "Context + FreDF", SELECTOR: "Weekly selector",
}


def describe(plan, tables):
    _, methods, assets, choices = tables
    results = []
    benchmark = plan["benchmark"]
    source = plan["source_choice"]
    for year in plan["years"]:
        ranked = sorted([r for r in methods if r["year"] == year], key=lambda r: r["rmse_kwh"])
        index = {r["method"]: r for r in ranked}
        weekly, base = index[SELECTOR], index[benchmark]
        fixed_winner = next(r for r in ranked if r["method"] != SELECTOR)
        rel = {ref: 100 * (weekly["rmse_kwh"] / index[ref]["rmse_kwh"] - 1) for ref in (benchmark, source)}
        per_asset = {(r["asset"], r["method"]): r["rmse_kwh"] for r in assets if r["year"] == year}
        differences = [{"asset": asset, "difference_kwh": value - per_asset[asset, benchmark]}
                       for (asset, method), value in per_asset.items() if method == SELECTOR]
        schedule = [r for r in choices if r["year"] == year]
        usage = Counter()
        for day in schedule:
            usage[day["selected_method"]] += day["scored_origins"]
        results.append({
            "year": year, "methods": ranked, "assets": weekly["assets"], "origins": weekly["origins"],
            "fixed_best": fixed_winner["method"], "weekly_rmse": weekly["rmse_kwh"], "fixed_rmse": base["rmse_kwh"],
            "weekly_mae": weekly["mae_kwh"], "fixed_mae": base["mae_kwh"], "relative_rmse_percent": rel,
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
    fallback = os.environ.get("EXP143_PLOT_SITE_PACKAGES")
    if fallback:
        sys.path.append(fallback)
    os.environ.setdefault("MPLCONFIGDIR", str(out / "matplotlib_cache"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = out / "figures"
    figures.mkdir()
    colors = {SELECTOR: "#047B83", plan["benchmark"]: "#29496C", plan["source_choice"]: "#AD6B35"}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "font.size": 10, "pdf.fonttype": 42})

    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(figures / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, layout="constrained")
    largest = max(r["rmse_kwh"] for year in summary["years"] for r in year["methods"])
    for ax, year in zip(axes, summary["years"], strict=True):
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
    fig.suptitle("Drammen midnight forecasts | 24 h | frozen three-seed ensembles")
    save(fig, "annual_method_comparison")

    fig, ax = plt.subplots(figsize=(8.5, 4.1), layout="constrained")
    for i, y in enumerate(summary["years"], start=1):
        values = sorted(r["difference_kwh"] for r in y["asset_differences"])
        jitter = np.linspace(-0.13, 0.13, len(values))
        ax.scatter(values, i + jitter, color=colors[SELECTOR], alpha=.45, s=19)
        ax.scatter(np.mean(values), i, marker="D", color="#172A36", s=55,
                   label="Asset mean" if i == 1 else None)
    ax.axvline(0, linestyle=":", color="#56636B")
    ax.set_yticks(range(1, 3), [f'{y["year"]}  ({y["improved_assets_vs_benchmark"]}/{y["assets"]} lower)'
                              for y in summary["years"]])
    ax.set_xlabel("Weekly selector − FixedRead asset RMSE (kWh)")
    ax.set_title("Paired errors for the same metering assets", loc="left")
    ax.legend(loc="best", frameon=False)
    save(fig, "asset_paired_effects")

    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    hours = np.arange(1, 25)
    ax.plot(hours, example["observed"], color="#192830", linewidth=2.5, label="Observed")
    for method, values in example["predicted"].items():
        ax.plot(hours, values, color=colors[method], linestyle="--" if method == SELECTOR else "-",
                linewidth=1.6, label=LABEL[method])
    ax.set_title(f'Drammen asset {example["asset"]} | {example["issue"][:10]} 00:00 (UTC+01:00)', loc="left")
    ax.set_xlabel("Forecast lead (h)")
    ax.set_ylabel("Imported electricity (kWh per hour)")
    ax.set_xticks((1, 4, 8, 12, 16, 20, 24))
    ax.grid(alpha=.18)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=4, frameon=False, fontsize=8)
    save(fig, "fixed_case_forecast")

    upgrade = "启用按周选型" if summary["promote_weekly"] else "固定 FixedRead，按周策略用于影子记账"
    lines = [
        "# EXP143 Drammen 按表每周选型", "",
        f"按冻结升级门槛，本轮采用 **{upgrade}**。2019年为主回放，2020年按同一协议单独初始化。"
        "两年使用同一批BDG2冻结权重，零次权重更新。", "",
        "## 实测效果", "",
        "| 年份 | 电表资产 | 起点 | 周选型RMSE（kWh） | FixedRead RMSE（kWh） | 周选型相对FixedRead | 周选型相对FreDF | 改善资产 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for y in summary["years"]:
        rel = y["relative_rmse_percent"]
        lines.append(f'| {y["year"]} | {y["assets"]} | {y["origins"]:,} | {y["weekly_rmse"]:.4f} | {y["fixed_rmse"]:.4f} | '
                     f'{rel[plan["benchmark"]]:+.2f}% | {rel[plan["source_choice"]]:+.2f}% | '
                     f'{y["improved_assets_vs_benchmark"]}/{y["assets"]} |')
    lines += ["", "![全方法两年原单位RMSE](figures/annual_method_comparison.png)", "",
              "色条标出周选型、固定对照和源端选项，其他固定对照也全部展示。误差按电表资产等权，拟合方法采用三种子均值预测。", "",
              "![相对FixedRead的逐表配对误差](figures/asset_paired_effects.png)", "",
              "每点为一个资产，低于零对应周选型误差降低。菱形是资产等权均值。", "",
              "## 影子运行结果", ""]
    for y in summary["years"]:
        popular = sorted(y["method_usage_origins"].items(), key=lambda row: row[1], reverse=True)[:3]
        usage = "、".join(f"{LABEL[m]} {100*n/y['origins']:.1f}%" for m, n in popular)
        lines.append(f'- {y["year"]}年共记录{y["decisions"]:,}个有评分起点的按表刷新，切换{y["changes"]:,}次，'
                     f'{y["fallback_origins"]:,}个起点因历史不足回退。使用最多的三个方法为{usage}。'
                     f'周选型和FixedRead的MAE分别为{y["weekly_mae"]:.4f}和{y["fixed_mae"]:.4f} kWh。')
    lines += ["", "![固定案例逐小时实测和预测](figures/fixed_case_forecast.png)", "",
              f'资产{example["asset"]}与日期{example["issue"][:10]}按协议中位位置选取。因周选型直接读取候选预测，曲线可能重合。', "",
              "## 运行方式", "",
              "在00:00记录未来24小时的冻结候选预报。每天结算已结束且读数齐备的预报，周一从最近28天的成熟记录更新所选方法。"
              "历史少于14个有效日使用七日均值。影子运行可与固定发布并行，选型配置按协议留档。", "",
              "[冻结协议](../../PROTOCOL.md) · [全方法指标](method_metrics.csv) · [逐资产指标](asset_metrics.csv) · "
              "[逐周决策](weekly_decisions.csv) · [比例与总计](summary.json)", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
