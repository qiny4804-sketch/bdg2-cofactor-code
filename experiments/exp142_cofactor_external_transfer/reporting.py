"""Summarize the external comparison and render English result figures."""

from collections import defaultdict
import os
import sys

import numpy as np

COMPARE = "context_huber", "fredf_context"
LABEL = {
    "weekly_seasonal": "Weekly seasonal", "seven_day_mean": "7-day mean",
    "daily_seasonal": "Daily seasonal", "persistence": "Persistence",
    "ridge_balanced": "Balanced Ridge", "tcn_huber": "TCN", "fixed_clean": "FixedRead",
    "context_huber": "Context", "fredf_context": "Context + FreDF",
}
ISSUES = (0, 6, 12, 18)


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def describe(scores, asset_scores, negative_outputs):
    summaries = []
    for (mode, issue, cohort, lead, method), rows in group(scores, lambda r:
            (r["mode"], r["issue"], r["cohort"], r["lead"], r["method"])).items():
        summaries.append({
            "method": method, "label": LABEL[method], "mode": mode, "issue": issue, "cohort": cohort, "lead": lead,
            "assets": rows[0]["assets"], "origins": rows[0]["origins"], "case_count": len(rows),
            **{key: float(np.mean([r[key] for r in rows])) for key in ("rmse_kwh", "normalized_rmse", "mae_kwh")},
        })
    contrasts = []
    for key, rows in group([r for r in asset_scores if r["method"] in COMPARE], lambda r:
            (r["issue"], r["asset"])).items():
        methods = group(rows, lambda r: r["method"])
        c, f = (float(np.mean([r["rmse_kwh"] for r in methods[m]])) for m in COMPARE)
        contrasts.append({"issue": key[0], "asset": key[1], "context_rmse_kwh": c, "fredf_rmse_kwh": f,
                          "difference_kwh": f - c, "origins": rows[0]["origins"]})
    all_pairs = []
    for h in ISSUES:
        selected = [r for r in scores if r["issue"] == h and r["cohort"] == "full" and r["lead"] == "all"
                    and r["mode"] == "original" and r["method"] in COMPARE]
        methods = group(selected, lambda r: r["method"])
        paired = []
        for c, f in zip(*(sorted(methods[m], key=lambda r: r["seed"]) for m in COMPARE), strict=True):
            assert c["seed"] == f["seed"]
            paired.append({"seed": c["seed"], "context": c["rmse_kwh"], "fredf": f["rmse_kwh"],
                           "difference_kwh": f["rmse_kwh"] - c["rmse_kwh"]})
        context, fredf = (float(np.mean([r[k] for r in paired])) for k in ("context", "fredf"))
        buildings = [r for r in contrasts if r["issue"] == h]
        improved = sum(r["difference_kwh"] < 0 for r in buildings)
        seed_wins = sum(r["difference_kwh"] < 0 for r in paired)
        all_pairs.append({"issue": h, "context": context, "fredf": fredf, "assets": len(buildings),
                          "origins": selected[0]["origins"], "improvement_percent": 100 * (context - fredf) / context,
                          "positive_seeds": seed_wins, "improved_assets": improved,
                          "direction_supported": context > fredf and seed_wins >= 2 and 2 * improved > len(buildings),
                          "seed_pairs": paired, "asset_differences": buildings})
    negatives = []
    for (mode, issue, method), rows in group(negative_outputs, lambda r: (r["mode"], r["issue"], r["method"])).items():
        n = sum(r["points"] for r in rows)
        negatives.append({"mode": mode, "issue": issue, "method": method, "points_over_cases": n,
                          **{key: sum(r[key] for r in rows) / n for key in ("negative", "below_minus_1", "below_minus_10")}})
    return {"primary": all_pairs[0], "issue_pairs": all_pairs, "methods": summaries,
            "negative_rates": negatives, "year": 2021, "total_origins": sum(r["origins"] for r in all_pairs),
            "model_cases": sum(r["case_count"] for r in summaries if r["issue"] == 0 and r["mode"] == "original"
                               and r["cohort"] == "full" and r["lead"] == "all")}


def ranking(summary, mode="original"):
    return sorted([r for r in summary["methods"] if r["issue"] == 0 and r["mode"] == mode
                   and r["cohort"] == "full" and r["lead"] == "all"], key=lambda r: r["rmse_kwh"])


def figures(out, summary, example):
    fallback = os.environ.get("EXP142_PLOT_SITE_PACKAGES")
    if fallback:
        sys.path.append(fallback)
    os.environ.setdefault("MPLCONFIGDIR", str(out / "matplotlib_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white", "axes.titleweight": "bold", "pdf.fonttype": 42})
    target = out / "figures"
    target.mkdir()
    blue, gold, muted = "#146D86", "#C3762B", "#94A6AF"
    colors = dict(zip(COMPARE, (blue, gold), strict=True))

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(target / f"{name}.{ext}", dpi=230, bbox_inches="tight")
        plt.close(fig)

    ranks = ranking(summary)
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    ax.barh([r["label"] for r in ranks], [r["rmse_kwh"] for r in ranks],
            color=[colors.get(r["method"], muted) for r in ranks])
    ax.invert_yaxis()
    for i, row in enumerate(ranks):
        ax.annotate(f'{row["rmse_kwh"]:.2f}', (row["rmse_kwh"], i), xytext=(6, 0),
                    textcoords="offset points", va="center")
    ax.set_xlim(0, max(r["rmse_kwh"] for r in ranks) * 1.16)
    ax.set_xlabel("Asset-macro RMSE (kWh per hourly interval)")
    ax.set_title("Drammen 2021 | 00:00 issue, 24 h horizon", loc="left")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    fig.text(.99, .003, "Frozen BDG2 weights  •  Equal asset weight  •  Means over 3 seeds for fitted models",
             ha="right", color="#42545D", fontsize=8)
    fig.get_layout_engine().set(rect=(0, .035, 1, .965))
    save(fig, "primary_ranking")

    fig, ax = plt.subplots(figsize=(9.3, 4.7), layout="constrained")
    pairs = summary["issue_pairs"]
    data = [[r["difference_kwh"] for r in v["asset_differences"]] for v in pairs]
    ax.boxplot(data, patch_artist=True, boxprops={"facecolor": "#E6F0F4", "edgecolor": blue},
               medianprops={"color": blue, "linewidth": 1.7}, showfliers=False)
    for i, points in enumerate(data, start=1):
        spread = np.linspace(-.12, .12, len(points))
        ax.scatter(i + spread, sorted(points), s=10, alpha=.65, color=muted, zorder=3)
        ax.scatter(i, np.mean(points), marker="D", s=38, color=gold, zorder=4, label="Asset mean" if i == 1 else None)
    ax.axhline(0, color="#46545C", linewidth=1, linestyle=":")
    ax.set_xticks(range(1, len(pairs) + 1), [f'{v["issue"]:02d}:00\n{v["improved_assets"]}/{v["assets"]} assets lower'
                                           for v in pairs])
    ax.set_xlabel("Forecast issue time (UTC+01:00)")
    ax.set_ylabel("FreDF − Context asset RMSE (kWh)")
    ax.set_title("Paired asset effects across four issue times", loc="left")
    ax.legend(frameon=False)
    save(fig, "paired_assets")

    fig, ax = plt.subplots(figsize=(9.2, 4.7), layout="constrained")
    steps = np.arange(1, 25)
    ax.plot(steps, example["observed"], color="#17242B", label="Observed", linewidth=2.35)
    for method in ("seven_day_mean", "ridge_balanced", *COMPARE):
        values = np.array(example["predictions"][method])
        ax.plot(steps, values.mean(axis=0), color=colors.get(method, "#647883" if method == "ridge_balanced" else "#92A9B4"),
                label=LABEL[method], linewidth=1.6, linestyle="--" if method in ("seven_day_mean", "ridge_balanced") else "-")
    ax.set_xticks((1, 4, 8, 12, 16, 20, 24))
    ax.set_xlabel("Forecast lead (h)")
    ax.set_ylabel("Imported electricity (kWh per hourly interval)")
    timestamp = example["issue_local_std"].replace("T", " ")[:16]
    ax.set_title(f'Drammen asset {example["asset"]} | {timestamp} (UTC+01:00)', loc="left")
    ax.legend(ncol=3, frameon=False)
    ax.grid(alpha=.18)
    save(fig, "observed_forecast")


def report(out, summary, example, quality):
    main = summary["primary"]
    state = "达到" if main["direction_supported"] else "未达到"
    ranks = ranking(summary)
    pairs = summary["issue_pairs"]
    lines = [
        "# EXP142 Drammen 外部迁移验证", "",
        f"45个官方电表资产中，{main['assets']}个通过预先冻结的准入。"
        f"四个发报时刻共有{summary['total_origins']:,}个完整窗口，00:00主分析有{main['origins']:,}个。"
        f"用{summary['model_cases']}个冻结模型与规则配置直接生成预测，优化器更新为0。", "",
        f"00:00原单位主指标中，Context为{main['context']:.4f} kWh，Context + FreDF为{main['fredf']:.4f} kWh，"
        f"相对降幅为{main['improvement_percent']:+.3f}%。{main['positive_seeds']}/3个配对种子、"
        f"{main['improved_assets']}/{main['assets']}个电表资产的误差降低，{state}预设方向判据。"
        f"主指标最低的方法为{ranks[0]['label']}（{ranks[0]['rmse_kwh']:.4f} kWh）。", "",
        "## 主比较", "",
        "![2021年00点发报各方法误差](figures/primary_ranking.png)", "",
        "柱长为逐表计算24小时RMSE后等权平均，拟合模型再对三种子取均值。数值越低，原单位误差越小。", "",
        "| 方法 | RMSE（kWh） | 归一化RMSE | MAE（kWh） |", "| --- | ---: | ---: | ---: |",
        *(f"| {r['label']} | {r['rmse_kwh']:.4f} | {r['normalized_rmse']:.4f} | {r['mae_kwh']:.4f} |" for r in ranks),
        "", "## 配对效应", "",
        "![四个发报时刻的逐资产配对差](figures/paired_assets.png)", "",
        "一个灰点对应一个电表资产，菱形为资产均值，差值低于零对应FreDF改善。几个时刻共用同一市域，部分目标时间重叠。", "",
        "| 发报时刻 | 窗口数 | FreDF原单位宏RMSE降幅 | 改善种子 | 改善电表资产 |",
        "| --- | ---: | ---: | ---: | ---: |",
        *(f"| {r['issue']:02d}:00 | {r['origins']:,} | {r['improvement_percent']:+.3f}% | {r['positive_seeds']}/3 | "
          f"{r['improved_assets']}/{r['assets']} |" for r in pairs),
        "", "## 预测与实测", "",
        "![同一计量资产的逐小时预测与实测](figures/observed_forecast.png)", "",
        f"按资产ID排序取中间资产，再按该资产的00:00发报时间排序取中间窗口（资产{example['asset']}）。"
        "拟合模型画出三种子均值。曲线只示范单次发报的误差形态。", "",
        "## 覆盖与口径", "",
        "本轮检验源端已选权重在Drammen 2021购电量上的外部迁移。时间按固定UTC+01:00，无夏令时换算。"
        "有些资产是多建筑共用主表。BDG2匿名站点与目标资产无法逐一匹配。"
        "目标面积和用途共同编码为缺失；区间结束即取得读数是评价假定。", "",
        "其他条件包括日内分时段、历史168点全正、以及所有模型统一截零。"
        "每种子原始记录、负值频数、45项准入、原始预测和运行日志见同目录文件。", "",
        "[冻结协议](../../PROTOCOL.md) · [逐条件指标](case_metrics.csv) · [逐资产指标](asset_metrics.csv) · "
        "[准入记录](asset_admission.csv) · [负值频数](negative_outputs.csv) · [官方数据](https://zenodo.org/records/14752397)", "",
    ]
    assert len(quality) == 45
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
