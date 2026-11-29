"""Report the TiDE comparison from the locked empirical matrix."""

from statistics import median

from artifact_audit import DEV, METRICS
from metrics import seed_summary
from selection_analysis import ordered_scores

FIGURES = {
    "01_overall_comparison": ("24 小时总体比较", "点为种子均值，误差条为种子标准差。固定基线各使用一条结果。"),
    "02_site_effects": ("五个开发站的相对误差", "每站相对七日均值的变化。所有站点和退步结果均展示。"),
    "03_metric_ranks": ("两种指标排序", "完整 monitor 和开发集都用同一批预测分别排序。"),
    "04_scale_conditions": ("历史负荷尺度分层", "两条预设对照比较 TiDE 与同种子的 Context 和 Context + FreDF。切点来自拟合角色。"),
    "05_building_use": ("按建筑用途分析", "列出用途缺失与全部低支持类别。× 表示达不到预设建筑数或站点数。"),
    "06_training_validation": ("训练与验证曲线", "拟合诊断子集和完整 monitor 的双指标分数。实线为种子均值，阴影为种子极差。"),
    "07_forecast_horizons": ("6、12、24 小时预测", "各预测前缀分别按原单位和归一化口径计分。"),
    "08_fixed_forecasts": ("真值与预测曲线", "五个样本沿用 EXP134 固定建筑和起点。各预测曲线为均值和种子范围。"),
    "09_selection_transfer": ("监控选型与开发代价", "三条规则共用全部候选和权重。误差代价基于开发集回顾性最优。"),
    "10_inference_efficiency": ("端到端推理耗时", "按 128 个预构建窗口计时，从 CPU 输入到 CPU kWh 输出。每点为冻结实例九次测量中位数。"),
}


def value_sd(row, key):
    sd = row[f"{key}_seed_sd"]
    return f"{row[key]:.6f}" if sd is None else f"{row[key]:.6f} ± {sd:.3g}"


def contrast_section(development, config, labels):
    primary = [r for r in development["conditions"] if r["n_buildings"] and r["stratum"] == "history_scale"]
    summary = {(r["method"], r["group"]): r for r in seed_summary(primary, ("method", "group"))}
    support = {r["group"]: (r["n_buildings"], r["n_sites"], r["interpretation_support"]) for r in primary}
    rows = ["| 分组 | 建筑 / 站点 | 对照 | kWh RMSE 变化 | nRMSE 变化 |",
            "| --- | ---: | --- | ---: | ---: |"]
    for label in config["scale_groups"]["labels"]:
        n, sites, _ = support.get(label, (0, 0, False))
        for candidate, baseline in config["planned_contrasts"]:
            effects = [100 * (summary[candidate, label][k] / summary[baseline, label][k] - 1) for k in METRICS] if n else None
            values = " | ".join(f"{v:+.3f}%" for v in effects) if effects else "— | —"
            rows.append(f"| {label} | {n} / {sites} | {labels[candidate]} vs {labels[baseline]} | {values} |")
    return rows


def render(out, config, audit, cases, monitor, development, summary, figures):
    labels = {row["id"]: row["label"] for row in config["methods"]}
    methods = summary["development"]
    rankings = ordered_scores(development["aggregate"], METRICS)
    rank = {k: {entry["method"]: p for p, entry in enumerate(rows, 1)} for k, rows in rankings.items()}
    first = rankings["kwh_rmse"][0]
    second = rankings["normalized_rmse"][0]
    tide = methods["tide"]
    cost = sum(c["fit"]["fit_seconds"] for c in cases)
    params = cases[0]["fit"]["parameter_count"]
    setup = [
        "# EXP135 BDG2 TiDE 公平基线实验",
        "",
        "本轮补齐应用实证研究的现代协变量基线。预测任务、站点角色、历史缓存、目标尺度、完整 monitor 选权和评价口径承接 EXP134。"
        "开发集有 441 栋建筑、137,695 个窗口，五站均已暴露。最终站仍封存。",
        "",
        f"TiDE（BDG2）训练独立三条轨迹，共 {summary['new_optimizer_updates']:,} 次更新和 "
        f"{summary['new_exposures']:,} 次抽样曝光。每种子 24,000 步、batch 128，种子 58/59/60。"
        f"可训练参数 {params:,}，GPU 拟合与历史同口径监控用时合计 {cost:.1f} 秒。"
        "13 个原方法的 31 条历史预测通过 EXP134 哈希和 Verify 准入，本轮复用其指标与曲线。",
        "",
        "TiDE 采用原论文的协变量投影、残差密集编码器与解码器、逐时解码和线性历史跳连。"
        "本实现仅用共同可得的未来日历协变量与已允许的静态信息，输出为共享七日均值锚点的残差。"
        "采用 balanced Huber 和原训练协议。该适配的尺度、输入与训练目标和作者原电力设定有差异。"
        f" [论文]({config['references']['paper']}) · [官方实现]({config['references']['official_code']})"
        f" · [Apache-2.0]({config['references']['license_url']})",
        "",
        "## 总体公平比较",
        "",
        f"开发集原单位最优为 {labels[first['method']]}（{first['score']:.4f} kWh），"
        f"归一化最优为 {labels[second['method']]}（{second['score']:.6f}）。"
        f"TiDE 分别为 {tide['kwh_rmse']:.4f} kWh 和 {tide['normalized_rmse']:.6f}，"
        f"位列第 {rank['kwh_rmse']['tide']}/14 与 {rank['normalized_rmse']['tide']}/14。",
        "",
        "| 方法 | 来源 | 种子 | kWh 宏 RMSE | 归一化宏 RMSE |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for method in config["methods"]:
        row = methods[method["id"]]
        setup.append(f"| {method['label']} | EXP{method['run']} | {row['seeds']} | {value_sd(row, 'kwh_rmse')} | "
                     f"{value_sd(row, 'normalized_rmse')} |")
    setup.extend(["", "误差逐建筑开根、站内等建筑平均、再等站平均。归一化以每个窗口的历史尺度为分母。"
                 "± 为优化种子的样本标准差。58/59/60 的 TiDE 与 Context 配对具有相同的采样序列。"
                 "其他种子块按方法报告均值。", "", "## 配对比较和分层条件", ""])
    best = [r for r in summary["paired"] if r["role"] == DEV and r["level"] == "aggregate"]
    for baseline, effects in summary["tide_pct_vs"].items():
        rows = [r for r in best if r["reference"] == baseline]
        counts = ""
        if rows:
            wins = [sum(r[f"{key}_difference"] < 0 for r in rows) for key in METRICS]
            counts = f" 两项指标分别有 {wins[0]}/3 和 {wins[1]}/3 配对种子改善。"
        setup.append(f"- TiDE 相对 {labels[baseline]} 的 kWh RMSE 变化为 {effects['kwh_rmse']:+.3f}%，"
                     f"nRMSE 变化为 {effects['normalized_rmse']:+.3f}%。{counts}")
    setup.extend(["", *contrast_section(development, config, labels), "",
                  "## 全局选择、推理与核验", ""])
    for rule, chosen in summary["choices"].items():
        costs = [r for r in summary["transfer"] if r["rule"] == rule]
        changes = "、".join(f"{r['regret_pct']:.3f}%" for r in costs)
        setup.append(f"- monitor {rule} 锁定 {labels[chosen]}。在开发集 kWh、归一化及双指标的代价依次为 {changes}。")
    measured = [r for r in monitor["efficiency"] if r["method"] == "tide"]
    setup.extend([
        "",
        f"实测 TiDE 每批 128 个窗口中位耗时为 {median(r['median_batch_ms'] for r in measured):.4f} ms"
        "，以三个种子的单批中位数再取中位数。旧时延沿用 EXP134 在同一设备与输入批次的测量。",
        "",
        "各角色重载权重重新预测首 1,024 个窗口，并独立复算整体指标。"
        "三个 TiDE 的训练采样 SHA-256 与对应 Context 记录相同。"
        "正式运行写入全监控方法选择锁后才加载开发数据。",
        "",
        "[选型锁](selection_lock.json) · [记录和权重](cases.json) · [重载一致性](prediction_checks.json) · "
        "[逐站选型代价](selection_by_site.csv) · [配对结果](paired_tide_context.csv) · "
        "[全部分层结果](development_conditions.csv) · [逐建筑误差](development_per_building.csv)",
        "",
        "## 英文结果图",
        "",
    ])
    for name in figures:
        title, text = FIGURES[name]
        setup.extend([f"### {title}", "", f"![{title}](figures/{name}.png)", "",
                      f"{text} [PDF](figures/{name}.pdf) · [SVG](figures/{name}.svg)", ""])
    setup.extend([
        "## 证据边界", "",
        "上述对照适用于固定的短期 BDG2 任务及历史暴露开发站。"
        "架构参数量、训练目标与实际推理成本一并披露。后续独立评价需先冻结方法、权重与待验证主张。",
    ])
    (out / "REPORT.md").write_text("\n".join(setup) + "\n", encoding="utf-8")
