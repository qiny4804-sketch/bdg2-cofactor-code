"""Render the auditable research report and an evidence-stage manuscript."""

from statistics import mean, median

from artifact_audit import METRICS
from metrics import seed_summary
from plotting import RULE_NAMES
from selection_analysis import ordered_scores


FIGURES = {
    "01_overall_comparison": ("总体误差", "对同一批 24 小时预测计算两种宏 RMSE。点为种子均值，误差条为样本标准差。"),
    "02_site_effects": ("逐站表现", "相对七日均值的误差变化以百分比表示。负值为改善，正值为退步，五个开发站全部保留。"),
    "03_metric_ranks": ("评价尺度与排序", "排名以种子均值计算。每列复用同一批权重和预测窗口。"),
    "04_scale_conditions": ("历史尺度分层", "切点仅由拟合建筑确定。图给出两个预设对照及各组建筑、站点数。"),
    "05_building_use": ("建筑用途", "全部用途及缺失类别都列出。× 标出低于支持门槛的组。"),
    "06_training_validation": ("训练和监控轨迹", "展示七个神经方法的历史双指标分数。曲线为种子均值，阴影为种子范围。"),
    "07_forecast_horizons": ("预测时域", "用同一窗口的前 6、12、24 小时计算宏 RMSE，并展示全部方法。"),
    "08_fixed_forecasts": ("真实值与预测曲线", "每站按首个合格建筑 ID 和时间中位起点固定样本。深色为实测，方法曲线为种子均值，阴影为种子范围。"),
    "09_selection_transfer": ("选型规则迁移", "显示 monitor 锁定方法在开发集相对于事后最优方法的误差增量。三条规则复用相同候选模型和权重。"),
    "10_inference_efficiency": ("推理效率", "每个点是一个归档实例在固定 128 个监控窗口上的 9 次推理中位耗时。包含归一化、适用的数据传输和还原为 kWh。"),
}


def sd(row, key):
    deviation = row[f"{key}_seed_sd"]
    return f"{row[key]:.5g}" if deviation is None else f"{row[key]:.5g} ± {deviation:.3g}"


def assessment(dev, labels, leave):
    ranking = ordered_scores(dev["aggregate"], METRICS)
    raw = ranking["kwh_rmse"][0]
    norm = ranking["normalized_rmse"][0]
    raw_index = {row["method"]: i for i, row in enumerate(ranking["kwh_rmse"], 1)}
    norm_index = {row["method"]: i for i, row in enumerate(ranking["normalized_rmse"], 1)}
    n = len(raw_index)
    rho = 1 - 6 * sum((raw_index[m] - norm_index[m]) ** 2 for m in raw_index) / (n * (n * n - 1))
    leaders = {key: sorted({labels[row["method"]] for row in leave if row["metric"] == key and row["rank"] == 1})
               for key in METRICS}
    return (
        f"开发集原单位最优为 {labels[raw['method']]}（{raw['score']:.5g} kWh），"
        f"归一化最优为 {labels[norm['method']]}（{norm['score']:.5g}）。"
        f" 两种排名的 Spearman 相关为 {rho:.3f}。逐一排除一个开发站时，"
        f"原单位第一名范围为 {'、'.join(leaders['kwh_rmse'])}，"
        f"归一化第一名范围为 {'、'.join(leaders['normalized_rmse'])}。"
    )


def condition_text(dev, config, labels):
    rows = [r for r in dev["conditions"] if r["stratum"] == "history_scale" and r["n_buildings"]]
    support = {r["group"]: (r["n_buildings"], r["n_sites"], r["interpretation_support"]) for r in rows}
    summary = {(r["method"], r["group"]): r for r in seed_summary(rows, ("method", "group"))}
    result = ["| 历史尺度组 | 建筑 / 站点 | 预设对照 | Δ kWh RMSE | Δ nRMSE | 支持 |",
              "| --- | ---: | --- | ---: | ---: | --- |"]
    for group in config["scale_groups"]["labels"]:
        n, sites, support_ok = support.get(group, (0, 0, False))
        for candidate, reference in config["planned_contrasts"]:
            effects = [100 * (summary[candidate, group][key] / summary[reference, group][key] - 1)
                       for key in METRICS] if n else None
            formatted = " | ".join(f"{delta:+.2f}%" for delta in effects) if effects else "— | —"
            result.append(
                f"| {group} | {n} / {sites} | {labels[candidate]} vs {labels[reference]} | "
                f"{formatted} | {'达到预设门槛' if support_ok else '有限'} |"
            )
    return "\n".join(result)


def selection_text(rows, labels):
    result = ["| monitor 规则 | 锁定方法 | 开发尺度 | 排名 | 开发误差 | 事后最优 | 选择代价 |",
              "| --- | --- | --- | ---: | ---: | --- | ---: |"]
    for row in rows:
        result.append(f"| {RULE_NAMES[row['rule']]} | {labels[row['choice']]} | "
                      f"{RULE_NAMES[row['development_metric']]} | {row['development_rank']} | "
                      f"{row['development_score']:.5g} | {labels[row['retrospective_best']]} | {row['regret_pct']:+.3f}% |")
    return "\n".join(result)


def render_report(config, audit, out, monitor, dev, lock, transfer, leave, paired, figures, checks):
    labels = {method["id"]: method["label"] for method in config["methods"]}
    values = {r["method"]: r for r in seed_summary(dev["aggregate"], ("method",))}
    start = [
        "# EXP134 跨建筑负荷预测应用实证报告",
        "",
        "在 BDG2 上复用已锁定的 168 小时输入到 24 小时原单位 kWh 预测。这里的五个开发站已暴露。"
        " monitor 用于历史选权及本轮选型。最终站点继续封存。",
        "",
        "## 来源与公平性",
        "",
        "| 记录 | 本轮用途 | 核验源码数 | 历史锁定 |",
        "| --- | --- | ---: | --- |",
    ]
    for record in audit["history"]:
        start.append(f"| {record['experiment']} | {record['scope']} | {record['source_files']} | {record['selection_locked_at']} |")
    start.extend([
        "",
        "原始电力 CSV 仅做整文件哈希核对。预测来自相同窗口、角色、预处理和信息集。"
        " 输入包括历史负荷、可提前获得的日历和按发布时可用处理的建筑静态元数据。"
        " 分组仅使用建筑输入历史的窗口尺度中位数。窗口尺度为历史均值、下限 1 kWh。",
        "",
        "缓存含历史协议保留的困难样本，本轮按缓存原样计分。拟合窗口位于 2016 年，监控与开发窗口位于 2017 年。"
        " 逐角色重建供模型使用的年度周期、面积、用途和尺度特征，并与原冻结哈希对照。"
        " 宏 RMSE 先计算建筑内 RMSE，再等权平均站内建筑和全部站。归一化在计算建筑误差前逐窗口缩放。",
        "",
        f"纳入 {len(audit['cases'])} 个历史实例。每个神经实例训练预算为 24,000 次 AdamW 更新、batch 128，"
        "合计 3,072,000 次抽样曝光。Ridge 使用同预算抽样序列拟合系数。两组种子 52/53/54 和 58/59/60 独立描述。"
        " Context 与 FreDF 为同骨干同种子、同曝光序列的损失对照。"
        " 模型家族比较反映各自训练目标与网络的组合。固定基线各一次。本轮新增训练更新数为 0。",
        "",
        "## RQ1 评价尺度与站点稳定性",
        "",
        assessment(dev, labels, leave),
        "",
        "| 方法 | 来源 | 种子 | 参数量 | 24 h RMSE (kWh) | 24 h nRMSE |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ])
    for method in config["methods"]:
        row = values[method["id"]]
        params = next(c["parameters"] for c in audit["cases"] if c["method"] == method["id"])
        start.append(f"| {method['label']} | EXP{method['run']} | {row['seeds']} | {params:,} | "
                     f"{sd(row, 'kwh_rmse')} | {sd(row, 'normalized_rmse')} |")
    cuts = audit["scale_cutoffs_kwh"]
    body = [
        "", "表中 ± 为种子间样本标准差。窗口存在重叠，本文按建筑和站点解释差异。", "",
        "## RQ2 历史尺度与建筑用途", "",
        f"从 822 个拟合建筑计算的三等分切点为 {cuts[0]:.4f} 和 {cuts[1]:.4f} kWh。"
        " 切点归下组。主描述门槛为至少 20 栋建筑并覆盖 2 个站点，低支持类别仍完整列出。"
        " 用途与尺度结果属于开发集关联，可能随站点和用途组合变化。",
        "", condition_text(dev, config, labels), "",
        "## RQ3 monitor 选型与开发迁移", "",
        "每个候选先按原历史规则锁定权重，分别用全 monitor 原单位误差、归一化误差与双指标分数"
        " 对种子均值排序。双指标是相对于七日均值的两种误差比值几何均值。分数相同则按方法标识符字典序。"
        f" 本轮锁定时间为 {lock['locked_at']}。",
        "", selection_text(transfer, labels), "",
        "## 同骨干损失对照", "",
    ]
    pair = [row for row in paired if row["role"] == "external_development" and row["level"] == "aggregate"]
    for key in METRICS:
        diffs = [row[f"{key}_fredf_minus_context"] for row in pair]
        body.append(f"- {RULE_NAMES[key]} 的 FreDF 减 Context 差值均值为 {mean(diffs):+.5g}，"
                    f"三种子范围为 {min(diffs):+.5g} 至 {max(diffs):+.5g}，{sum(delta < 0 for delta in diffs)}/3 种子改善。")
    body.extend([
        "", "## 实际推理用时", "",
        "| 方法 | 设备 | 每 128 窗口中位耗时 (ms) |",
        "| --- | --- | ---: |",
    ])
    for method in config["methods"]:
        runs = [r for r in monitor["efficiency"] if r["method"] == method["id"]]
        body.append(f"| {method['label']} | {runs[0]['backend']} | {median(r['median_batch_ms'] for r in runs):.4f} |")
    body.extend([
        "",
        "从预先构建的 CPU 输入窗口到 CPU 端 kWh 预测计时。原始文件读取、窗口构造和一次性权重加载在计时范围之外。",
        "",
        "## 可核验证据",
        "",
        f"本轮复算 {checks['recomputed_cases']} 个角色 × 实例结果，与历史记录比较 "
        f"{checks['archived_groups']} 个汇总及逐站组。最大绝对差 {checks['archived_max_abs']:.3g}。"
        f" 逐实例每角色重新推理首 1,024 个窗口，{checks['bit_exact_reload_cases']}/{checks['reload_cases']} 个结果逐位一致，"
        f"最大原单位偏差 {checks['reload_max_abs_kwh']:.3g} kWh。",
        "",
        "[选型锁](selection_lock.json) · [历史与重载数值核验](analysis_checks.json) · [逐种子 NRMSE 与 kWh 误差](external_development_per_case.csv) · "
        "[逐站结果](external_development_per_site.csv) · [逐建筑结果](development_per_building.csv) · "
        "[分层结果](development_conditions.csv) · [留一开发站排序](leave_one_development_site_out.csv) · "
        "[同骨干配对结果](paired_context_fredf.csv) · [计时原始记录](inference.json)",
        "",
        "## 英文结果图",
        "",
    ])
    for i, figure in enumerate(figures, 1):
        title, caption = FIGURES[figure]
        body.extend([f"### 图 {i} {title}", "", f"![{title}](figures/{figure}.png)", "",
                     f"{caption} [PDF](figures/{figure}.pdf) · [SVG](figures/{figure}.svg)", ""])
    body.extend([
        "## 论文证据边界", "",
        "本轮覆盖统计口径、可见条件、开发迁移及推理成本。可重复性目前以三种子和五个已暴露开发站衡量。"
        " 季节性、线性和神经方法已同任务比较。TiDE 仍需单独核对来源、许可和实现后按正式预算训练。"
        " 最终站点证据仍待独立方案锁定后获取，论文主张和投稿摘要须据此定稿。",
    ])
    (out / "REPORT.md").write_text("\n".join(start + body) + "\n", encoding="utf-8")
    draft = [
        "# 面向未见建筑的短期负荷预测", "",
        "## 评价尺度、泛化稳定性与模型选择的实证研究", "",
        "论文工作稿，当前证据范围为已暴露的 BDG2 开发集。摘要与结论待 TiDE 对照及独立验证完成后定稿。", "",
        "### 1 引言", "",
        "跨建筑小时负荷预测需要在同一个训练流程中处理不同规模和用电模式的建筑。"
        " 面向配电与能耗监测的应用可能分别关注绝对负荷误差与建筑间可比较的相对误差。"
        " 即使预测保持固定，这两种关注也可能影响部署时的模型选择。",
        "",
        "本文检验三项研究问题：相同预测在两种尺度下的模型排序是否一致，输入历史负荷尺度和建筑用途如何关联性能，"
        "以及训练站 monitor 选出的全局模型在未见建筑开发站上有何选型代价。",
        "",
        "### 2 数据与任务", "",
        "Building Data Genome Project 2 提供多栋建筑的真实计量数据。"
        " 已冻结的处理流程产生拟合 279,668 个窗口、监控 269,859 个窗口和开发 137,695 个窗口。"
        " 输入为 168 小时历史负荷、预先可得的日历以及假定可得的静态元数据，目标为未来 24 个小时的电耗（kWh）。",
        "",
        "### 3 模型与评价", "",
        "比较季节性和持续性参考、两种 Ridge、仿射模型、LSTM、TCN、算子参考、FixedRead、Context patch 以及同骨干 FreDF 损失。"
        " 每个神经训练使用 24,000 次更新和三个冻结种子。"
        " 两个 RMSE 都依次在建筑内计算、在站点内等建筑平均、在站点间等权平均。"
        " 归一化使用每个窗口的历史负荷均值及 1 kWh 下限。"
        " 选型复用相同权重和候选，只替换完整 monitor 上的原单位、归一化或双指标全局准则。",
        "", "### 4 开发集实证", "", assessment(dev, labels, leave), "",
        condition_text(dev, config, labels), "", selection_text(transfer, labels), "",
        "![24 h 误差比较](figures/01_overall_comparison.png)", "",
        "![可见历史尺度分层](figures/04_scale_conditions.png)", "",
        "![固定样本预测](figures/08_fixed_forecasts.png)", "",
        "### 5 讨论", "",
        "开发集已经过历史方法迭代。建筑内的重叠窗口带来时序相关，种子离散只描述优化变化。"
        " 现阶段的排名、分层和选型代价作为明确的待验证观察。"
        " 同骨干损失归因使用真实配对种子。现代协变量基线、文献综述和独立站点评价是论文定稿的待补部分。",
        "", "[完整研究报告](REPORT.md)",
    ]
    (out / "PAPER_DRAFT.md").write_text("\n".join(draft) + "\n", encoding="utf-8")
