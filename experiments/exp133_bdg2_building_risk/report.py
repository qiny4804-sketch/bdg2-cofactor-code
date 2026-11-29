"""Complete comparison figures; all methods, sites, seeds and regressions retained."""
from pathlib import Path
import os
import csv
import sys
import numpy as np
from runtime import HERE,read,write,sha
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'artifact_cache'/'matplotlib'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from aggregation import aggregate,compare,subset
from report_metrics import prepare,masks,conditional

NAMES=dict(adaptive_building_risk='Adaptive building risk',static_building_risk='Static building risk',fredf_context='FreDF (inherited, paired)',fixed_clean='FixedRead (inherited)',
           context_huber='Context patch (inherited, paired)',lstm_huber='LSTM (inherited)',tcn_huber='TCN (inherited)',
           operator_huber='Operator (inherited)',affine_huber='Affine (inherited)',ridge='Ridge (inherited)',ridge_balanced='Balanced Ridge (inherited)',
           persistence='Persistence',daily_seasonal='Daily seasonal',weekly_seasonal='Weekly seasonal',seven_day_mean='Seven-day mean')
KEYS=('normalized_rmse','kwh_rmse')


def advancement(records,cfg,summary):
    refs=cfg['advancement']['references']
    rule=cfg['advancement']
    checks=[]
    for control in refs:
        effects=compare(records,cfg['primary'],control,24000,'external_development')['effects']
        conditions={key+'_mean_improves':effects[key]['relative_improvement_of_seed_means']>0 for key in KEYS}
        conditions.update(raw_seed_requirement=effects['kwh_rmse']['winning_seeds']==rule['raw_winning_seeds'],
                          raw_site_requirement=effects['kwh_rmse']['winning_sites']>=rule['raw_winning_sites_at_least'])
        checks.append(dict(reference=control,checks=conditions,passed=all(conditions.values()),effects=effects))
    primary=aggregate(records,cfg['primary'],24000,'external_development')
    base=aggregate(records,cfg['advancement']['site_guard']['reference'],24000,'external_development')
    site=rule['site_guard']['site']
    guards=[dict(metric=k,primary=primary['sites'][site][k],control=base['sites'][site][k],
                 passed=primary['sites'][site][k]<=base['sites'][site][k]) for k in KEYS]
    learned=all(r['selected_step']>0 for r in subset(records,cfg['primary'],24000))
    return dict(passed=all(c['passed'] for c in checks) and all(g['passed'] for g in guards) and learned,
                comparisons=checks,gator_guards=guards,all_primary_seeds_learned=learned,
                final_test_loaded=False,independent_superiority_established=False)


def report(out,summary,records,parts,cfg):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    methods=cfg['neural_methods']+cfg['ridge']['methods']+cfg['fixed_methods']
    color={m:plt.get_cmap('tab20')(i) for i,m in enumerate(methods)}
    roles=['monitor_full','external_development'];budget=24000
    figure_names=[]
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.18})

    def save(fig,name,caption,scope='BDG2 hourly kWh | paired 58/59/60; older controls 52/53/54 | exposed development'):
        fig.supxlabel(scope,fontsize=9)
        for extension in ('png','pdf','svg'):
            fig.savefig(folder/(name+'.'+extension),dpi=160,bbox_inches='tight')
        plt.close(fig);figure_names.append((name,caption))

    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    for i,role in enumerate(roles):
        for j,key in enumerate(KEYS):
            groups=[aggregate(records,m,budget,role)['metrics'][key] for m in methods]
            axes[i,j].barh(np.arange(len(methods)),[g['mean'] for g in groups],xerr=[g['sd'] for g in groups],
                          color=[color[m] for m in methods],capsize=2)
            axes[i,j].set_yticks(np.arange(len(methods)),[NAMES[m] for m in methods]);axes[i,j].invert_yaxis()
            axes[i,j].set(title=role,xlabel='Macro normalized RMSE' if j==0 else 'Macro RMSE (kWh)')
    fig.suptitle('Full populations: all complete networks and strong controls | mean +/- sample SD')
    save(fig,'comparison','全量监控与已暴露开发全部方法，误差条为三种子样本标准差；固定方法无优化种子。')

    fig,axes=plt.subplots(3,3,figsize=(17,12),layout='constrained')
    for ax,m in zip(axes.ravel(),cfg['neural_methods']):
        rows=subset(records,m,budget);traces=[r['fit']['trace'] for r in rows]
        steps=[t['step'] for t in traces[0]]
        for field,label,style in [('monitor_kwh_rmse','Full selection monitor','-'),('train_kwh_rmse','Training proxy','--')]:
            values=np.array([[t[field] for t in trace] for trace in traces])
            ax.plot(steps,values.mean(0),style,label=label)
            ax.fill_between(steps,values.min(0),values.max(0),alpha=.15)
        ax.set(title=NAMES[m],xlabel='Optimizer updates',ylabel='Macro RMSE (kWh)')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('6 new + 21 inherited trajectories | seed mean and range | 24k updates per fit')
    save(fig,'training','断梯度 CRPS、FreDF 及 Context 各有三条新轨迹。其他五类学习对照的十五条轨迹按哈希继承。曲线展示训练代理、监控误差及各自的种子范围。')

    fig,axes=plt.subplots(1,2,figsize=(16,6),layout='constrained')
    for ax,key in zip(axes,KEYS):
        for m in cfg['neural_methods']+cfg['ridge']['methods']:
            groups=[aggregate(records,m,b,'external_development')['metrics'][key] for b in cfg['budget_caps']]
            ax.errorbar(cfg['budget_caps'],[g['mean'] for g in groups],yerr=[g['sd'] for g in groups],label=NAMES[m],color=color[m],capsize=2)
        ax.set(xlabel='Prefix budget of same24k cosine trajectory',ylabel='Normalized RMSE' if key==KEYS[0] else 'RMSE (kWh)')
    axes[1].legend(fontsize=7,loc='center left',bbox_to_anchor=(1.01,.5));fig.suptitle('No early pruning: 6k/12k/24k prefix choices, including regressions')
    save(fig,'budgets','同一24k长轨迹三个预算前缀，包含预算增加后退步；未根据开发选择预算。')

    sites=sorted(set(parts['external_development']['site_id']))
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for i,key in enumerate(KEYS):
        for m in methods:
            group=aggregate(records,m,budget,'external_development')
            axes[i,0].plot(sites,[group['sites'][s][key] for s in sites],marker='.',label=NAMES[m],color=color[m])
            axes[i,1].plot([6,12,24],[group['horizons'][str(h)][key] for h in (6,12,24)],marker='.',color=color[m],label=NAMES[m])
        for ax in axes[i]:ax.set_ylabel('Normalized RMSE' if i==0 else 'RMSE (kWh)')
        axes[i,0].set_xlabel('All development sites');axes[i,1].set_xlabel('Cumulative forecast horizon (hours)')
    axes[0,1].legend(fontsize=7,ncol=2);fig.suptitle('All sites, horizons and controls; three-seed means')
    save(fig,'sites_horizons','全部五站及6/12/24小时误差同时给出，Gator守卫按冻结双指标单独检查。')

    role='external_development';part=parts[role];full=[r for r in records if r['budget'] in (0,budget)]
    tracked=[cfg['primary'],*cfg['paired_controls'],'fixed_clean','lstm_huber']
    fig,axes=plt.subplots(len(sites),1,figsize=(14,3*len(sites)),layout='constrained');examples=[]
    for ax,site in zip(axes,sites):
        building=sorted(set(part['building_id'][part['site_id']==site]))[0]
        indices=np.flatnonzero(part['building_id']==building)
        indices=indices[np.argsort(part['origin_s'][indices],kind='stable')];index=int(indices[len(indices)//2])
        examples.append(dict(site=site,building=building,index=index,origin_s=int(part['origin_s'][index])))
        ax.plot(range(-47,1),part['X'][index,-48:],color='gray',label='Observed history')
        ax.plot(range(1,25),part['y'][index],color='black',lw=2,label='Observed future')
        ax.plot(range(1,25),part['baseline'][index],':',color='brown',label='Seven-day anchor')
        for m in tracked:
            values=np.array([np.load(r['evaluation_predictions'][role]['path'],mmap_mode='r')[index] for r in full if r['method']==m])
            ax.plot(range(1,25),values.mean(0),color=color[m],label=NAMES[m])
            ax.fill_between(range(1,25),values.min(0),values.max(0),color=color[m],alpha=.12)
        ax.set(title=f'{site} / {building}',ylabel='Hourly energy (kWh)',xlabel='Hours from forecast origin')
    axes[0].legend(ncol=4,fontsize=8);fig.suptitle('Fixed first-building / median-time examples; seed mean and range, not ensemble metrics')
    save(fig,'predictions','各站首栋ID、时间中位原点，保留全部案例及不利曲线；种子均值和范围只作展示。')
    write(out/'representative_examples.json',examples)

    prepared=prepare(part);conditions=masks(part,cfg);diagnostics=[];flat=[]
    for record in full:
        prediction=np.load(record['evaluation_predictions'][role]['path'],mmap_mode='r')
        values={k:conditional(prediction,prepared,mask) for k,mask in conditions.items()}
        diagnostics.append(dict(method=record['method'],seed=record['seed'],conditions=values))
        for name,value in values.items():
            flat.append(dict(method=record['method'],seed=record['seed'],condition=name,**{k:v for k,v in value.items() if k!='support'},**value['support']))
    write(out/'diagnostics.json',dict(rows=diagnostics,selection_used=False,all_targets_retained=True))
    with (out/'condition_metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    fig,axes=plt.subplots(1,2,figsize=(17,7),layout='constrained')
    for ax,key in zip(axes,KEYS):
        matrix=[]
        for m in methods:
            row=[]
            for condition in conditions:
                values=[r['conditions'][condition][key] for r in diagnostics if r['method']==m and r['conditions'][condition][key] is not None]
                row.append(float(np.mean(values)) if values else np.nan)
            matrix.append(row)
        im=ax.imshow(np.ma.masked_invalid(np.asarray(matrix)),aspect='auto',cmap='viridis')
        ax.set_xticks(range(len(conditions)),[x.replace('_','\n') for x in conditions],fontsize=8)
        ax.set_yticks(range(len(methods)),[NAMES[m] for m in methods]);ax.set_title(key)
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('Full development conditional metrics | fixed rules; empty support remains null; no selection')
    save(fig,'conditions','峰值事后分组、历史零值/尖峰与独占预测时域，支持量见CSV；没有按条件过滤主指标。')

    efficiency=read(out/'efficiency.json')['rows']
    fig,axes=plt.subplots(1,3,figsize=(17,6),layout='constrained')
    for ax,key,title in zip(axes,['parameters','median_gpu_forward_ms','trajectory_fit_seconds'],['Trainable parameters','GPU forward batch128 (ms)','24k fit wall time (s)']):
        means=[np.mean([r[key] for r in efficiency if r['method']==m]) for m in cfg['neural_methods']]
        ax.barh(range(len(cfg['neural_methods'])),means,color=[color[m] for m in cfg['neural_methods']])
        ax.set_yticks(range(len(cfg['neural_methods'])),[NAMES[m] for m in cfg['neural_methods']]);ax.invert_yaxis();ax.set_xlabel(title)
    fig.suptitle('Actual new fit cost vs explicitly inherited fit records | forward excludes transfer and restoration')
    save(fig,'efficiency','参数、GPU前向和完整轨迹时间；继承模型训练时间来自原记录，未冒称本轮新训练。')

    risk_traces = read(out / 'building_risk_diagnostics.json')['rows']
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout='constrained')
    for j, unit in enumerate(('History-normalized branch', 'Rescaled kWh branch')):
        for method in cfg['new_methods']:
            all_traces = [r['trace'] for r in risk_traces if r['method']==method]
            steps = [row['step'] for row in all_traces[0]]
            quantiles = np.asarray([[row['weight_quantiles'][j] for row in tr] for tr in all_traces])
            avg = quantiles.mean(axis=0)
            axes[0,j].plot(steps,avg[:,2],color=color[method],label=NAMES[method])
            axes[0,j].fill_between(steps,avg[:,1],avg[:,3],color=color[method],alpha=.16)
            drift = np.asarray([[row['mean_absolute_weight_drift'][j] for row in tr] for tr in all_traces])
            axes[1,j].plot(steps,drift.mean(axis=0),color=color[method],label=NAMES[method])
            axes[1,j].fill_between(steps,drift.min(axis=0),drift.max(axis=0),color=color[method],alpha=.16)
        axes[0,j].axhline(1.,ls='--',color='black',lw=.8,label='Sampler mean by design')
        axes[0,j].set(title=unit,ylabel='Building weight (dimensionless)',xlabel='Optimizer updates')
        axes[1,j].set(ylabel='Sampler mean absolute weight change',xlabel='Optimizer updates')
        axes[0,j].legend(fontsize=8)
        axes[1,j].legend(fontsize=8)
    fig.suptitle('Fit buildings only | static or adaptively updated loss weights')
    save(fig, 'building_risk_diagnostics', '上排为楼栋权重中位数及楼栋10–90分位，均按三个种子取均值。下排是按抽样权重加权的平均绝对变化，阴影为种子范围。',
         'BDG2 training population only | paired seeds 58/59/60 | no monitoring or development inputs')
    role = 'external_development'
    pairs = [(cfg['primary'], ref) for ref in cfg['advancement']['references']]
    labels = [NAMES[method] + '\nvs ' + NAMES[ref] for method, ref in pairs]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), layout='constrained')
    for ax, key in zip(axes, KEYS):
        for i, (method, ref) in enumerate(pairs):
            comparison = compare(records, method, ref, budget, role)
            assert comparison['seed_paired']
            effect = comparison['effects'][key]
            for j, point in enumerate(effect['paired_seed_effects']):
                ax.scatter(100*point['relative_improvement'], i+(j-1)*.12,
                           color=('#0069b4','#ef7d00','#159447')[j],
                           label='Seed '+str(point['seed']) if i == 0 else None)
            ax.scatter(100*effect['relative_improvement_of_seed_means'], i, c='black', marker='D',
                       label='Ratio of seed means' if i == 0 else None)
        ax.axvline(0, color='gray', linestyle='--')
        ax.set_yticks(range(len(pairs)), labels, fontsize=8)
        ax.invert_yaxis()
        ax.set(xlabel='Relative improvement (%) | positive = lower error',
               title='Raw macro RMSE (kWh)' if key == 'kwh_rmse' else 'Normalized macro RMSE')
    axes[1].tick_params(axis='y', labelleft=False)
    axes[1].legend(loc='center left', bbox_to_anchor=(1.01,.5), fontsize=8)
    fig.suptitle('Adaptive risk against three paired controls')
    save(fig, 'paired_effects', '主项相对固定权重、FreDF 和 Context 的配对种子效应。')

    decision=advancement(records,cfg,summary);write(out/'advancement.json',decision)
    summary['advancement_passed']=decision['passed']
    lines=['# EXP133 Building-risk weighting','',f'主项为 {cfg["primary"]}，晋级状态为 {decision["passed"]}。',
           '自适应与固定楼栋权重均用58/59/60从头完成24000步，六条新轨迹共144000次主要更新。',
           'FreDF 与 Context 权重按哈希继承完整预算配对结果，四项均为16,577参数点预测骨干，风险状态仅参与训练。完整监控用于选权。',
           '历史52/53/54对照单独标注。最终站点保持封存。','',
           '| Model | Development raw RMSE kWh mean±SD | Normalized RMSE mean±SD |','|---|---:|---:|']
    for m in methods:
        group=aggregate(records,m,budget,'external_development')['metrics'];a,b=group['kwh_rmse'],group['normalized_rmse']
        lines.append(f'| {NAMES[m]} | {a["mean"]:.6f}±{a["sd"]:.6f} | {b["mean"]:.6f}±{b["sd"]:.6f} |')
    for title,caption in figure_names:
        lines+=['',f'![{title}](figures/{title}.png)','',caption,
                f'[PNG](figures/{title}.png) · [PDF](figures/{title}.pdf) · [SVG](figures/{title}.svg)']
    lines+=['','晋级检查见 advancement.json。审计范围见 audit.json 及 preflight_result.json。',
            '主项按事前规则判断。独立数据验证需另行冻结协议。',
            'PyCharm日志、脚本返回状态和可取得的真实OS退出码分别记录，无截图要求。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'report_artifacts.json',dict(figures=[x[0] for x in figure_names],formats=['png','pdf','svg']))
    return decision
