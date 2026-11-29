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

NAMES=dict(detached_crps='CRPS with detached scale input',fredf_context='FreDF adaptation',fixed_clean='FixedRead (inherited)',
           context_huber='Context patch',lstm_huber='LSTM (inherited)',tcn_huber='TCN (inherited)',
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

    def save(fig,name,caption,scope='BDG2 hourly kWh | fresh paired 58/59/60; inherited 52/53/54 | exposed development'):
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

    fig,axes=plt.subplots(2,4,figsize=(19,9),layout='constrained')
    for ax,m in zip(axes.ravel(),cfg['neural_methods']):
        rows=subset(records,m,budget);traces=[r['fit']['trace'] for r in rows]
        steps=[t['step'] for t in traces[0]]
        for field,label,style in [('monitor_kwh_rmse','Full selection monitor','-'),('train_kwh_rmse','Training proxy','--')]:
            values=np.array([[t[field] for t in trace] for trace in traces])
            ax.plot(steps,values.mean(0),style,label=label)
            ax.fill_between(steps,values.min(0),values.max(0),alpha=.15)
        ax.set(title=NAMES[m],xlabel='Optimizer updates',ylabel='Macro RMSE (kWh)')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('9 new + 15 inherited trajectories | seed mean and range | 24k updates per fit')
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
    tracked=cfg['new_methods']+['fixed_clean','lstm_huber']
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

    rows = read(out / 'distribution_diagnostics.json')['rows']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    hours = np.arange(1, 25)
    for method in (cfg['primary'],):
        selected = [r for r in rows if r['role'] == 'external_development' and r['method'] == method]
        for axis, key, factor in zip(axes, ('coverage80', 'width80_kwh'), (100., 1.)):
            values = factor*np.asarray([r['by_hour'][key] for r in selected])
            axis.plot(hours, values.mean(axis=0), label=NAMES[method])
            axis.fill_between(hours, values.min(axis=0), values.max(axis=0), alpha=.15)
    axes[0].axhline(80., ls='--', color='gray', label='Nominal 80%')
    axes[0].set(ylabel='Observed coverage (%)', xlabel='Forecast hour')
    axes[1].set(ylabel='Mean interval width (kWh)', xlabel='Forecast hour')
    axes[0].legend(fontsize=8)
    fig.suptitle('Central 80% Gaussian interval | scale-head diagnostic')
    save(fig, 'distribution_diagnostics', '完整开发集的中央80%区间覆盖率与宽度。窗口等权，阴影表示三种子范围。辅助指标不参与点预测晋级。',
         'BDG2 exposed development | paired seeds 58/59/60, origin-equal by hour')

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
    fig.suptitle('Fresh detached CRPS against two paired controls')
    save(fig, 'paired_effects', '主项相对新种子 FreDF 和 Context 的配对种子效应。')

    blocks = read(out/'seed_confirmation.json')['results']
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
    for i, ref in enumerate(cfg['paired_controls']):
        for j, key in enumerate(KEYS):
            ax = axes[i,j]
            for label, y, shade in (('exp129', 0, '#32658e'), ('exp130', 1, '#b55b24')):
                effect = blocks[label]['comparisons'][ref]['effects'][key]
                for off, point in zip((-.18, 0., .18), effect['paired_seed_effects']):
                    gain = 100*point['relative_improvement']
                    ax.scatter(gain, y+off, color=shade, s=35)
                    ax.annotate(str(point['seed']), (gain, y+off), xytext=(6,0), textcoords='offset points',
                                ha='left', va='center', fontsize=8)
            pooled = blocks['combined_descriptive']['comparisons'][ref]['effects'][key]
            ax.scatter(100*pooled['relative_improvement_of_seed_means'], 2, marker='D', color='black', s=35)
            ax.axvline(0., color='gray', linestyle='--')
            ax.set_yticks([0, 1, 2], ['EXP129', 'EXP130', 'Combined'])
            ax.set(ylim=(2.45, -.45), xlabel='Relative gain (%)',
                   title='vs '+NAMES[ref]+' | '+('raw RMSE (kWh)' if key=='kwh_rmse' else 'normalized RMSE'))
            ax.margins(x=.22)
    fig.suptitle('Detached CRPS paired effects across both optimization-seed blocks')
    save(fig, 'seed_confirmation', '保留两轮全部配对优化种子。菱形为六种子误差均值之比，各轮开发站相同。',
         'BDG2 exposed development | positive means lower error | same 24k cap')

    decision=advancement(records,cfg,summary);write(out/'advancement.json',decision)
    summary['advancement_passed']=decision['passed']
    lines=['# EXP130 Fresh detached CRPS confirmation','',f'主项为 {cfg["primary"]}，晋级状态为 {decision["passed"]}。',
           '断梯度 CRPS、FreDF 和 Context 各用58/59/60新种子完成24000步。九条新轨迹共216000次更新。',
           '断梯度 CRPS 保留原33参数尺度头，全部三项保留前轮训练目标。完整 monitor 用于选权。',
           '旧三种子及合并结果只作描述比较。最终站点保持封存。','',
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
