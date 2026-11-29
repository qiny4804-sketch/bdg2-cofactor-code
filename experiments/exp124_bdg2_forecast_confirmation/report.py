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

NAMES=dict(horizon_mix='Horizon mixing',feature_mix='Within-lead feature mixing',fixed_clean='FixedRead',
           context_huber='Context patch',lstm_huber='LSTM',tcn_huber='TCN',
           operator_huber='Operator',affine_huber='Affine',ridge='Ridge',ridge_balanced='Balanced Ridge',
           persistence='Persistence',daily_seasonal='Daily seasonal',weekly_seasonal='Weekly seasonal',seven_day_mean='Seven-day mean')
KEYS=('normalized_rmse','kwh_rmse')


def advancement(records,cfg,summary):
    reference=summary['reference_control_locked_on_monitor']
    refs=list(dict.fromkeys(reference if x=='monitor_locked_control' else x for x in cfg['advancement']['references']))
    checks=[]
    for control in refs:
        effects=compare(records,cfg['primary'],control,24000,'external_development')['effects']
        conditions={key+'_mean_improves':effects[key]['relative_improvement_of_seed_means']>0 for key in KEYS}
        conditions.update(raw_seed_requirement=effects['kwh_rmse']['winning_seeds']>=3,
                          raw_site_requirement=effects['kwh_rmse']['winning_sites']>=3)
        checks.append(dict(reference=control,checks=conditions,passed=all(conditions.values()),effects=effects))
    primary=aggregate(records,cfg['primary'],24000,'external_development')
    base=aggregate(records,cfg['advancement']['site_guard']['reference'],24000,'external_development')
    guards=[dict(metric=k,primary=primary['sites']['Gator'][k],control=base['sites']['Gator'][k],
                 passed=primary['sites']['Gator'][k]<=base['sites']['Gator'][k]) for k in KEYS]
    learned=all(r['selected_step']>0 for r in subset(records,cfg['primary'],24000))
    return dict(passed=all(c['passed'] for c in checks) and all(g['passed'] for g in guards) and learned,
                comparisons=checks,gator_guards=guards,all_primary_seeds_learned=learned,
                final_test_loaded=False,independent_superiority_established=False)


def report(out,summary,records,parts,cfg):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    methods=cfg['neural_methods']+cfg['ridge']['methods']+cfg['fixed_methods']
    color={m:plt.get_cmap('tab20')(i) for i,m in enumerate(methods)}
    roles=['monitor_full','external_development'];budget=24000
    from confirmation import build_confirmation
    pooled_summary,confirmation_decision=build_confirmation(out,cfg,records,summary['reference_control_locked_on_monitor'])
    fresh_original=advancement(records,cfg,summary)
    assert fresh_original['passed']==confirmation_decision['fresh_seed_confirmation']['passed']
    assert [r['checks'] for r in fresh_original['comparisons']]==[r['checks'] for r in confirmation_decision['fresh_seed_confirmation']['comparisons']]
    figure_names=[]
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.18})

    def save(fig,name,caption,seed_scope=None):
        fig.supxlabel('BDG2 hourly kWh | '+(seed_scope or 'fresh seeds52/53/54, mean individual-model metrics')+' | development previously exposed',fontsize=9)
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

    fig,axes=plt.subplots(2,4,figsize=(18,8),layout='constrained')
    for ax,m in zip(axes.ravel(),cfg['neural_methods']):
        rows=subset(records,m,budget);traces=[r['fit']['trace'] for r in rows]
        steps=[t['step'] for t in traces[0]]
        for field,label,style in [('monitor_kwh_rmse','Full selection monitor','-'),('train_kwh_rmse','Training proxy','--')]:
            values=np.array([[t[field] for t in trace] for trace in traces])
            ax.plot(steps,values.mean(0),style,label=label)
            ax.fill_between(steps,values.min(0),values.max(0),alpha=.15)
        ax.set(title=NAMES[m],xlabel='Optimizer updates',ylabel='Macro RMSE (kWh)')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('24 freshly trained trajectories | mean and seed range | all24k budgets retained')
    save(fig,'training','八种网络全部新训，各24000步×新种子52/53/54；训练代理与完整monitor曲线及种子范围全部保留。')

    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    for ax,key in zip(axes,KEYS):
        for m in cfg['neural_methods']+cfg['ridge']['methods']:
            groups=[aggregate(records,m,b,'external_development')['metrics'][key] for b in cfg['budget_caps']]
            ax.errorbar(cfg['budget_caps'],[g['mean'] for g in groups],yerr=[g['sd'] for g in groups],label=NAMES[m],color=color[m],capsize=2)
        ax.set(xlabel='Prefix budget of same24k cosine trajectory',ylabel='Normalized RMSE' if key==KEYS[0] else 'RMSE (kWh)')
    axes[1].legend(fontsize=7,ncol=2);fig.suptitle('No early pruning: 6k/12k/24k prefix choices, including regressions')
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
    tracked=['horizon_mix','feature_mix','fixed_clean','context_huber','lstm_huber']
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
        ax.barh(range(8),means,color=[color[m] for m in cfg['neural_methods']])
        ax.set_yticks(range(8),[NAMES[m] for m in cfg['neural_methods']]);ax.invert_yaxis();ax.set_xlabel(title)
    fig.suptitle('All methods freshly trained | forward excludes transfer and restoration')
    save(fig,'efficiency','全部24条新轨迹的参数、GPU前向与完整fit耗时；不使用旧种子训练时间替代本轮成本。')

    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    import torch
    from trainer import load_model
    from data import take
    probe=take(parts['monitor_full'],np.arange(64))
    x=torch.from_numpy(probe['X']/probe['scale'].astype(np.float32)[:,None]).cuda()
    cal=torch.from_numpy(probe['calendar']).cuda()
    diagnostic_rows=[]
    for column,m in enumerate(cfg['new_methods']):
        states=[]
        for record in subset(records,m,budget):
            model=load_model(record['fit'],cfg)
            state=model.mixing_audit(x,cal)
            states.append(state);diagnostic_rows.append({**state,'method':m,'seed':record['seed']})
        values=np.array([state['displacement_l2_by_lead'] for state in states])
        ax=axes[0,column];ax.plot(range(1,25),values.mean(0))
        ax.fill_between(range(1,25),values.min(0),values.max(0),alpha=.2)
        ax.set(title=NAMES[m],xlabel='Forecast hour',ylabel='Mean latent displacement (L2, internal units)')
        response=np.array([state['latent_response_matrix'] for state in states]).mean(0)
        ax=axes[1,column];im=ax.imshow(response,origin='lower',extent=(.5,24.5,.5,24.5),aspect='equal',cmap='viridis')
        ax.set(title='Fixed first input: finite latent perturbation',xlabel='Perturbed latent hour',ylabel='Responding latent hour')
        fig.colorbar(im,ax=ax,label='L2 response / perturbation epsilon')
    fig.suptitle('Internal nonlinear mixer only | top: fixed64 inputs, seed mean/range\nBottom: first fixed input, seed mean; known inputs only, no forecast-causality claim')
    save(fig,'forecast_mixing','内部混合器：上图为固定64个监控输入逐lead的潜在改变量，输入均值后种子均值/范围；下图为首个固定输入的潜在有限扰动响应，种子均值。不是预测雅可比、因果归因或精度收益证明。')
    write(out/'forecast_mixing_diagnostics.json',dict(rows=diagnostic_rows,selection_used=False,origins=64))

    focus=['horizon_mix','feature_mix','context_huber','fixed_clean']
    prior_seeds=set(cfg['confirmation']['prior_seeds'])
    prior_rows=[]
    from runtime import read as read_json
    prior_rows=read_json(out/'confirmation_history_access.json')
    old_records=read_json(Path(prior_rows['prior_run'])/'evaluation_records.json')
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,key in zip(axes,KEYS):
        for offset,label,source in [(-.18,'Prior seeds49/50/51',None),(0.,'Fresh seeds52/53/54',records),(.18,'Pooled6 seeds',pooled_summary)]:
            if source is None:groups=[aggregate(old_records,m,budget,'external_development')['metrics'][key] for m in focus]
            elif isinstance(source,list):groups=[aggregate(source,m,budget,'external_development')['metrics'][key] for m in focus]
            else:groups=[next(a for a in source['aggregates'] if a['method']==m and a['budget']==budget and a['role']=='external_development')['metrics'][key] for m in focus]
            ax.errorbar(np.arange(len(focus))+offset,[g['mean'] for g in groups],yerr=[g['sd'] for g in groups],fmt='o',capsize=3,label=label)
        ax.set_xticks(range(len(focus)),[NAMES[m].replace(' ','\n') for m in focus])
        ax.set_ylabel('Macro normalized RMSE' if key=='normalized_rmse' else 'Macro RMSE (kWh)')
    axes[0].legend(fontsize=8);fig.suptitle('Unchanged methods: prior3, fresh3 and pooled6 optimization seeds | mean +/- sample SD')
    save(fig,'round_confirmation','同一任务/结构/配方的原三种子、新三种子和合并六种子均值±样本SD；不筛种子、不将合并统计称独立数据。','prior3 vs fresh3 vs pooled6; individual-model metrics, no ensemble')

    refs=['feature_mix','context_huber','fixed_clean']
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    seed_colors=['#8db5d9','#b0c7df','#d2dfeb','#0069b4','#ef7d00','#159447']
    markers=['o','o','o','s','s','s']
    combined_comparisons=pooled_summary['comparisons']
    for ax,key in zip(axes,KEYS):
        for row,ref in enumerate(refs):
            effect=next(c for c in combined_comparisons if c['method']==cfg['primary'] and c['reference']==ref and c['budget']==budget and c['role']=='external_development')['effects'][key]
            for k,point in enumerate(effect['paired_seed_effects']):
                ax.scatter(100*point['relative_improvement'],row+(k-2.5)*.075,c=seed_colors[k],marker=markers[k],s=30,label='Seed '+str(point['seed']) if row==0 else None)
            ax.scatter(100*effect['relative_improvement_of_seed_means'],row,c='black',marker='D',s=38,label='Pooled ratio of means' if row==0 else None)
        ax.axvline(0,color='gray',ls='--');ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
        ax.set_yticks(range(len(refs)),['Horizon mixing vs '+NAMES[r] for r in refs])
        ax.set(xlabel='Relative improvement (%) | positive = lower error',title='Raw macro RMSE (kWh)' if key=='kwh_rmse' else 'Normalized macro RMSE')
    axes[1].tick_params(axis='y',labelleft=False)
    axes[1].legend(fontsize=8,loc='center left',bbox_to_anchor=(1.02,.5))
    fig.suptitle('All6 paired seed effects retained | circles: prior3; squares: fresh3; diamond: pooled ratio')
    save(fig,'paired_confirmation','对同参数、Context及FixedRead的全部六种子配对效应；圆点原种子、方点新种子，黑菱形为六种子指标均值之比。零线两侧退步/改善全部展示，无置信区间或独立窗口显著性推断。','all6 paired optimization seeds; prior49/50/51 + fresh52/53/54')

    decision=confirmation_decision;write(out/'advancement.json',decision)
    summary['advancement_passed']=decision['passed']
    lines=['# EXP124 Fresh seed confirmation findings','',f'冻结主项：{cfg["primary"]}；晋级：{decision["passed"]}。',
           '八种完整网络全部按新种子52/53/54各24000步重训，576000主要新更新；主项52另24000完整重放，共600000新更新/训练反向。Ridge18搜索/144系数全部新算；原三种子仅用于锁后合并指标，不算本轮新训练。',
           '开发已暴露；完整监控曾参与选权；最终测试未访问。两新网络同25337参数与初始张量，只有MLP混合轴（预测小时/每小时潜在特征）不同；完整Context路径及初始函数保留。较Context增加8760参数，不称与所有控制同容量或FLOPs匹配。',
           '时间/特征混合及联合解码均有先例，本轮为独立适配，不宣称原创性成立、旧失败已归因或官方方法复现。按冻结主项和全部强对照判断，保留所有退步。','',
           '| Model | Development raw RMSE kWh mean±SD | Normalized RMSE mean±SD |','|---|---:|---:|']
    for m in methods:
        group=aggregate(records,m,budget,'external_development')['metrics'];a,b=group['kwh_rmse'],group['normalized_rmse']
        lines.append(f'| {NAMES[m]} | {a["mean"]:.6f}±{a["sd"]:.6f} | {b["mean"]:.6f}±{b["sd"]:.6f} |')
    for title,caption in figure_names:
        lines+=['',f'![{title}](figures/{title}.png)','',caption,
                f'[PNG](figures/{title}.png) · [PDF](figures/{title}.pdf) · [SVG](figures/{title}.svg)']
    lines+=['','全部晋级检查与效应见advancement.json；审计范围见audit.json、optimizer_replay.json及preflight_result.json。',
            '未晋级则停止扩大本轮方案；不能把次候选或旧控制胜出改写为预设主项成功。机制消融与独立验证只有另立协议后开展。',
            'PyCharm日志、脚本返回状态和可取得的真实OS退出码分别记录，无截图要求。',
            '本轮为用户明确要求的再次确认，EXP123旧失败不改。推进要求新3种子原规则和合并6种子规则同时通过；仅表征优化随机性，最终站点封存。' ]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'report_artifacts.json',dict(figures=[x[0] for x in figure_names],formats=['png','pdf','svg']))
    return decision
