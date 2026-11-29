"""Seed-paired descriptive comparisons; no independent-test claims."""
import numpy as np


KEYS=('normalized_rmse','kwh_rmse')


def subset(records,method,budget):
    rows=[r for r in records if r['method']==method and r['budget'] in (0,budget)]
    assert rows and len({r['seed'] for r in rows})==len(rows)
    return sorted(rows,key=lambda r: -1 if r['seed'] is None else r['seed'])


def describe(values):
    a=np.asarray(values,dtype=np.float64)
    return dict(mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else 0.,
                minimum=float(a.min()),maximum=float(a.max()),n=len(a))


def aggregate(records,method,budget,role):
    rows=subset(records,method,budget)
    sites=sorted({s['site_id'] for r in rows for s in r[role]['sites']})
    site_scores={s:{key:float(np.mean([next(v for v in r[role]['sites'] if v['site_id']==s)[key] for r in rows]))
                    for key in KEYS} for s in sites}
    return dict(method=method,budget=budget,role=role,seeds=[r['seed'] for r in rows],
                metrics={k:describe([r[role][k] for r in rows]) for k in KEYS},sites=site_scores,
                horizons={str(h):{k:float(np.mean([r[role]['horizons'][str(h)][k] for r in rows])) for k in KEYS}
                          for h in (6,12,24)},
                selected_steps=[r['selected_step'] for r in rows],
                deterministic_reference=rows[0]['kind']=='fixed')


def compare(records, method, reference, budget, role):
    a, b = aggregate(records, method, budget, role), aggregate(records, reference, budget, role)
    left, right = subset(records, method, budget), subset(records, reference, budget)
    left_seeds, right_seeds = set(a['seeds']), set(b['seeds'])
    is_paired = left_seeds == right_seeds or right_seeds == {None}
    if not is_paired and not left_seeds.isdisjoint(right_seeds):
        raise ValueError("Partial seed matching is outside the frozen comparison")
    reference_by_seed = {row['seed']: row for row in right}
    effects = {}
    for key in KEYS:
        paired = []
        if is_paired:
            for row in left:
                ref = reference_by_seed[None if right_seeds == {None} else row['seed']]
                paired.append(dict(seed=row['seed'], relative_improvement=1 - row[role][key] / ref[role][key],
                                   absolute_difference=row[role][key] - ref[role][key]))
        site_gain = {s: 1 - a['sites'][s][key] / b['sites'][s][key] for s in a['sites']}
        effects[key] = dict(relative_improvement_of_seed_means=1 - a['metrics'][key]['mean'] / b['metrics'][key]['mean'],
                            paired_seed_effects=paired,
                            paired_relative_summary=describe([p['relative_improvement'] for p in paired]) if paired else None,
                            winning_seeds=sum(p['relative_improvement'] > 0 for p in paired) if paired else None,
                            winning_sites=sum(v > 0 for v in site_gain.values()),
                            site_relative_improvements=site_gain)
    return dict(method=method, reference=reference, budget=budget, role=role, seed_paired=is_paired,
                method_seeds=a['seeds'], reference_seeds=b['seeds'], effects=effects)


def summarize(records,cfg,reference):
    methods=cfg['neural_methods']+cfg['ridge']['methods']+cfg['fixed_methods']
    roles=['monitor_full','external_development']
    aggregates=[aggregate(records,m,b,r) for r in roles for b in cfg['budget_caps'] for m in methods]
    comparisons=[compare(records,m,c,b,r) for r in roles for b in cfg['budget_caps']
                 for m in cfg['candidates'] for c in cfg['controls']]
    effects=[]
    for role in roles:
        for method in cfg['neural_methods']+cfg['ridge']['methods']:
            short=subset(records,method,min(cfg['budget_caps']));long=subset(records,method,max(cfg['budget_caps']))
            values={}
            for key in KEYS:
                pairs=[dict(seed=a['seed'],relative_improvement=1-b[role][key]/a[role][key],
                            short=a[role][key],long=b[role][key]) for a,b in zip(short,long)]
                values[key]=dict(paired_seed_effects=pairs,
                    paired_relative_summary=describe([v['relative_improvement'] for v in pairs]),
                    winning_seeds=sum(v['relative_improvement']>0 for v in pairs))
            effects.append(dict(method=method,role=role,from_budget=min(cfg['budget_caps']),to_budget=max(cfg['budget_caps']),effects=values))
    fits=len(cfg['new_methods'])*len(cfg['seeds'])
    updates=fits*cfg['training']['max_updates'];batch=cfg['training']['batch_size']
    ridge_searches=len(cfg['ridge']['methods'])*len(cfg['inherited_seeds'])*len(cfg['budget_caps'])
    return dict(primary=cfg['primary'],reference_control_locked_on_monitor=reference,
                aggregates=aggregates,comparisons=comparisons,budget_effects=effects,
                seeds=cfg['seeds'],budget_caps=cfg['budget_caps'],
                new_optimizer_updates=updates,total_neural_sampled_exposures=updates*batch,
                per_trajectory_sampled_exposures=cfg['training']['max_updates']*batch,
                nominal_exposures_per_fit_origin=cfg['training']['max_updates']*batch/279668,
                neural_fits=fits,ridge_searches=ridge_searches,
                ridge_coefficient_candidates=ridge_searches*len(cfg['ridge']['lambdas']),
                ridge_computed_exposures=len(cfg['ridge']['methods'])*len(cfg['inherited_seeds'])*sum(cfg['budget_caps'])*batch,
                development_already_exposed=True,final_test_loaded=False,
                independent_superiority_established=False,metadata_as_released_availability_assumption=True,
                evaluation_records=len(records),uncertainty_scope=cfg['evaluation']['uncertainty'])
