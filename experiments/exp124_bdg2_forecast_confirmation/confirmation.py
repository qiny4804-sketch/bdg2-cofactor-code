"""Fresh-seed confirmation and transparent prior+fresh six-seed aggregation.

The prior round is immutable and remains a failed prior gate. This module reads
its locked metric records after the new global lock, never its raw arrays or
prediction arrays. Pooling measures optimization variability, not new data.
"""
from __future__ import annotations
import math
from pathlib import Path
from runtime import HERE,read,write,sha,now
from aggregation import aggregate,compare,subset

KEYS=('normalized_rmse','kwh_rmse')
ROLES=('monitor_full','external_development')


def merge_records(prior,current,cfg):
    old=cfg['confirmation']['prior_seeds'];fresh=cfg['seeds']
    assert not set(old)&set(fresh)
    trained=cfg['neural_methods']+cfg['ridge']['methods']
    expected=len(trained)*len(fresh)*len(cfg['budget_caps'])+len(cfg['fixed_methods'])
    assert len(prior)==len(current)==expected
    for rows,seeds in ((prior,old),(current,fresh)):
        assert {r['seed'] for r in rows if r['kind']!='fixed'}==set(seeds)
        assert len({(r['method'],r['seed'],r['budget']) for r in rows})==len(rows)
        for method in trained:
            for seed in seeds:
                assert {r['budget'] for r in rows if r['method']==method and r['seed']==seed}==set(cfg['budget_caps'])
    assert not any(r.get('inherited') for r in current)
    for method in cfg['fixed_methods']:
        a=next(r for r in prior if r['method']==method)
        b=next(r for r in current if r['method']==method)
        assert a['seed'] is None and b['seed'] is None and a['budget']==b['budget']==0
        assert all(a[role]==b[role] for role in ROLES),'Deterministic reference changed'
    pooled=[r for r in prior if r['kind']!='fixed']+list(current)
    assert len(pooled)==2*(expected-len(cfg['fixed_methods']))+len(cfg['fixed_methods'])
    assert len({(r['method'],r['seed'],r['budget']) for r in pooled})==len(pooled)
    return pooled


def load_prior_after_lock(out,cfg,current):
    out=Path(out)
    assert sha(out/'final_selection.json')==read(out/'selection_commit.json')['selection_sha256']
    assert not read(out/'selection_commit.json')['development_evaluation_loaded']
    assert (out/'access_external_development.json').exists()
    spec=read(HERE/cfg['confirmation']['origin_file']);prior=Path(spec['prior_run'])
    assert sha(prior/'output_manifest.json')==spec['prior_output_manifest_sha256']
    manifest=read(prior/'output_manifest.json')['files']
    for name in ('evaluation_records.json','selection_commit.json','final_selection.json','source_manifest.json','advancement.json'):
        assert sha(prior/name)==manifest[name]
    assert sha(prior/'final_selection.json')==read(prior/'selection_commit.json')['selection_sha256']
    immutable=('models.py','trainer.py','objectives.py','data.py','conditioning.py','conditioning_spec.json',
               'reference_models.py','reference_ablation_model.py','legacy_models.py','legacy_ablation_model.py',
               'metrics.py','legacy_metrics.py','reference_metrics.py','selection.py','input_manifest.json')
    for name in immutable:
        assert sha(HERE/name)==manifest['source/'+name],name
    old_cfg=read(prior/'source'/'protocol.json')
    assert old_cfg['training']==cfg['training']
    for name in ('neural_methods','controls','budget_caps','fixed_methods'):
        assert old_cfg[name]==cfg[name],name
    for name in ('methods','lambdas','weighted_form','numerical_validity'):
        assert old_cfg['ridge'][name]==cfg['ridge'][name]
    for role in ('fit','monitor','external_development'):
        a,b=read(prior/('access_'+role+'.json')),read(out/('access_'+role+'.json'))
        for key in ('cache_sha256','feature_sha256'):
            assert a[key]==b[key],(role,key)
    assert read(prior/'advancement.json')['passed'] is False
    old_rows=read(prior/'evaluation_records.json')
    pooled=merge_records(old_rows,current,cfg)
    receipt=dict(prior_run=str(prior),prior_manifest_sha256=spec['prior_output_manifest_sha256'],
                 prior_metric_records_sha256=manifest['evaluation_records.json'],
                 old_metric_rows=len(old_rows),fresh_metric_rows=len(current),pooled_metric_rows=len(pooled),
                 prior_seeds=cfg['confirmation']['prior_seeds'],fresh_seeds=cfg['seeds'],
                 fixed_references_counted_once=True,old_failed_gate_preserved=True,
                 unchanged_model_training_and_task_checked=True,after_new_global_lock=True,
                 prior_prediction_or_raw_arrays_loaded=False,final_test_loaded=False)
    return pooled,receipt


def gate(records,cfg,reference,seed_requirement):
    refs=list(dict.fromkeys(reference if x=='monitor_locked_control' else x for x in cfg['advancement']['references']))
    comparisons=[]
    for ref in refs:
        effects=compare(records,cfg['primary'],ref,24000,'external_development')['effects']
        checks={key+'_mean_improves':effects[key]['relative_improvement_of_seed_means']>0 for key in KEYS}
        checks.update(raw_seed_requirement=effects['kwh_rmse']['winning_seeds']>=seed_requirement,
                      raw_site_requirement=effects['kwh_rmse']['winning_sites']>=3)
        comparisons.append(dict(reference=ref,checks=checks,effects=effects,passed=all(checks.values())))
    a=aggregate(records,cfg['primary'],24000,'external_development')
    b=aggregate(records,'context_huber',24000,'external_development')
    guards=[dict(metric=k,primary=a['sites']['Gator'][k],control=b['sites']['Gator'][k],
                 passed=a['sites']['Gator'][k]<=b['sites']['Gator'][k]) for k in KEYS]
    learned=all(r['selected_step']>0 for r in subset(records,cfg['primary'],24000))
    return dict(passed=all(r['passed'] for r in comparisons) and all(g['passed'] for g in guards) and learned,
                comparisons=comparisons,gator_guards=guards,all_primary_seeds_learned=learned,
                raw_seed_requirement=seed_requirement,final_test_loaded=False,
                independent_superiority_established=False)


def compute(out,cfg,current,reference):
    pooled,receipt=load_prior_after_lock(out,cfg,current)
    methods=cfg['neural_methods']+cfg['ridge']['methods']+cfg['fixed_methods']
    aggregates=[aggregate(pooled,m,b,role) for role in ROLES for b in cfg['budget_caps'] for m in methods]
    comparisons=[compare(pooled,m,c,b,role) for role in ROLES for b in cfg['budget_caps']
                 for m in cfg['candidates'] for c in cfg['controls']]
    pooled_summary=dict(seeds=cfg['confirmation']['pooled_seeds'],metric_cases=len(pooled),
                        aggregates=aggregates,comparisons=comparisons,
                        fixed_references_counted_once=True,ensemble_predictions_scored=False,
                        scope='Six optimization seeds on the same exposed data, not independent data validation',
                        final_test_loaded=False)
    fresh=gate(current,cfg,reference,3)
    combined=gate(pooled,cfg,reference,cfg['confirmation']['pooled_rule']['raw_winning_seeds_at_least'])
    decision=dict(passed=fresh['passed'] and combined['passed'],fresh_seed_confirmation=fresh,
                  pooled_six_seed_check=combined,comparisons=fresh['comparisons'],
                  gator_guards=fresh['gator_guards'],all_primary_seeds_learned=fresh['all_primary_seeds_learned'],
                  final_test_loaded=False,independent_superiority_established=False,
                  prior_failed_gate_unchanged=True,
                  study_role='Explicit user-requested optimization seed confirmation; old failed gate not reclassified')
    return pooled_summary,decision,receipt


def build_confirmation(out,cfg,records,reference):
    summary,decision,receipt=compute(out,cfg,records,reference)
    write(Path(out)/'confirmation_history_access.json',dict(at=now(),**receipt))
    write(Path(out)/'pooled_summary.json',summary)
    write(Path(out)/'confirmation_decision.json',decision)
    return summary,decision


def verify_confirmation(out,cfg):
    out=Path(out);current=read(out/'evaluation_records.json')
    reference=read(out/'selection_commit.json')['reference_control']
    summary,decision,receipt=compute(out,cfg,current,reference)
    assert summary==read(out/'pooled_summary.json')
    assert decision==read(out/'confirmation_decision.json')==read(out/'advancement.json')
    prior=read(Path(read(HERE/'confirmation_origin.json')['prior_run'])/'evaluation_records.json')
    pooled=merge_records(prior,current,cfg)
    for group in summary['aggregates']:
        rows=subset(pooled,group['method'],group['budget'])
        for key in KEYS:
            values=[r[group['role']][key] for r in rows]
            mean=math.fsum(values)/len(values)
            sd=math.sqrt(math.fsum((v-mean)**2 for v in values)/(len(values)-1)) if len(values)>1 else 0.
            assert abs(mean-group['metrics'][key]['mean'])<1e-10
            assert abs(sd-group['metrics'][key]['sd'])<1e-10
    return dict(passed=True,pooled_metric_cases=len(pooled),pooled_aggregate_groups=len(summary['aggregates']),
                independent_fsum_mean_and_sample_sd=True,prior_raw_or_prediction_arrays_reloaded=False)


def check_statistics():
    # Synthetic complete metadata catches accidental removal of losing prior
    # seeds and duplication of deterministic anchors, with no real file access.
    methods=['horizon_mix','feature_mix','context_huber','fixed_clean']
    cfg=dict(neural_methods=methods,ridge=dict(methods=[]),fixed_methods=['anchor'],
             seeds=[52,53,54],budget_caps=[6000,12000,24000],
             confirmation=dict(prior_seeds=[49,50,51]))
    def metric(value):
        return dict(normalized_rmse=value,kwh_rmse=value,
                    sites=[dict(site_id='Gator',normalized_rmse=value,kwh_rmse=value)],
                    horizons={str(h):dict(normalized_rmse=value,kwh_rmse=value) for h in (6,12,24)})
    def round_rows(seeds):
        rows=[]
        for m in methods:
            for seed in seeds:
                for budget in cfg['budget_caps']:
                    value=1.1 if m=='horizon_mix' and seed in (49,50) else (.9 if m=='horizon_mix' else 1.)
                    rows.append(dict(method=m,seed=seed,budget=budget,kind='neural',selected_step=24000,
                                     monitor_full=metric(value),external_development=metric(value)))
        rows.append(dict(method='anchor',seed=None,budget=0,kind='fixed',selected_step=None,
                         monitor_full=metric(1.),external_development=metric(1.)))
        return rows
    pooled=merge_records(round_rows([49,50,51]),round_rows([52,53,54]),cfg)
    assert len(pooled)==73
    group=aggregate(pooled,'horizon_mix',24000,'external_development')
    assert group['metrics']['kwh_rmse']['n']==6
    assert abs(group['metrics']['kwh_rmse']['mean']-(1.1*2+.9*4)/6)<1e-15
    effect=compare(pooled,'horizon_mix','feature_mix',24000,'external_development')['effects']['kwh_rmse']
    assert effect['winning_seeds']==4 and len(effect['paired_seed_effects'])==6
    assert aggregate(pooled,'anchor',24000,'external_development')['metrics']['kwh_rmse']['n']==1
    return dict(passed=True,losing_prior_seeds_retained=True,six_seed_mean_checked=True,
                paired_wins_checked=True,deterministic_anchor_not_duplicated=True,real_values_read=False)
