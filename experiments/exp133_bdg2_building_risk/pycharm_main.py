"""EXP133 Fit-only adaptive building-risk weighting."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys
sys.dont_write_bytecode=True
import argparse
import hashlib
import shutil
import time
import traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from runtime import HERE,read,write,sha,now,source_check,deterministic,output_hashes,experiment_lock
from models import configure,forward_model
from coordinate_features import attach_fixed_features
from data import verify_sources,read_metadata,load_role,take
from conditioning import fit_conditioner,augment
from objectives import components
from selection import prefix_choice
from trainer import fit_neural,fit_baselines,predict_saved,predict_baseline,load_model,predict_model,training_stream
from metrics import score_all,independent,prepare_groups
from aggregation import aggregate,summarize
from inheritance import check_inherited,protected_check,locked_parent_records,development_after_lock


def cfg_for(cfg,budget):
    return {**cfg,'training':{**cfg['training'],'max_updates':budget}}


def expected_counts(cfg):
    fits=len(cfg['new_methods'])*len(cfg['seeds'])
    return dict(fits=fits,updates=fits*cfg['training']['max_updates'],
        records=(len(cfg['neural_methods'])+len(cfg['ridge']['methods']))*len(cfg['seeds'])*len(cfg['budget_caps'])+len(cfg['fixed_methods']),
        replay_updates=cfg['training']['max_updates'])


def predict_record(record,part,cfg):
    return predict_saved(record['fit'],part,cfg) if record['kind']=='neural' else predict_baseline(record['fit'],part)


def record_fit(info,budget,kind,proxy,out,cfg,selection=None):
    seed=info.get('seed');method=info['method']
    name=f'{method}_seed{seed}_budget{budget}'
    row=dict(case_id=name,method=method,seed=seed,kind=kind,budget=budget,
             selected_step=info.get('selected_step'),selected_lambda=info.get('selected_lambda'),
             budget_sampled_exposures=budget*cfg['training']['batch_size'] if budget else 0,
             selection=selection,fit=info)
    prediction=predict_record(row,proxy,cfg)
    path=out/'monitor_predictions'/f'{name}.npy';path.parent.mkdir(exist_ok=True)
    np.save(path,prediction,allow_pickle=False)
    row['monitor_prediction_path']=str(path);row['monitor_prediction_sha256']=sha(path)
    row['monitor_full']=score_all(prediction,proxy,method,'selection_monitor_full',seed)
    row['selection_score']=components(prediction,proxy)['score']
    weight=info.get('weights_path',info.get('coefficients_path'))
    row.update(weight_path=weight,weight_sha256=sha(weight) if weight else None)
    if selection: assert abs(selection['selected_monitor_score']-row['selection_score'])<1e-10
    return row


def exposure_audit(records, train, cfg, out):
    checks = []
    for block, seeds in (('paired', cfg['seeds']), ('older', cfg['inherited_seeds'])):
        paired = [cfg['primary'], *cfg['paired_controls']]
        methods = paired if block == 'paired' else [m for m in cfg['neural_methods'] if m not in paired]
        for seed in seeds:
            digest = hashlib.sha256()
            counts = np.zeros(len(train['X']), dtype=np.int64)
            for step, indices in enumerate(training_stream(train, seed, cfg), 1):
                digest.update(indices.astype('<i8').tobytes())
                np.add.at(counts, indices, 1)
                if step not in cfg['budget_caps']:
                    continue
                expected = digest.hexdigest()
                if block == 'older':
                    for method in cfg['ridge']['methods']:
                        ridge = next(r for r in records if r['method'] == method and
                                     r['seed'] == seed and r['budget'] == step)
                        assert ridge['fit']['exposure_sha256'] == expected
                        assert ridge['fit']['training_exposures'] == int(counts.sum()) == step * cfg['training']['batch_size']
                if step == cfg['training']['max_updates']:
                    neural = [r for r in records if r['kind'] == 'neural' and r['seed'] == seed and r['budget'] == step]
                    assert {r['method'] for r in neural} == set(methods) and len(neural) == len(methods)
                    assert all(r['fit']['exposure_sha256'] == expected and r['fit']['updates_completed'] == step for r in neural)
                checks.append(dict(block=block, seed=seed, budget=step, sha256=expected, exposures=int(counts.sum()),
                                   unique_training_origins=int(np.count_nonzero(counts)),
                                   fraction_training_origins_seen=float(np.count_nonzero(counts) / len(counts)),
                                   origin_exposure_count_min=int(counts.min()), origin_exposure_count_max=int(counts.max()),
                                   nominal_exposures_per_origin=float(counts.sum() / len(counts)), true_epochs=False))
    write(out / 'exposure_audit.json', dict(passed=True, checks=checks, seed_blocks_disjoint=True,
                                          sampling='site -> building -> origin, with replacement'))


def audit(records,proxy,parts,cfg,out):
    groups={role:prepare_groups(part) for role,part in parts.items()}
    checks=[]
    for row in records:
        if row['weight_path']: assert sha(row['weight_path'])==row['weight_sha256']
        prediction=predict_record(row,proxy,cfg)
        assert np.array_equal(prediction,np.load(row['monitor_prediction_path'],allow_pickle=False))
        if row['kind']=='neural':
            selected,details=prefix_choice(row['fit'],row['budget'])
            assert selected['selected_step']==row['selected_step']
            assert details['checkpoint_sha256']==row['weight_sha256']
            assert row['selection']['candidate_checkpoints']==len([t for t in row['fit']['trace'] if t['step']<=row['budget']])
            if row['budget']==cfg['training']['max_updates']:
                cpu=load_model(row['fit'],cfg,device='cpu')
                cpu_prediction=predict_model(cpu,take(proxy,np.arange(64)))
                assert np.allclose(cpu_prediction,prediction[:64],rtol=2e-5,atol=1e-3)
        for role,part in parts.items():
            spec=row['evaluation_predictions'][role];path=Path(spec['path'])
            assert sha(path)==spec['sha256']
            values=np.load(path,mmap_mode='r',allow_pickle=False)
            actual=independent(values,part,groups[role])
            assert all(abs(actual[k]-row[role][k])<1e-10 for k in actual)
            first=predict_record(row,take(part,np.arange(min(1024,len(part['X'])))),cfg)
            assert np.array_equal(first,values[:len(first)])
            checks.append(dict(case_id=row['case_id'],role=role,full_population=True,
                               independent_metrics=actual,first1024_reload_exact=True))
    assert not any((out/f'access_{r}.json').exists() for r in ('final','locked_test'))
    assert sha(out/'final_selection.json')==read(out/'selection_commit.json')['selection_sha256']
    write(out/'audit.json',dict(passed=True,checks=checks,full_selection_monitor_reload_exact=True,
          same_exposure_streams=read(out/'exposure_audit.json')['passed'],
          original_targets_and_population=True,selection_unchanged=True,
          cpu64_full_budget_neural_tolerance=dict(rtol=2e-5,atol_kwh=1e-3),
          cached_group_metric_equivalence=read(HERE/'preflight_result.json')['cached_grouping_matches_original'],
          final_test_loaded=False,full_real_optimizer_replay=True,
          real_replay_optimizer_updates=cfg['training']['max_updates'],synthetic_exact_resume_replay=True,
          optimizer_replay_scope='Two new methods recovered on CPU/CUDA; primary first-seed complete real replay',
          preclip_gradient_statistics_recorded=True))


def real_replay(train,monitor,cfg,out,fits):
    from preflight import equal_tree
    replay_seed=cfg.get('replay_seed',cfg['seeds'][0]);assert replay_seed in cfg['seeds']
    original=next(f for f in fits if f['method']==cfg['primary'] and f['seed']==replay_seed)
    replay=fit_neural(cfg['primary'],replay_seed,train,monitor,cfg,out/'optimizer_replay'/cfg['primary'])
    a=torch.load(original['checkpoint_path'],map_location='cpu',weights_only=False)
    b=torch.load(replay['checkpoint_path'],map_location='cpu',weights_only=False)
    assert equal_tree(a['model_state'],b['model_state']) and equal_tree(a['optimizer_state'],b['optimizer_state'])
    assert a['exposure_sha256']==b['exposure_sha256'] and a['selected_step']==b['selected_step']
    assert equal_tree(a['torch_rng_state'],b['torch_rng_state'])
    assert equal_tree(a['cuda_rng_states'],b['cuda_rng_states'])
    assert equal_tree(a['building_risk_state'],b['building_risk_state'])
    assert original['building_risk_profile']['sha256']==replay['building_risk_profile']['sha256']
    assert len(a['trace'])==len(b['trace'])
    for left,right in zip(a['trace'],b['trace']):
        assert {k:v for k,v in left.items() if k!='elapsed_seconds'}=={k:v for k,v in right.items() if k!='elapsed_seconds'}
    write(out/'optimizer_replay.json',dict(passed=True,method=cfg['primary'],seed=replay_seed,updates=cfg['training']['max_updates'],
          complete_model_and_optimizer_exact=True,sampling_digest_equal=True,all_trace_values_except_walltime_exact=True,
          selected_step_equal=True,building_risk_state_exact=True,fit_seconds=replay['fit_seconds'],other_formal_trajectories_replayed=False))



def benchmark(records,proxy,cfg,out):
    part=take(proxy,np.arange(128))
    x=torch.from_numpy(part['X']/part['scale'].astype(np.float32)[:,None]).cuda()
    calendar=torch.from_numpy(part['calendar']).cuda();history_scale=torch.from_numpy(part['scale'].astype(np.float32)).cuda();rows=[]
    with torch.inference_mode():
        for row in records:
            if row['kind']!='neural' or row['budget']!=cfg['training']['max_updates']: continue
            model=load_model(row['fit'],cfg)
            for _ in range(5): forward_model(model,x,calendar,history_scale)
            values=[]
            for _ in range(20):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record();forward_model(model,x,calendar,history_scale);b.record();b.synchronize();values.append(a.elapsed_time(b))
            rows.append(dict(method=row['method'],seed=row['seed'],parameters=row['fit']['parameter_count'],
                             batch_size=128,median_gpu_forward_ms=float(np.median(values)),samples_gpu_forward_ms=values,
                             trajectory_fit_seconds=row['fit']['fit_seconds']))
    write(out/'efficiency.json',dict(rows=rows,trained_selected_weights=True,warmups=5,repetitions=20,
          includes='GPU forward pass; transformed objectives run during training only',
          excludes='Host transfer, normalization, anchor restoration, export and training'))


def independent_metric_verification(out):
    """Fresh vectorized recomputation from immutable original y/scale caches."""
    assert sha(out/'final_selection.json')==read(out/'selection_commit.json')['selection_sha256']
    inputs=read(HERE/'input_manifest.json');records=read(out/'evaluation_records.json');checks=[]
    for role,cache_role in [('monitor_full','monitor'),('external_development','external_development')]:
        spec=inputs['caches'][cache_role];assert sha(spec['path'])==spec['sha256']
        with np.load(spec['path'],allow_pickle=False) as archive:
            y=archive['y'].astype(np.float64);scale=archive['scale'].astype(np.float64)
            buildings=archive['building_id'];sites=archive['site_id']
        assert not set(sites)&{'Lamb','Bobcat','Peacock'}
        _,first,inverse,counts=np.unique(buildings,return_index=True,return_inverse=True,return_counts=True)
        _,site_inverse,site_counts=np.unique(sites[first],return_inverse=True,return_counts=True)
        for row in records:
            prediction_spec=row['evaluation_predictions'][role]
            assert sha(prediction_spec['path'])==prediction_spec['sha256']
            prediction=np.load(prediction_spec['path'],mmap_mode='r',allow_pickle=False)
            error=prediction.astype(np.float64)-y;actual={}
            for key,square in [('kwh_rmse',error**2),('normalized_rmse',(error/scale[:,None])**2)]:
                building_rmse=np.sqrt(np.bincount(inverse,weights=square.sum(1),minlength=len(first))/(24*counts))
                value=float((np.bincount(site_inverse,weights=building_rmse)/site_counts).mean())
                assert abs(value-row[role][key])<1e-9,(row['case_id'],role,key,value,row[role][key])
                actual[key]=value
            checks.append(dict(case_id=row['case_id'],role=role,independent_metrics=actual))
    write(HERE/'verification_receipts'/('metrics_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json'),
          dict(passed=True,at=now(),checks=checks,full_population=True,scope='Fresh cache y/scale and per-building/per-site vectorized sums; no model code reused',final_test_loaded=False))
    return len(checks)


def verify(out):
    source_check();cfg=read(HERE/'protocol.json');counts=expected_counts(cfg)
    assert read(out/'status.json')['state']=='completed'
    assert sha(out/'source_manifest.json')==sha(HERE/'source_manifest.json')
    assert read(out/'audit.json')['passed'] and read(out/'exposure_audit.json')['passed']
    assert read(out/'selection_commit.json')['selection_sha256']==sha(out/'final_selection.json')
    manifest=read(out/'output_manifest.json')['files'];assert output_hashes(out)==manifest
    for row in read(out/'evaluation_records.json'):
        if row['weight_path']:assert sha(row['weight_path'])==row['weight_sha256']
        for spec in row['evaluation_predictions'].values():assert sha(spec['path'])==spec['sha256']
    summary=read(out/'summary.json');assert summary['new_optimizer_updates']==counts['updates'] and summary['neural_fits']==counts['fits']
    assert summary['evaluation_records']==counts['records'] and not summary['final_test_loaded']
    assert summary['actual_new_gradient_passes']==counts['updates']+counts['replay_updates']
    assert summary['new_ridge_searches']==0 and summary['inherited_ridge_searches']==18
    assert summary['actual_total_optimizer_updates']==counts['updates']+counts['replay_updates']
    assert read(out/'audit.json')['full_real_optimizer_replay']
    assert read(out/'optimizer_replay.json')['building_risk_state_exact']
    diagnostics=read(out/'building_risk_diagnostics.json')
    assert diagnostics['passed'] and not diagnostics['final_test_loaded']
    assert len(diagnostics['rows'])==len(cfg['seeds'])*len(cfg['new_methods'])
    assert diagnostics['role']=='fit' and diagnostics['independent_float64_weight_reconstruction']
    independent_checks=independent_metric_verification(out)
    protected_check()
    assert not (out/'access_final.json').exists() and not (out/'access_locked_test.json').exists()
    print('EXP133_VERIFY_PASS',out,'hashed_files',len(manifest),'independent_metric_groups',independent_checks,flush=True)


class Tee:
    def __init__(self,original,log): self.original,self.log=original,log
    def write(self,value): self.original.write(value);self.log.write(value);self.log.flush()
    def flush(self): self.original.flush();self.log.flush()


def main():
    parser=argparse.ArgumentParser()
    for key in ('preflight','resume','verify'): parser.add_argument('--'+key,action='store_true')
    args=parser.parse_args()
    if args.preflight:
        from preflight import run
        run();return
    if args.verify: verify(Path(read(HERE/'active_run.json')['output']));return
    assert os.environ.get('PYCHARM_HOSTED')=='1','Formal training must run in PyCharm'
    source=source_check();cfg=read(HERE/'protocol.json');counts=expected_counts(cfg);runtime=deterministic()
    check_inherited()
    assert read(HERE/'preflight_result.json')['source_manifest_sha256']==sha(HERE/'source_manifest.json')
    if args.resume:
        out=Path(read(HERE/'active_run.json')['output'])
        assert read(out/'status.json')['state']!='completed'
        assert sha(out/'source_manifest.json')==sha(HERE/'source_manifest.json')
    else:
        if (HERE/'active_run.json').exists():
            old=Path(read(HERE/'active_run.json')['output'])
            raise RuntimeError('An EXP133 run already exists; inspect state and use Resume: '+str(old))
        out=HERE/'results'/('building_risk_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
        for rel in source['files']:
            target=out/'source'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(HERE/rel,target)
        shutil.copy2(HERE/'source_manifest.json',out/'source_manifest.json')
        shutil.copy2(HERE/'preflight_result.json',out/'preflight_result.json')
    write(HERE/'active_run.json',dict(output=str(out),pid=os.getpid()))
    original=sys.stdout,sys.stderr;log=(out/'console.log').open('a',encoding='utf-8')
    sys.stdout,sys.stderr=Tee(original[0],log),Tee(original[1],log)
    started=time.perf_counter();attempt=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    execution=dict(pycharm_hosted=os.environ.get('PYCHARM_HOSTED'),pid=os.getpid(),parent_pid=os.getppid(),
                   runtime=runtime,started_at=now(),resume=args.resume)
    write(out/f'execution_{attempt}.json',execution)
    if not (out/'execution.json').exists(): write(out/'execution.json',execution)
    write(out/'status.json',dict(state='running',phase='inputs',at=now()))
    try:
        verify_sources(out);metadata=read_metadata()
        train,encoder=load_role('fit',out,metadata=metadata)
        monitor,_=load_role('monitor',out,encoder,metadata)
        identity=read(HERE/'previous_data_identity.json')
        assert sha(Path(identity['run'])/'output_manifest.json')==identity['manifest_sha256']
        assert sha(out/'metadata_encoder.json')==identity['encoder_sha256']
        for role in ('fit','monitor'):
            assert read(out/f'access_{role}.json')['feature_sha256']==identity[role+'_feature_sha256']
        conditioning=fit_conditioner(train);assert conditioning==read(HERE/'conditioning_spec.json')
        assert conditioning['raw_unit_scale_kwh']==cfg['training']['raw_unit_scale_kwh']
        for role,part in (('fit',train),('monitor',monitor)):
            augmented,access=augment(part,conditioning);write(out/f'augmented_{role}.json',access)
            if role=='fit': train=augmented
            else: monitor=augmented
        write(out/'conditioning_train.json',conditioning);configure(train['context'].shape[-1],conditioning)
        train=attach_fixed_features(train,'fit',out);monitor=attach_fixed_features(monitor,'monitor',out);proxy=monitor
        write(out/'role_contract.json',dict(selection_monitor='All269859 training-site2017 monitor origins; used for weight selection',
              evaluation='External development441 buildings/5 sites, historically exposed',final_test_loaded=False,
              old_monthly_selector_used=False,monitor_not_an_independent_holdout_score=True))
        parent_records=locked_parent_records(cfg)
        records=[];fits=[]
        for seed in cfg['seeds']:
            for method in cfg['new_methods']:
                write(out/'status.json',dict(state='running',phase='training',method=method,seed=seed,
                      completed_neural_fits=len(fits),total_neural_fits=counts['fits'],at=now()))
                info=fit_neural(method,seed,train,proxy,cfg,out/'fits'/method/f'seed_{seed}');fits.append(info)
                for budget in cfg['budget_caps']:
                    chosen,selection=prefix_choice(info,budget)
                    records.append(record_fit(chosen,budget,'neural',proxy,out,cfg,selection))
                write(out/'records_progress.json',records);write(out/'fit_progress.json',fits)
        tick=time.perf_counter()
        write(out/'status.json',dict(state='running',phase='optimizer_replay',method=cfg['primary'],seed=cfg['seeds'][0],
              completed_neural_fits=len(fits),total_neural_fits=counts['fits'],at=now()))
        real_replay(train,proxy,cfg,out,fits)
        replay_seconds=time.perf_counter()-tick
        inheritance_checks=[]
        for parent in parent_records:
            row=record_fit(parent['fit'],parent['budget'],parent['kind'],proxy,out,cfg,parent.get('selection'))
            assert np.array_equal(np.load(row['monitor_prediction_path'],allow_pickle=False),np.load(parent['monitor_prediction_path'],allow_pickle=False))
            for key in ('normalized_rmse','kwh_rmse'):assert row['monitor_full'][key]==parent['monitor_full'][key]
            row['inherited']=True;row['parent_case_id']=parent['case_id'];records.append(row)
            inheritance_checks.append(dict(case_id=row['case_id'],complete_monitor_prediction_exact=True,parent_weight_sha256=parent['weight_sha256']))
        write(out/'inheritance_monitor_audit.json',dict(passed=True,records=inheritance_checks,inherited_neural_fits=cfg["cost"]["inherited_neural_fits"],inherited_optimizer_updates=cfg["cost"]["inherited_optimizer_updates"],development_predictions_read=False))
        for budget in (cfg['budget_caps'] if cfg['ridge']['new_methods'] else []):
            baseline_fits=fit_baselines(train,proxy,cfg_for(cfg,budget),out/'baselines'/f'budget_{budget}')
            for info in baseline_fits:
                if info['method'] in cfg['ridge']['methods']:
                    records.append(record_fit(info,budget,'ridge',proxy,out,cfg))
                elif budget==cfg['budget_caps'][0]:
                    records.append(record_fit(info,0,'fixed',proxy,out,cfg))
            write(out/'records_progress.json',records)
        assert len(records)==counts['records']
        ranking=[dict(method=m,mean_full_monitor_selection_score=float(np.mean([r['selection_score'] for r in records
                    if r['method']==m and r['budget'] in (0,cfg['training']['max_updates'])]))) for m in cfg['paired_controls']]
        reference=min(ranking,key=lambda r:(r['mean_full_monitor_selection_score'],cfg['controls'].index(r['method'])))['method']
        if (out/'selection_commit.json').exists():
            assert read(out/'final_selection.json') == records, 'Locked choices changed on resume'
            lock = read(out/'selection_commit.json')
            assert lock['selection_sha256'] == sha(out/'final_selection.json')
            assert lock['reference_control'] == reference and lock['control_ranking'] == ranking
        else:
            write(out/'final_selection.json', records)
            write(out/'selection_commit.json', dict(locked_at=now(), selection_sha256=sha(out/'final_selection.json'),
                  primary=cfg['primary'], reference_control=reference, predeclared_precision_reference=cfg['precision_reference'],
                  control_ranking=ranking, selection_role='Complete training-site monitor; geometric mean nRMSE/raw ratios to anchor',
                  final_test_loaded=False, development_evaluation_loaded=False))
        training_seconds=time.perf_counter()-started-replay_seconds
        from risk_diagnostics import run_diagnostics
        tick=time.perf_counter();run_diagnostics(fits,cfg,out);diagnosis_seconds=time.perf_counter()-tick
        tick=time.perf_counter();exposure_audit(records,train,cfg,out);exposure_audit_seconds=time.perf_counter()-tick
        external,_=load_role('external_development',out,encoder,metadata)
        external,access=augment(external,conditioning);write(out/'augmented_external_development.json',access)
        prior=Path(read(HERE/'infrastructure_origin.json')['latest_parent_run'])
        prior_manifest=read(prior/'output_manifest.json')['files']
        for role in ('fit','monitor','external_development'):
            relative=f'access_{role}.json';assert sha(prior/relative)==prior_manifest[relative]
            old,current=read(prior/relative),read(out/relative)
            assert all(old[k]==current[k] for k in ('origins','cache_sha256','feature_sha256'))
        external=attach_fixed_features(external,'external_development',out)
        parent_development=development_after_lock(out,cfg)
        write(out/'parent_development_access.json',dict(after_global_selection_lock=True,inherited_records=len(parent_development),at=now()))
        parts=dict(monitor_full=monitor,external_development=external)
        write(out/'status.json',dict(state='running',phase='evaluation',at=now()))
        tick=time.perf_counter()
        for row in records:
            row['evaluation_predictions']={}
            for role,part in parts.items():
                if role=='monitor_full':
                    path=Path(row['monitor_prediction_path']);prediction=np.load(path,allow_pickle=False)
                elif row.get('inherited'):
                    source=parent_development[row['case_id']]['evaluation_predictions'][role]
                    path=Path(source['path']);prediction=np.load(path,allow_pickle=False)
                else:
                    prediction=predict_record(row,part,cfg);path=out/'predictions'/role/f'{row["case_id"]}.npy'
                    path.parent.mkdir(parents=True,exist_ok=True);np.save(path,prediction,allow_pickle=False)
                row['evaluation_predictions'][role]=dict(path=str(path),sha256=sha(path),origins=len(prediction))
                row[role]=score_all(prediction,part,row['method'],role,row['seed'])
            write(out/'evaluation_progress.json',records)
        evaluation_seconds=time.perf_counter()-tick
        summary=summarize(records,cfg,reference)
        summary.update(training_and_selection_seconds=training_seconds,evaluation_seconds=evaluation_seconds,
                       exposure_audit_seconds=exposure_audit_seconds,building_risk_diagnostics_seconds=diagnosis_seconds,optimizer_replay_seconds=replay_seconds,
                       summed_neural_fit_seconds=sum(f['fit_seconds'] for f in fits))
        write(out/'evaluation_records.json',records);write(out/'summary.json',summary)
        write(out/'status.json',dict(state='running',phase='audit',at=now()))
        summary.update(audit_replay_optimizer_updates=counts['replay_updates'],
                       actual_total_optimizer_updates=counts['updates']+counts['replay_updates'],
                       actual_total_neural_sampled_exposures=(counts['updates']+counts['replay_updates'])*cfg['training']['batch_size'],
                       actual_new_gradient_passes=counts['updates']+counts['replay_updates'],gradient_passes_per_update=1,
                       new_ridge_searches=0,inherited_ridge_searches=18,ridge_cost_fields_scope='Inherited historical searches; no Ridge fit executed in this run',
                       selection_monitor_not_independent=True,inherited_optimizer_updates=cfg["cost"]["inherited_optimizer_updates"],inherited_neural_fits=cfg["cost"]["inherited_neural_fits"],matched_comparison_main_optimizer_updates=counts["updates"]+cfg["cost"]["inherited_optimizer_updates"])
        tick=time.perf_counter();audit(records,proxy,parts,cfg,out);summary['audit_seconds']=time.perf_counter()-tick
        tick=time.perf_counter();benchmark(records,proxy,cfg,out);summary['efficiency_seconds']=time.perf_counter()-tick
        from report import report
        write(out/'status.json',dict(state='running',phase='report',at=now()))
        tick=time.perf_counter();report(out,summary,records,parts,cfg);summary['report_seconds']=time.perf_counter()-tick
        write(out/'protected_experiments_after.json',protected_check())
        summary['attempt_total_seconds']=time.perf_counter()-started;write(out/'summary.json',summary)
        write(out/'status.json',dict(state='completed',at=now()))
        print('EXP133_COMPLETED',cfg['primary'],'reference',reference,'new_main_neural_updates',counts['updates'],
              'audit_replay_updates',counts['replay_updates'],flush=True)
    except BaseException:
        traceback.print_exc();write(out/'status.json',dict(state='failed_or_interrupted',at=now(),traceback=traceback.format_exc()));raise
    finally:
        sys.stdout,sys.stderr=original;log.close()
    write(out/'output_manifest.json',dict(files=output_hashes(out)));verify(out)


if __name__=='__main__':
    entry_code=0
    try:
        with experiment_lock():
            main()
    except SystemExit as error:
        entry_code=error.code if isinstance(error.code,int) else (0 if error.code is None else 1)
        raise
    except KeyboardInterrupt:
        entry_code=130
        raise
    except BaseException:
        entry_code=1
        raise
    finally:
        write(HERE/'execution_receipts'/('entry_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json'),
              dict(at=now(),pid=os.getpid(),argv=sys.argv,script_return_status=entry_code,
                   scope='Python entry exception/SystemExit state; OS process exit is separately recorded by IDE if returned',
                   pycharm_hosted=os.environ.get('PYCHARM_HOSTED')))
