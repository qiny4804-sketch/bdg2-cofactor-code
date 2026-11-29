"""Common full-origin metrics; no model/variant selection during scoring."""
import csv
import json
from pathlib import Path
import numpy as np


def write(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def csv_table(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def metric_rows(prediction,part,role,method,seed,horizons=(6,12,24)):
    prediction=np.asarray(prediction,dtype=np.float64)
    if prediction.shape!=part['y'].shape or not np.isfinite(prediction).all():
        raise ValueError('Invalid prediction shape or nonfinite prediction')
    buildings,first,inv,count=np.unique(part['building_id'],return_index=True,return_inverse=True,return_counts=True)
    bsites=part['site_id'][first];error=prediction-part['y'].astype(np.float64)
    normalized=error/part['scale'][:,None]
    tables={'building':[],'site':[],'aggregate':[]}
    for h in horizons:
        origin_measures=dict(normalized_rmse=np.mean(normalized[:,:h]**2,axis=1),
            kwh_rmse=np.mean(error[:,:h]**2,axis=1),normalized_mae=np.mean(np.abs(normalized[:,:h]),axis=1),
            negative_fraction=np.mean(prediction[:,:h]<0,axis=1))
        bmetrics={key:np.bincount(inv,weights=value,minlength=len(buildings))/count for key,value in origin_measures.items()}
        bmetrics['normalized_rmse']=np.sqrt(bmetrics['normalized_rmse']);bmetrics['kwh_rmse']=np.sqrt(bmetrics['kwh_rmse'])
        common=dict(role=role,method=method,seed=seed,horizon=int(h))
        for i,b in enumerate(buildings):
            tables['building'].append(dict(**common,building_id=str(b),site_id=str(bsites[i]),n_origins=int(count[i]),
                **{key:float(v[i]) for key,v in bmetrics.items()}))
        site_values=[]
        for site in np.unique(bsites):
            indices=bsites==site
            row=dict(**common,site_id=str(site),n_origins=int(count[indices].sum()),n_buildings=int(indices.sum()),
                **{key:float(v[indices].mean()) for key,v in bmetrics.items()})
            tables['site'].append(row);site_values.append(row)
        tables['aggregate'].append(dict(**common,n_origins=len(prediction),n_buildings=len(buildings),n_sites=len(site_values),
            **{key:float(np.mean([r[key] for r in site_values])) for key in bmetrics},
            kwh_absolute_error_p95_micro=float(np.quantile(np.abs(error[:,:h]),.95))))
    return tables


def summarize(tables,protocol):
    methods={};primary=protocol['primary']
    for role in protocol['evaluation']['roles']:
        methods[role]={}
        rows=[r for r in tables['aggregate'] if r['role']==role and r['horizon']==24]
        for method in dict.fromkeys(r['method'] for r in rows):
            subset=[r for r in rows if r['method']==method]
            sites={}
            for site in sorted({r['site_id'] for r in tables['site'] if r['role']==role and r['method']==method and r['horizon']==24}):
                sites[site]=float(np.mean([r['normalized_rmse'] for r in tables['site'] if r['role']==role and r['method']==method and r['horizon']==24 and r['site_id']==site]))
            methods[role][method]=dict(normalized_rmse=float(np.mean([r['normalized_rmse'] for r in subset])),
                kwh_rmse=float(np.mean([r['kwh_rmse'] for r in subset])),
                seed_min=float(min(r['normalized_rmse'] for r in subset)),seed_max=float(max(r['normalized_rmse'] for r in subset)),site_scores=sites,
                negative_fraction=float(np.mean([r['negative_fraction'] for r in subset])))
    external=methods['external_development'];p=external[primary];gate=protocol['engineering_gate'];checks={};all_pass=True
    for control in gate['required_controls']:
        c=external[control];ratio=p['normalized_rmse']/c['normalized_rmse'] if c['normalized_rmse'] else None
        site_ratios={s:p['site_scores'][s]/c['site_scores'][s] if c['site_scores'][s] else None for s in p['site_scores']}
        wins=sum(p['site_scores'][s]<c['site_scores'][s] for s in p['site_scores'])
        passed=bool(ratio is not None and ratio<=gate['maximum_primary_to_control_ratio'] and wins>=gate['minimum_winning_sites'] and all(x is not None and x<=gate['maximum_any_site_ratio'] for x in site_ratios.values()))
        checks[control]=dict(primary_to_control_ratio=ratio,winning_sites=wins,site_ratios=site_ratios,passed=passed);all_pass &= passed
    for ablation in gate['structural_ablations']:
        ratio=p['normalized_rmse']/external[ablation]['normalized_rmse'] if external[ablation]['normalized_rmse'] else None
        passed=ratio is not None and ratio<=gate['structural_maximum_ratio']
        checks[ablation]=dict(primary_to_ablation_ratio=ratio,passed=passed);all_pass &= passed
    raw_ratio=p['kwh_rmse']/external['mlp_direct']['kwh_rmse'] if external['mlp_direct']['kwh_rmse'] else None
    checks['raw_kwh_guard']=dict(primary_to_mlp_ratio=raw_ratio,passed=raw_ratio is not None and raw_ratio<=gate['raw_kwh_maximum_ratio_vs_mlp'])
    all_pass &= checks['raw_kwh_guard']['passed']
    rng=np.random.default_rng(protocol['evaluation']['bootstrap_seed']);intervals=[]
    for control in gate['required_controls']+gate['structural_ablations']:
        delta=np.array([p['site_scores'][s]-external[control]['site_scores'][s] for s in sorted(p['site_scores'])])
        boot=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(axis=1)
        intervals.append(dict(control=control,mean_primary_minus_control=float(delta.mean()),lower95=float(np.quantile(boot,.025)),upper95=float(np.quantile(boot,.975)),site_clusters=len(delta),scope='Exploratory conditional paired-site bootstrap; not selection-adjusted'))
    return dict(primary=primary,methods=methods,engineering_gate_passed=bool(all_pass),gates=checks,
        paired_site_intervals=intervals,real_neural_fits=len(protocol['neural_variants'])*len(protocol['seeds']),
        optimizer_updates=len(protocol['neural_variants'])*len(protocol['seeds'])*protocol['training']['max_updates'],
        real_ridge_fits=len(protocol['seeds']),final_test_loaded=False,scope='Exposed development, not final-test evidence')


def evaluate(output,parts,records,protocol):
    output=Path(output);tables={'building':[],'site':[],'aggregate':[]}
    for record in records:
        for role,path in record['predictions'].items():
            with np.load(path,allow_pickle=False) as f:
                prediction=f['prediction']
            result=metric_rows(prediction,parts[role],role,record['method'],record['seed'],protocol['evaluation']['horizons'])
            for key in tables:tables[key].extend(result[key])
    for key,rows in tables.items():
        csv_table(output/f'{key}_metrics.csv',rows)
    write(output/'metrics_rows.json',tables)
    summary=summarize(tables,protocol);write(output/'summary.json',summary)
    return tables,summary
