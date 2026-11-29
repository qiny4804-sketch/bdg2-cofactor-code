"""Synthetic-only engineering and exact recovery checks, no real value arrays."""
from pathlib import Path
import ast,copy,shutil,time,json
from datetime import datetime
import numpy as np
import torch
from runtime import HERE,read,write,sha,source_check,deterministic
from models import Forecast,configure,forward_model,NEW_METHODS
from conditioning import fit_conditioner,augment
from objectives import balanced_huber,cosine_lr,components,training_loss
from trainer import fit_neural,fit_baselines,training_stream,_ridge_features,predict_baseline
from selection import prefix_choice
from metrics import independent,prepare_groups,score_all
from reference_metrics import independent as original_independent
from inheritance import check_inherited,protected_check

def equal_tree(a,b):
    if torch.is_tensor(a): return torch.equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b


def synthetic_part(year):
    rng=np.random.default_rng(106)
    x=rng.uniform(1,3,(16,168)).astype(np.float32);scale=x.astype(np.float64).mean(1)
    anchor=x.astype(np.float64).reshape(-1,7,24).mean(1)
    calendar=rng.uniform(-1,1,(16,24,11)).astype(np.float32);context=rng.uniform(-1,1,(16,4)).astype(np.float32)
    calendar[:,:,7:]=context[:,None]
    return dict(X=x,y=(anchor+.2*scale[:,None]).astype(np.float32),scale=scale,baseline=anchor,calendar=calendar,context=context,
                building_id=np.repeat(['a1','a2','b1','b2'],4),site_id=np.repeat(['a','b'],8),
                origin_index=np.tile(np.arange(4)*24+168,4),
                origin_s=np.datetime64(f'{year}-06-01','s').astype(np.int64)+np.tile(np.arange(4),4)*86400)


def check_objective():
    value=torch.linspace(-2,2,48,dtype=torch.float64).reshape(2,24).requires_grad_()
    target=torch.full_like(value,.2);scale=torch.tensor([.5,12.],dtype=torch.float64);constant=3.
    actual,_,_=balanced_huber(value,target,scale,constant)
    error=value-target;raw=error*scale[:,None]/constant
    def formula(e): return torch.where(e.abs()<=1,.5*e.square(),e.abs()-.5).mean()
    expected=.5*formula(error)+.5*formula(raw)
    assert torch.allclose(actual,expected,rtol=1e-12,atol=1e-12)
    a=torch.autograd.grad(actual,value,retain_graph=True)[0];b=torch.autograd.grad(expected,value)[0]
    assert torch.allclose(a,b,rtol=1e-12,atol=1e-12)
    units=balanced_huber(value,target,scale*1000,constant*1000)[0]
    assert torch.allclose(actual,units,rtol=1e-12,atol=1e-12)


def recovery(method,device,train,monitor,small,root):
    started=time.perf_counter()
    config={**small,'training':{**small['training'],'device':device}}
    label=method+'_'+device
    full=fit_neural(method,42,train,monitor,config,root/(label+'_full'))
    stage=fit_neural(method,42,train,monitor,{**config,'training':{**config['training'],'max_updates':4}},root/(label+'_first'))
    resumed=root/(label+'_resumed');shutil.copytree(root/(label+'_first'),resumed,ignore=shutil.ignore_patterns('fit_result.json'))
    second=fit_neural(method,42,train,monitor,config,resumed)
    a=torch.load(full['checkpoint_path'],map_location='cpu',weights_only=False)
    b=torch.load(second['checkpoint_path'],map_location='cpu',weights_only=False)
    assert equal_tree(a['model_state'],b['model_state']) and equal_tree(a['optimizer_state'],b['optimizer_state'])
    assert a['exposure_sha256']==b['exposure_sha256'] and a['selected_step']==b['selected_step']
    assert len(a['trace'])==len(b['trace'])
    for left,right in zip(a['trace'],b['trace']):
        assert {k:v for k,v in left.items() if k!='elapsed_seconds'}=={k:v for k,v in right.items() if k!='elapsed_seconds'}
    chosen,_=prefix_choice(full,4);assert chosen['selected_step']==stage['selected_step']
    assert equal_tree(torch.load(chosen['weights_path'],map_location='cpu',weights_only=False)['model_state'],
                      torch.load(stage['weights_path'],map_location='cpu',weights_only=False)['model_state'])
    return dict(method=method,device=device,complete_state_optimizer_and_trace_equal=True,prefix_selection_exact=True,
                optimizer_updates_executed=16,preclip_gradient_statistics_exact=True,elapsed_seconds=time.perf_counter()-started)


def run(engineering=False):
    started=time.perf_counter()
    source=dict(files={}) if engineering else source_check()
    for file in HERE.glob('*.py'):
        ast.parse(file.read_text(encoding='utf-8-sig'),filename=str(file))
    runtime=deterministic()
    check_inherited();check_objective()
    root=HERE/'preflight_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    from report import plt
    figure=plt.figure();plt.plot([0,1],[0,1]);plt.xlabel('Synthetic input');plt.ylabel('Synthetic output')
    for extension in ('png','pdf','svg'):
        figure.savefig(root/('render_smoke.'+extension))
    plt.close(figure)
    import models
    contract=models.check_contract()
    from confirmation import check_statistics
    confirmation_contract=check_statistics()
    cfg=read(HERE/'protocol.json')
    configure(4)
    x=torch.rand(3,168,device='cuda');cal=torch.rand(3,24,11,device='cuda')
    cal[:,:,7:]=cal[:,:1,7:]
    scale=torch.tensor([1.,2.,10.],device='cuda');checks=[]
    for method in cfg['neural_methods']:
        torch.manual_seed(42);model=Forecast(method).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        assert torch.equal(model(x,cal),torch.zeros((3,24),device='cuda'))
        for tick in range(3):
            optimizer.zero_grad()
            loss,_,_=training_loss(model,x,cal,torch.full((3,24),.2,device='cuda'),scale,
                                   {**cfg['training'],'raw_unit_scale_kwh':2.},method)
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
        if method in NEW_METHODS:
            assert sum(float(p.grad.abs().sum()) for p in model.latent_encoder.parameters() if p.grad is not None)>0
            with torch.no_grad(): detail=model.mixing_audit(x,cal)
            assembled={**detail,'method':method,'seed':42,'origins':len(x)}
            assert json.loads(json.dumps(assembled,allow_nan=False))['method']==method
        model.eval();whole=model(x,cal)
        separate=torch.cat([model(x[i:i+1],cal[i:i+1]) for i in range(3)])
        assert torch.allclose(whole,separate,atol=2e-6,rtol=2e-6)
        other=x.clone();other[0]+=10
        assert torch.allclose(whole[1:],model(other,cal)[1:],atol=2e-6,rtol=2e-6)
        model.train()  # cuDNN LSTM supports input backward only in training mode.
        for values in (torch.zeros_like(x),torch.ones_like(x)*168):
            values.requires_grad_();prediction=model(values,cal)
            assert torch.isfinite(prediction).all() and torch.isfinite(torch.autograd.grad(prediction.sum(),values)[0]).all()
        checks.append(dict(method=method,finite_batch_independent=True))
    train,monitor=synthetic_part(2016),synthetic_part(2017)
    conditioner=fit_conditioner(train)
    changed=copy.deepcopy(train);changed['y'][:]=1e8
    assert conditioner==fit_conditioner(changed)
    train,_=augment(train,conditioner);monitor,_=augment(monitor,conditioner)
    configure(train['context'].shape[-1])
    small={**cfg,'seeds':[42],'training':{**cfg['training'],'max_updates':8,'cosine_total_updates':8,
           'batch_size':8,'validation_every':4,'extra_validation_steps':[2,6],
           'raw_unit_scale_kwh':conditioner['raw_unit_scale_kwh'],'device':'cpu'}}
    recover=[recovery(m,d,train,monitor,small,root) for m,d in
             [('horizon_mix','cpu'),('horizon_mix','cuda'),('feature_mix','cuda'),('feature_mix','cpu')]]
    baseline_probe=fit_baselines(train,monitor,small,root/'baseline_flow')
    assert len(baseline_probe)==6 and {r['method'] for r in baseline_probe}==set(cfg['ridge']['new_methods']+cfg['new_fixed_methods'])
    for baseline in baseline_probe:
        values=predict_baseline(baseline,monitor)
        assert values.shape==monitor['y'].shape and np.isfinite(values).all()
        if baseline['method'] in cfg['ridge']['methods']:
            assert baseline['reload_prediction_exact'] and baseline['training_exposures']==64
            assert len(baseline['candidates'])==len(cfg['ridge']['lambdas'])
    probe=train['y'].astype(np.float64)+np.arange(24)[None,:]*.01
    cached=independent(probe,train,prepare_groups(train));reference=original_independent(probe,train)
    assert all(abs(cached[k]-reference[k])<1e-12 for k in reference)
    result=dict(passed=True,runtime=runtime,model_contract=contract,confirmation_contract=confirmation_contract,model_checks=checks,recovery_checks=recover,
                balanced_objective_value_gradient_and_units_verified=True,cached_grouping_matches_original=True,
                 report_png_pdf_svg_smoke_passed=True,
                source_manifest_sha256=None if engineering else sha(HERE/'source_manifest.json'),
                elapsed_seconds=time.perf_counter()-started,real_dataset_loaded=False,formal_training_started=False,
                synthetic_updates=64+3*len(cfg['neural_methods']),synthetic_ridge_searches=2,synthetic_ridge_coefficient_candidates=16,synthetic_fixed_references=4)
    write(root/'result.json',result)
    write(HERE/('engineering_result.json' if engineering else 'preflight_result.json'),result)
    print('EXP124_PREFLIGHT_PASS',flush=True)


if __name__=='__main__':
    run(engineering=True)


