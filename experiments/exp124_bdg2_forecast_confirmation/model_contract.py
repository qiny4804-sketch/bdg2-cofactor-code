"""Independent axis/index/autograd checks for EXP123; no real data arrays."""
from __future__ import annotations
import torch
from torch.nn import functional as F
import models


def inputs():
    index=torch.arange(168,dtype=torch.float64)
    x=(.8+.2*torch.sin(index/5.))[None].repeat(2,1)
    x[1]=x[1].flip(0)*.7+.1
    cal=(.3*torch.sin(torch.arange(2*24*26,dtype=torch.float64)/19.)).reshape(2,24,26)
    cal[:,:,7:]=cal[:,:1,7:].clone()
    return x,cal


def manual_block(block,h):
    centered=h-h.mean(-1,keepdim=True)
    n=centered/(centered.square().mean(-1,keepdim=True)+block.norm.eps).sqrt()
    n=n*block.norm.weight+block.norm.bias
    update=torch.empty_like(h)
    first,last=block.network[0],block.network[2]
    for sample in range(len(h)):
        for slot in range(24):
            vector=n[sample,:,slot] if block.across_horizon else n[sample,slot,:]
            value=last.weight@F.gelu(first.weight@vector+first.bias)+last.bias
            if block.across_horizon:update[sample,:,slot]=value
            else:update[sample,slot,:]=value
    return h+.5*update


def activate(net):
    with torch.no_grad():
        net.head[-1].weight.copy_(torch.linspace(-.12,.16,32,dtype=torch.float64)[None])
        net.head[-1].bias.fill_(.013)
        net.head[0].weight[:,-24:].copy_(torch.linspace(-.08,.11,64*24,dtype=torch.float64).reshape(64,24))


def run_checks():
    models.configure(19)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(49);primary=models.Forecast('horizon_mix').double()
        torch.manual_seed(49);control=models.Forecast('feature_mix').double()
        torch.manual_seed(49);base=models.Forecast('context_huber').double()
        counts={m:int(sum(p.numel() for p in models.Forecast(m).parameters())) for m in models.METHODS}
        assert counts['horizon_mix']==counts['feature_mix']==25337
        assert counts['context_huber']==16577
        assert primary.state_dict().keys()==control.state_dict().keys()
        assert all(torch.equal(t,control.state_dict()[n]) for n,t in primary.state_dict().items())
        for n,t in base.state_dict().items():
            candidate=primary.state_dict()[n]
            if n=='head.0.weight':candidate=candidate[:,:t.shape[1]]
            assert torch.equal(t,candidate),n
        assert torch.count_nonzero(primary.head[0].weight[:,-24:])==0
        x,cal=inputs()
        assert torch.equal(primary(x,cal),torch.zeros(2,24,dtype=torch.float64))
        with torch.no_grad():
            for net in (primary,control,base):
                net.head[-1].weight.copy_(torch.linspace(-.12,.16,32,dtype=torch.float64)[None])
                net.head[-1].bias.fill_(.013)
        assert torch.allclose(primary(x,cal),base(x,cal),atol=1e-12,rtol=1e-12)
        assert torch.allclose(control(x,cal),base(x,cal),atol=1e-12,rtol=1e-12)
        activate(primary);activate(control)
        assert all(torch.equal(t,control.state_dict()[n]) for n,t in primary.state_dict().items())
        assert torch.equal(primary.backbone_features(x,cal),control.backbone_features(x,cal))
        results={}
        for method,net in (('horizon_mix',primary),('feature_mix',control)):
            h=net.latent_encoder(net.backbone_features(x,cal))
            expected=h
            for block in net.forecast_blocks:expected=manual_block(block,expected)
            assert torch.allclose(net.mix_latent(h),expected,atol=2e-13,rtol=2e-13)
            # Isolate the new mixer from shared observed-history/context paths.
            altered=h.clone();altered[:,17,:]+=.01*torch.linspace(-1,1,24,dtype=torch.float64)
            shift=net.mix_latent(altered)-net.mix_latent(h)
            other=torch.cat((shift[:,:17],shift[:,18:]),dim=1)
            cross=float(other.abs().max().detach())
            if method=='horizon_mix':assert cross>1e-8
            else:assert cross==0
            # Only known clock coordinates of another forecast hour change.
            alternate=cal.clone();alternate[:,17,0]+=.01
            forecast_cross=float((net(x,alternate)[:,4]-net(x,cal)[:,4]).abs().max().detach())
            if method=='horizon_mix':assert forecast_cross>1e-12
            else:assert forecast_cross==0
            net.zero_grad(set_to_none=True)
            (net(x,cal)*torch.linspace(.3,1.7,48,dtype=torch.float64).reshape(2,24)).sum().backward()
            norms={}
            for name in ('latent_encoder','forecast_blocks'):
                module=getattr(net,name)
                assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in module.parameters())
                norms[name]=float(sum(p.grad.square().sum() for p in module.parameters()).sqrt())
                assert norms[name]>1e-12
            net.zero_grad(set_to_none=True)
            assert torch.autograd.gradcheck(lambda a,b:net(a,b),(x[:1].clone().requires_grad_(True),cal[:1].clone().requires_grad_(True)),eps=1e-6,atol=2e-5,rtol=2e-4,fast_mode=True)
            with torch.no_grad():
                stress=torch.zeros(3,168,dtype=torch.float64);stress[1]=1.;stress[2,48]=168.
                assert torch.isfinite(net(stress,cal[:1].expand(3,-1,-1))).all()
                detail=net.mixing_audit(x,cal)
            if method=='feature_mix':assert detail['latent_response_offdiagonal_max']==0
            results[method]=dict(independent_axis_loops_match=True,
                                 isolated_cross_lead_max_abs_change=cross,
                                 known_clock_other_lead_forecast_change=forecast_cross,
                                 added_module_gradient_norms=norms,double_gradcheck=True,
                                 admissible_domain_stress_finite=True)
        assert not torch.equal(primary(x,cal),control(x,cal))
    return dict(passed=True,parameters=counts,pair_initial_tensors_exact=True,
                original_context_shared_initial_tensors_exact=True,zero_extra_head_columns=True,
                original_nonzero_context_function_equivalence_tolerance=1e-12,
                common_backbone_features_exact=True,only_mixing_axis_differs=True,
                all_new_parameters_active=True,model_checks=results,labels_used=False,
                no_whole_forecast_bound_claimed=True)
