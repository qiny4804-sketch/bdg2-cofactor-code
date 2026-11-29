"""Numerical check of group slopes, lagged adaptation and identical inference."""

import copy
import numpy as np
import torch

import models
from building_risk import BuildingRisk, RISK_METHODS
from runtime import HERE, read


def run_checks():
    from preflight import synthetic_part
    from trainer import HierarchicalStream

    models.configure(19)
    nets = []
    for method in (*RISK_METHODS, "fredf_context", "context_huber"):
        torch.manual_seed(58)
        nets.append(models.Forecast(method))
    assert all(equal_tree(nets[0].state_dict(), net.state_dict()) for net in nets[1:])
    assert sum(p.numel() for p in nets[0].parameters()) == 16577
    x, cal = torch.rand(4, 168), torch.rand(4, 24, 26)
    cal[:, :, 7:] = cal[:, :1, 7:]
    with torch.no_grad():
        for net in nets:
            net.head[-1].weight.fill_(.1)
        assert all(torch.equal(nets[0](x, cal), net(x, cal)) for net in nets[1:])

    part = synthetic_part(2016)
    part["y"] += np.repeat([0., .2, .7, 3.], 4)[:, None].astype(np.float32)
    stream = HierarchicalStream(part, 58)
    settings = read(HERE / "protocol.json")["building_risk"]
    fixed = BuildingRisk(part, stream, 3., settings, "cpu", adaptive=False)
    adaptive = BuildingRisk(part, stream, 3., settings, "cpu", adaptive=True)
    assert torch.equal(fixed.initial_weights, adaptive.initial_weights)
    initial = fixed.initial.clone()
    smooth = torch.sqrt(initial + settings["epsilon"]**2)
    leaf = initial.clone().requires_grad_()
    torch.sqrt(leaf + settings["epsilon"]**2).sum().backward()
    assert torch.allclose(leaf.grad, .5 / smooth, atol=2e-7, rtol=2e-7)
    inverse = (1. / smooth) / (fixed.probability * (1. / smooth)).sum(0)
    capped = inverse.clamp(*settings["relative_cap"])
    weight = capped / (fixed.probability * capped).sum(0)
    assert torch.allclose(weight, fixed.initial_weights, atol=2e-7, rtol=2e-7)
    assert torch.allclose((weight * fixed.probability).sum(0), torch.ones(2))
    sample = torch.tensor([0, 2, 5, 12, 15])
    expected_groups = torch.tensor([0, 0, 1, 3, 3])
    assert torch.equal(fixed.group_index[sample], expected_groups)
    err = torch.linspace(-2, 2, 120).reshape(5, 24).requires_grad_()
    first_fixed = fixed.temporal_terms(err, 2.*err, sample)
    first_adaptive = adaptive.temporal_terms(err, 2.*err, sample)
    assert all(torch.equal(a, b) for a, b in zip(first_fixed, first_adaptive))
    assert torch.isfinite(torch.autograd.grad(sum(first_adaptive), err)[0]).all()
    raw = torch.stack((err, 2.*err), dim=-1).detach().numpy()
    expected = initial.numpy().copy()
    absolute = np.abs(raw)
    energies = np.where(absolute < 1., raw**2, 2.*absolute-1.).mean(axis=1)
    for i in (0, 1, 3):
        member = expected_groups.numpy() == i
        amount = 1. - (1. - settings["rate_per_sample"]) ** member.sum()
        expected[i] += amount * (energies[member].mean(0) - expected[i])
    assert np.allclose(adaptive.risk.numpy(), expected, atol=2e-7, rtol=2e-7)
    assert torch.equal(fixed.risk, initial) and not torch.equal(adaptive.risk, initial)
    assert fixed.seen.tolist()==adaptive.seen.tolist()==[2, 1, 0, 2]
    restored = BuildingRisk(part, stream, 3., settings, "cpu", adaptive=True)
    restored.load_state_dict(adaptive.state_dict(), 5)
    assert equal_tree(restored.state_dict(), adaptive.state_dict())
    return dict(passed=True, same_initial_parameters_and_forecast=True, point_parameters=16577,
                square_root_derivative=True, unit_normalization=True, lagged_first_update=True,
                repeated_group_ema=True, loss_gradient_finite=True, group_recovery=True,
                real_data_loaded=False)

def equal_tree(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


def check_control_equivalence(part,config):
    from objectives import training_loss,cosine_lr
    from control_objectives_reference import training_loss as old_loss
    from reference_fredf_objectives import training_loss as previous_fredf_loss
    rows=[]
    x=torch.from_numpy(part['X'][:4]/part['scale'][:4,None].astype('float32'))
    cal=torch.from_numpy(part['calendar'][:4])
    scale=torch.from_numpy(part['scale'][:4].astype('float32'))
    y=torch.from_numpy(((part['y'][:4]-part['baseline'][:4])/part['scale'][:4,None]).astype('float32'))
    for method in ('fixed_clean','context_huber','lstm_huber','tcn_huber','operator_huber','affine_huber','fredf_context'):
        torch.manual_seed(52);current=models.Forecast(method);reference=copy.deepcopy(current)
        opts=[torch.optim.AdamW(n.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay']) for n in (current,reference)]
        reference_loss=previous_fredf_loss if method=='fredf_context' else old_loss
        for step in range(1,5):
            for net,opt,fn in zip((current,reference),opts,(training_loss,reference_loss)):
                opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:group['lr']=cosine_lr(step,config)
                fn(net,x,cal,y,scale,config,method)[0].backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),config['gradient_clip'])
                opt.step()
            assert equal_tree(current.state_dict(),reference.state_dict())
            assert equal_tree(opts[0].state_dict(),opts[1].state_dict())
        rows.append(dict(method=method,model_and_optimizer_exact=True,updates_per_side=4))
    return dict(passed=True,checks=rows,synthetic_optimizer_updates=8*len(rows),scope='Unchanged control branches and old objective versus extended objective; independent copied local reference, no historical real weights used')
