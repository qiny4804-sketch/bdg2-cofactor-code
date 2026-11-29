"""Check the Gaussian score and the sole gradient-path difference."""

import copy
import math

import numpy as np
import torch

import models
from distribution_loss import gaussian_crps
from objectives import training_loss


def run_checks():
    error = torch.tensor([-2., -.3, 0., .75, 20.], dtype=torch.float64, requires_grad=True)
    sigma = torch.tensor([1.1, .15, .35, 1., .05], dtype=torch.float64, requires_grad=True)
    score = gaussian_crps(error, sigma)
    de, ds = torch.autograd.grad(score.sum(), (error, sigma))
    z = error.detach().numpy() / sigma.detach().numpy()
    assert np.allclose(de.numpy(), [math.erf(i / math.sqrt(2.)) for i in z], atol=1e-12)
    assert np.allclose(ds.numpy(), math.sqrt(2. / math.pi) * np.exp(-.5 * z*z) - 1. / math.sqrt(math.pi), atol=1e-12)
    # Integrate the CDF score away from the observation jump, on each side.
    grid = np.linspace(0., 1., 12001)
    for e, s, crps in zip(error.detach().numpy(), sigma.detach().numpy(), score.detach().numpy()):
        lo, hi = min(0., e)-9*s, max(0., e)+9*s
        left = lo + (e-lo)*grid
        right = e + (hi-e)*grid
        cdf = np.vectorize(math.erf)
        first = .5 * (1 + cdf(left / (s*math.sqrt(2.))))
        second = .5 * (1 - cdf(right / (s*math.sqrt(2.))))
        integ = np.trapezoid(first**2, left) + np.trapezoid(second**2, right)
        assert abs(integ-crps) < 1e-6
    assert torch.allclose(gaussian_crps(7*error, 7*sigma), 7*score, rtol=1e-12, atol=1e-12)

    models.configure(19)
    torch.manual_seed(55)
    main = models.Forecast('shared_crps')
    torch.manual_seed(55)
    control = models.Forecast('detached_crps')
    torch.manual_seed(55)
    fredf = models.Forecast('fredf_context')
    assert equal_tree(main.state_dict(), control.state_dict())
    assert all(torch.equal(value, main.state_dict()[key]) for key, value in fredf.state_dict().items())
    assert sum(p.numel() for p in main.parameters()) == 16610
    x, cal = torch.rand(5, 168), torch.rand(5, 24, 26)
    cal[:,:,7:] = cal[:,:1,7:]
    with torch.no_grad():
        main.scale_head.weight.fill_(.2)
        control.scale_head.weight.copy_(main.scale_head.weight)
        main.head[-1].weight.fill_(.15)
        control.head[-1].weight.copy_(main.head[-1].weight)
    mu, s = main.point_and_scale(x, cal)
    mu_d, s_d = control.point_and_scale(x, cal, detach_scale=True)
    assert torch.equal(main(x, cal), mu) and torch.equal(mu, mu_d) and torch.equal(s, s_d)
    assert torch.count_nonzero(torch.autograd.grad(s.sum(), main.head[2].weight)[0])
    assert torch.autograd.grad(s_d.sum(), control.head[2].weight, allow_unused=True)[0] is None
    config = dict(raw_unit_scale_kwh=3., raw_loss_weight=.5)
    target = torch.linspace(-1., 1., 120).reshape(5, 24)
    ls1 = training_loss(main, x, cal, target, torch.arange(1., 6.), config, 'shared_crps')
    ls2 = training_loss(control, x, cal, target, torch.arange(1., 6.), config, 'detached_crps')
    assert all(torch.equal(x, y) for x, y in zip(ls1, ls2))
    ls1[0].backward()
    ls2[0].backward()
    assert torch.equal(main.head[-1].weight.grad, control.head[-1].weight.grad)
    assert torch.equal(main.scale_head.weight.grad, control.scale_head.weight.grad)
    assert not torch.equal(main.head[2].weight.grad, control.head[2].weight.grad)
    return dict(passed=True, score_quadrature=True, scale_and_location_gradients=True,
                gradient_cut_only=True, same_initial_point_weights=True, trainable_aux_parameters=33,
                retained_point_parameters=16577, real_data_loaded=False)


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
    rows=[]
    x=torch.from_numpy(part['X'][:4]/part['scale'][:4,None].astype('float32'))
    cal=torch.from_numpy(part['calendar'][:4])
    scale=torch.from_numpy(part['scale'][:4].astype('float32'))
    y=torch.from_numpy(((part['y'][:4]-part['baseline'][:4])/part['scale'][:4,None]).astype('float32'))
    for method in ('fixed_clean','context_huber','lstm_huber','tcn_huber','operator_huber','affine_huber'):
        torch.manual_seed(52);current=models.Forecast(method);reference=copy.deepcopy(current)
        opts=[torch.optim.AdamW(n.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay']) for n in (current,reference)]
        for step in range(1,5):
            for net,opt,fn in zip((current,reference),opts,(training_loss,old_loss)):
                opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:group['lr']=cosine_lr(step,config)
                fn(net,x,cal,y,scale,config,method)[0].backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),config['gradient_clip'])
                opt.step()
            assert equal_tree(current.state_dict(),reference.state_dict())
            assert equal_tree(opts[0].state_dict(),opts[1].state_dict())
        rows.append(dict(method=method,model_and_optimizer_exact=True,updates_per_side=4))
    return dict(passed=True,checks=rows,synthetic_optimizer_updates=48,scope='Unchanged control branches and old objective versus extended objective; independent copied local reference, no historical real weights used')
