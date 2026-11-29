"""Loss variants over original hourly targets and complete-monitor scoring."""
import math
from collections import OrderedDict
import numpy as np
import torch
from metrics import independent,prepare_groups

_CACHE=OrderedDict()


def balanced_huber(residual,target,history_scale,raw_unit_scale,weight=.5):
    assert raw_unit_scale>0 and 0<=weight<=1
    error=residual-target
    normalized=torch.nn.functional.huber_loss(error,torch.zeros_like(error),delta=1.,reduction='mean')
    raw_error=error*(history_scale[:,None]/float(raw_unit_scale))
    raw=torch.nn.functional.huber_loss(raw_error,torch.zeros_like(raw_error),delta=1.,reduction='mean')
    return (1-weight)*normalized+weight*raw,normalized,raw


def training_loss(model, x, calendar, target, history_scale, config, method, *,
                  risk_state=None, origin_indices=None):
    from models import RISK_METHODS, forward_model

    prediction = forward_model(model, x, calendar, history_scale)
    raw_unit_scale = float(config["raw_unit_scale_kwh"])
    raw_weight = float(config["raw_loss_weight"])
    total, normalized, raw = balanced_huber(
        prediction, target, history_scale, raw_unit_scale, raw_weight
    )
    if method not in (*RISK_METHODS, "fredf_context"):
        return total, normalized, raw

    error = prediction - target
    raw_error = error * (history_scale[:, None] / raw_unit_scale)
    norm_fft = torch.fft.fft(error, dim=-1, norm="ortho").abs().mean()
    raw_fft = torch.fft.fft(raw_error, dim=-1, norm="ortho").abs().mean()
    if method in RISK_METHODS:
        assert risk_state is not None and origin_indices is not None
        weighted_normalized, weighted_raw = risk_state.temporal_terms(error, raw_error, origin_indices)
        mix = risk_state.mix
        normalized = (1. - mix) * normalized + mix * weighted_normalized
        raw = (1. - mix) * raw + mix * weighted_raw
    normalized = 0.5 * (normalized + norm_fft)
    raw = 0.5 * (raw + raw_fft)
    return (1. - raw_weight) * normalized + raw_weight * raw, normalized, raw

def cosine_lr(step,config):
    total=int(config['cosine_total_updates']);assert 1<=step<=total
    return float(config['minimum_learning_rate']+.5*(config['learning_rate']-config['minimum_learning_rate'])*
                 (1+math.cos(math.pi*(step-1)/max(total-1,1))))


def components(prediction,part):
    assert prediction.shape==part['y'].shape and np.isfinite(prediction).all()
    key=tuple(id(part[k]) for k in ('building_id','site_id','y','scale','baseline'))
    if key not in _CACHE:
        groups=prepare_groups(part)
        anchor=independent(part['baseline'].astype(np.float32),part,groups)
        assert anchor['normalized_rmse']>0 and anchor['kwh_rmse']>0
        _CACHE[key]=(groups,anchor,tuple(part[k] for k in ('building_id','site_id','y','scale','baseline')))
        if len(_CACHE)>4: _CACHE.popitem(last=False)
    _CACHE.move_to_end(key);groups,anchor,_=_CACHE[key]
    actual=independent(prediction,part,groups)
    value=math.sqrt(actual['normalized_rmse']/anchor['normalized_rmse']*actual['kwh_rmse']/anchor['kwh_rmse'])
    return dict(score=value,**actual,anchor_normalized_rmse=anchor['normalized_rmse'],anchor_kwh_rmse=anchor['kwh_rmse'])


