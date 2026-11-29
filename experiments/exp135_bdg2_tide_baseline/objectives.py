"""Loss variants over original hourly targets and complete-monitor scoring."""
import math
from collections import OrderedDict
import numpy as np
import torch
from reference_metrics import independent,prepare_groups

_CACHE=OrderedDict()


def balanced_huber(residual,target,history_scale,raw_unit_scale,weight=.5):
    assert raw_unit_scale>0 and 0<=weight<=1
    error=residual-target
    normalized=torch.nn.functional.huber_loss(error,torch.zeros_like(error),delta=1.,reduction='mean')
    raw_error=error*(history_scale[:,None]/float(raw_unit_scale))
    raw=torch.nn.functional.huber_loss(raw_error,torch.zeros_like(raw_error),delta=1.,reduction='mean')
    return (1-weight)*normalized+weight*raw,normalized,raw


def training_loss(model, x, calendar, target, history_scale, config, method):
    from models import forward_model

    return balanced_huber(forward_model(model, x, calendar, history_scale), target, history_scale,
                          float(config["raw_unit_scale_kwh"]), float(config["raw_loss_weight"]))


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


