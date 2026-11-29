"""Local vectorized conditional diagnostics; no target filtering for ranking."""
import numpy as np


def prepare(part):
    buildings,first,inverse=np.unique(part['building_id'],return_index=True,return_inverse=True)
    return dict(y=np.asarray(part['y'],dtype=np.float64),scale=np.asarray(part['scale'],dtype=np.float64),
                building=buildings,inverse=inverse,site=np.asarray(part['site_id'])[first])


def masks(part,cfg):
    x=part['X'];y=part['y'];shape=y.shape
    peak=y>np.quantile(x,.9,axis=1)[:,None]
    zero=np.mean(x==0,axis=1);impulse=x.max(axis=1)/part['scale']>16
    result={'peak':peak,'nonpeak':~peak,'zero_none':zero==0,
            'zero_up_to5pct':(zero>0)&(zero<=.05),'zero_above5pct':zero>.05,
            'history_impulse_gt16':impulse,'history_impulse_le16':~impulse}
    for lo,hi in cfg['diagnostics']['exclusive_horizon_blocks']:
        result[f'lead{lo}_{hi}']=np.broadcast_to((np.arange(1,shape[1]+1)>=lo)&(np.arange(1,shape[1]+1)<=hi),shape)
    return result


def conditional(prediction,prepared,mask):
    y=prepared['y'];inverse=prepared['inverse'];sites=prepared['site'];nb=len(sites)
    if mask.ndim==1:mask=mask[:,None]
    mask=np.broadcast_to(mask,y.shape)
    counts=np.bincount(inverse,weights=mask.sum(axis=1),minlength=nb);good=counts>0
    support=dict(events=int(mask.sum()),total_events=int(y.size),origins=int(np.count_nonzero(mask.any(axis=1))),
                 buildings=int(good.sum()),sites=int(len(np.unique(sites[good]))))
    if not good.any():
        return dict(normalized_rmse=None,kwh_rmse=None,kwh_mae=None,kwh_bias=None,support=support)
    error=np.asarray(prediction,dtype=np.float64)-y
    terms={'normalized_rmse':(error/prepared['scale'][:,None])**2,
           'kwh_rmse':error**2,'kwh_mae':np.abs(error),'kwh_bias':error}
    values={}
    for key,v in terms.items():
        b=np.bincount(inverse,weights=np.where(mask,v,0).sum(axis=1),minlength=nb)[good]/counts[good]
        if key.endswith('rmse'):b=np.sqrt(b)
        values[key]=float(np.mean([b[sites[good]==site].mean() for site in np.unique(sites[good])]))
    return dict(**values,support=support)
