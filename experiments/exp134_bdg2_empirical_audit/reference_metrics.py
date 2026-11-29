"""Frozen site/building macro metrics plus an independently ordered recompute."""
import numpy as np
from legacy_metrics import metric_rows


def score_all(prediction,part,method,role,seed=42):
    tables=metric_rows(prediction,part,role,method,seed)
    full=next(r for r in tables['aggregate'] if r['horizon']==24)
    return dict(**full,sites=[r for r in tables['site'] if r['horizon']==24],
                horizons={str(r['horizon']):r for r in tables['aggregate']})


def prepare_groups(part):
    # Cache integer indices once; preserve original row order within each building.
    buildings,first,inverse,counts=np.unique(part['building_id'],return_index=True,return_inverse=True,return_counts=True)
    order=np.argsort(inverse,kind='stable');offset=np.r_[0,np.cumsum(counts)]
    grouped={}
    for i,building in enumerate(buildings):
        site=str(part['site_id'][first[i]])
        grouped.setdefault(site,[]).append((str(building),order[offset[i]:offset[i+1]]))
    return dict(building_reference=part['building_id'],site_reference=part['site_id'],groups=grouped,n=len(part['X']))


def independent(prediction,part,prepared=None):
    prepared=prepare_groups(part) if prepared is None else prepared
    assert prepared['building_reference'] is part['building_id'] and prepared['site_reference'] is part['site_id']
    assert prepared['n']==len(prediction)==len(part['X'])
    site_values=[]
    for site in sorted(prepared['groups']):
        values=[]
        for building,indices in prepared['groups'][site]:
            e=np.asarray(prediction[indices],dtype=np.float64)-np.asarray(part['y'][indices],dtype=np.float64)
            scale=np.asarray(part['scale'][indices],dtype=np.float64)[:,None]
            values.append((float(np.sqrt(np.mean((e/scale)**2))),float(np.sqrt(np.mean(e**2)))))
        site_values.append(np.mean(values,axis=0))
    value=np.mean(site_values,axis=0)
    return dict(normalized_rmse=float(value[0]),kwh_rmse=float(value[1]))
