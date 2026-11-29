"""Frozen site/building macro metrics plus an independently ordered recompute."""
import numpy as np
from legacy_metrics import metric_rows


def score_all(prediction,part,method,role,seed=42):
    tables=metric_rows(prediction,part,role,method,seed)
    full=next(r for r in tables['aggregate'] if r['horizon']==24)
    return dict(**full,sites=[r for r in tables['site'] if r['horizon']==24],
                horizons={str(r['horizon']):r for r in tables['aggregate']})


def independent(prediction,part):
    site_values=[]
    for site in sorted(set(part['site_id'])):
        values=[]
        for building in sorted(set(part['building_id'][part['site_id']==site])):
            mask=(part['site_id']==site)&(part['building_id']==building)
            e=np.asarray(prediction[mask],dtype=np.float64)-np.asarray(part['y'][mask],dtype=np.float64)
            scale=np.asarray(part['scale'][mask],dtype=np.float64)[:,None]
            values.append((float(np.sqrt(np.mean((e/scale)**2))),float(np.sqrt(np.mean(e**2)))))
        site_values.append(np.mean(values,axis=0))
    value=np.mean(site_values,axis=0)
    return dict(normalized_rmse=float(value[0]),kwh_rmse=float(value[1]))
