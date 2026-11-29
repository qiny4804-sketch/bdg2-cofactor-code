"""Train-history-only scale covariate; original loads and targets are preserved."""
import hashlib
import numpy as np


def fit_conditioner(train):
    # Give each training building one summary, independently of its origin count.
    buildings,inv=np.unique(train['building_id'],return_inverse=True)
    medians=np.array([np.median(train['scale'][inv==i]) for i in range(len(buildings))],dtype=np.float64)
    logs=np.log1p(medians)
    return dict(training_buildings=len(buildings),raw_unit_scale_kwh=float(max(np.median(medians),1.)),
                log_scale_center=float(np.median(logs)),
                log_scale_span=float(max(np.quantile(logs,.75)-np.quantile(logs,.25),1.)),
                source='Median of each fitting building\'s observed-history scale; then median/IQR across buildings',
                labels_used=False,monitor_or_external_statistics_used=False)


def augment(part,spec):
    feature=((np.log1p(part['scale'].astype(np.float64))-spec['log_scale_center'])/spec['log_scale_span']).astype(np.float32)
    context=np.column_stack((part['context'],feature)).astype(np.float32)
    calendar=np.concatenate((part['calendar'],np.broadcast_to(feature[:,None,None],(len(feature),24,1))),axis=-1)
    result={**part,'context':context,'calendar':calendar}
    assert result['X'] is part['X'] and result['y'] is part['y'] and result['baseline'] is part['baseline']
    assert np.isfinite(context).all() and np.isfinite(calendar).all()
    return result,dict(origins=len(feature),context_dimension=context.shape[1],
                       feature='Observed-history log scale, fitting-building median/IQR conditioning',
                       feature_sha256=hashlib.sha256(calendar.tobytes()).hexdigest(),
                       original_X_y_scale_anchor_reused_without_changes=True)
