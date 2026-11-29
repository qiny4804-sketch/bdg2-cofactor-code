"""Replay frozen per-asset model selection using only completed forecast days."""

import numpy as np


SECONDS_PER_DAY = 86_400
HORIZON = 24


def _inputs(part, forecasts):
    assets = np.asarray(part["building"])
    observed = np.asarray(part["y"], dtype=np.float64)
    if assets.ndim != 1 or len(assets) == 0 or observed.shape != (len(assets), HORIZON):
        raise ValueError("Expected a nonempty asset vector and an aligned 24-hour target for each origin")
    if not np.isfinite(observed).all() or np.any(observed < 0):
        raise ValueError("The aligned targets must be finite and nonnegative")
    if not forecasts:
        raise ValueError("At least one model forecast is required")
    for method, forecast in forecasts.items():
        if forecast.shape != observed.shape or not np.isfinite(forecast).all() or np.any(forecast < 0):
            raise ValueError(f"Invalid clipped forecast for {method}")
    return assets, observed


def _policy_order(method_forecasts, policy):
    fallback = policy["fallback_method"]
    tie = policy.get("tie_priority_method", fallback)
    if fallback not in method_forecasts or tie not in method_forecasts:
        raise ValueError("Fallback and tie-priority methods require forecasts")
    return [tie, *(method for method in method_forecasts if method != tie)]


def replay(part, method_forecasts, policy, independent=False):
    """Return selected hourly predictions and one receipt per evaluated asset refresh.

    The default method is used for an entire refresh block if the completed
    history falls below the configured threshold. A receipt is emitted when an
    asset has at least one scored origin in the block.
    """
    assets, observed = _inputs(part, method_forecasts)
    origins = np.asarray(part["origin"])
    if origins.shape != assets.shape or origins.dtype.kind not in "iu" or np.any(origins % SECONDS_PER_DAY):
        raise ValueError("Origin timestamps must be aligned integer midnight labels")
    days = origins.astype(np.int64, copy=False) // SECONDS_PER_DAY
    lookback = policy["lookback_days"]
    refresh = policy["refresh_days"]
    minimum = policy["min_completed_days"]
    anchor = policy["epoch_anchor_day"]
    if not all(type(value) is int for value in (lookback, refresh, minimum, anchor)):
        raise ValueError("Replay periods and the anchor must be integer days")
    if not 1 <= minimum <= lookback or refresh < 1:
        raise ValueError("Expected 1 <= min_completed_days <= lookback_days and a positive refresh")
    methods = _policy_order(method_forecasts, policy)
    fallback = policy["fallback_method"]
    losses = None
    if not independent:
        losses = {
            method: np.mean((method_forecasts[method] - observed) ** 2, axis=1) for method in methods
        }
    forecast = np.empty_like(method_forecasts[methods[0]])
    receipts = []

    for asset in np.unique(assets):
        rows = np.flatnonzero(assets == asset)
        rows = rows[np.argsort(days[rows])]
        local_days = days[rows]
        if np.any(np.diff(local_days) == 0):
            raise ValueError(f"Duplicate midnight origin for {asset}")
        cutoffs = local_days - (local_days - anchor) % refresh
        previous = None
        for cutoff in np.unique(cutoffs):
            future = rows[cutoffs == cutoff]
            if independent:
                # Explicitly filter history using target end dates to cross-check searchsorted.
                history = rows[(local_days + 1 <= cutoff) & (local_days >= cutoff - lookback)]
            else:
                start, end = np.searchsorted(local_days, [cutoff - lookback, cutoff])
                history = rows[start:end]
            use_fallback = len(history) < minimum
            if use_fallback:
                selected = fallback
            elif independent:
                averages = [
                    np.mean(np.mean((method_forecasts[method][history] - observed[history]) ** 2, axis=1))
                    for method in methods
                ]
                selected = methods[int(np.argmin(averages))]
            else:
                averages = [np.mean(losses[method][history]) for method in methods]
                selected = methods[int(np.argmin(averages))]
            forecast[future] = method_forecasts[selected][future]
            receipts.append({
                "asset": str(asset), "refresh_day": int(cutoff), "selected_method": selected,
                "available_days": len(history), "fallback": use_fallback, "scored_origins": len(future),
                "changed": previous is not None and selected != previous,
            })
            previous = selected
    return forecast, receipts


def scores(part, forecasts, independent=False):
    """Compute equal-asset RMSE, historical-scale RMSE and MAE."""
    assets, observed = _inputs(part, forecasts)
    scale = np.asarray(part["scale"], dtype=np.float64)
    if scale.shape != assets.shape or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("History scales must be aligned, positive and finite")
    unique, inverse, counts = np.unique(assets, return_inverse=True, return_counts=True)
    names = "rmse_kwh", "normalized_rmse", "mae_kwh"
    cases = []
    by_asset = []
    for method, forecast in forecasts.items():
        residual = forecast - observed
        if independent:
            values = []
            for asset in unique:
                mask = assets == asset
                error = residual[mask]
                values.append([
                    np.sqrt(np.mean(error ** 2)),
                    np.sqrt(np.mean((error / scale[mask, None]) ** 2)),
                    np.mean(np.abs(error)),
                ])
            reduced = np.asarray(values).T
        else:
            squared = np.mean(residual ** 2, axis=1)
            scaled_squared = np.mean((residual / scale[:, None]) ** 2, axis=1)
            absolute = np.mean(np.abs(residual), axis=1)
            moments = [
                np.bincount(inverse, weights=value, minlength=len(counts)) / counts
                for value in (squared, scaled_squared, absolute)
            ]
            reduced = np.stack((np.sqrt(moments[0]), np.sqrt(moments[1]), moments[2]))
        cases.append({
            "method": method, "assets": len(unique), "origins": len(assets),
            **dict(zip(names, reduced.mean(axis=1).tolist(), strict=True)),
        })
        for i, asset in enumerate(unique):
            by_asset.append({
                "method": method, "asset": str(asset), "origins": int(counts[i]),
                **dict(zip(names, reduced[:, i].tolist(), strict=True)),
            })
    return cases, by_asset
