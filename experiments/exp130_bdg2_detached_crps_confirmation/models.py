"""Context identities for a loss-only comparison. Reference models are unchanged."""

import legacy_models as legacy
import reference_models as reference
from legacy_ablation_model import FixedRead


NEW_METHODS = ("shared_crps", "detached_crps")
SPECTRAL_METHODS = NEW_METHODS + ("fredf_context",)
ORIGINAL_VARIANTS = {
    "context_huber": "context_patch",
    "lstm_huber": "lstm",
    "tcn_huber": "tcn",
    "operator_huber": "operator",
    "affine_huber": "affine_huber",
}
METHODS = SPECTRAL_METHODS + ("fixed_clean",) + tuple(ORIGINAL_VARIANTS)


def configure(dimension, conditioning=None):
    legacy.configure(int(dimension))
    reference.configure(int(dimension))


def Forecast(method):
    if method in NEW_METHODS:
        from distribution_loss import ScaleContextPatch
        return ScaleContextPatch()
    if method == "fredf_context":
        return legacy.Forecast("context_patch")
    if method == "fixed_clean":
        return FixedRead()
    return legacy.Forecast(ORIGINAL_VARIANTS[method])


def forward_model(model, x, calendar, history_scale=None):
    return model(x, calendar)


def check_contract():
    from model_contract import run_checks

    return run_checks()
