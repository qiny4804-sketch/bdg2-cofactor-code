"""Context identities for a loss-only comparison. Reference models are unchanged."""

import legacy_models as legacy
import reference_models as reference
from legacy_ablation_model import FixedRead


from building_risk import RISK_METHODS

# Required by the isolated inherited FreDF reference, which has no auxiliary method here.
NEW_METHODS = ()
SPECTRAL_METHODS = RISK_METHODS + ("fredf_context",)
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
    if method in SPECTRAL_METHODS:
        return legacy.Forecast("context_patch")
    if method == "fixed_clean":
        return FixedRead()
    return legacy.Forecast(ORIGINAL_VARIANTS[method])


def forward_model(model, x, calendar, history_scale=None):
    return model(x, calendar)


def check_contract():
    from model_contract import run_checks

    return run_checks()
