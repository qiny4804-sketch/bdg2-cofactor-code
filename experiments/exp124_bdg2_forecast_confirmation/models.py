"""EXP123 forecast-latent mixing versus equally sized within-lead mixing.

Both are complete trainable networks. The original Context path and initial
function are preserved. Axis mixing is established prior art, not an originality
or official TSMixer/Implicit Forecaster reproduction claim.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
import legacy_models as legacy
import reference_models as reference
from legacy_ablation_model import FixedRead

NEW_METHODS = ("horizon_mix", "feature_mix")
METHODS = NEW_METHODS + ("fixed_clean", "context_huber", "lstm_huber",
                         "tcn_huber", "operator_huber", "affine_huber")
META_DIM = None


def configure(dimension, conditioning=None):
    global META_DIM
    META_DIM = int(dimension)
    legacy.configure(META_DIM)
    reference.configure(META_DIM)


class AxisMix(nn.Module):
    """Feature-normalized, residual nonlinear mixing on one declared axis.

    Both axes have length24. Every parameter remains active in both cases.
    No batch-axis mixing, future observations, targets or identity inputs.
    """
    def __init__(self, across_horizon):
        super().__init__()
        self.across_horizon = bool(across_horizon)
        self.norm = nn.LayerNorm(24)
        self.network = nn.Sequential(nn.Linear(24,48),nn.GELU(),nn.Linear(48,24))

    def forward(self, latent):
        normalized = self.norm(latent)
        if self.across_horizon:
            update = self.network(normalized.transpose(1,2)).transpose(1,2)
        else:
            update = self.network(normalized)
        return latent + 0.5 * update


class ForecastMixingContext(legacy.ContextPatch):
    def __init__(self, method):
        if method not in NEW_METHODS:
            raise ValueError("Unknown forecast-mixing method: " + str(method))
        super().__init__()
        self.method = method
        self.latent_encoder = nn.Sequential(nn.Linear(79+legacy.META_DIM,24),nn.GELU())
        self.forecast_blocks = nn.ModuleList([AxisMix(method=="horizon_mix") for _ in range(2)])
        original_first = self.head[0]
        expanded = nn.Linear(103+legacy.META_DIM,64)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:,:original_first.in_features].copy_(original_first.weight)
            expanded.bias.copy_(original_first.bias)
        self.head[0] = expanded

    def backbone_features(self, x, calendar):
        local,clock,meta,last = legacy.pieces(x,calendar)
        tokens = torch.cat((F.gelu(self.patch(x.reshape(-1,7,24)))+self.position,
                            self.metadata(meta)[:,None]),dim=1)
        q,k,v = self.qkv(tokens).chunk(3,dim=-1)
        tokens = self.norm(tokens+(q@k.transpose(1,2)/math.sqrt(32)).softmax(-1)@v)
        raw = torch.cat((local,clock,meta[:,None].expand(-1,24,-1),last),dim=-1)
        query = F.gelu(self.query(raw))
        context = (query@self.key(tokens).transpose(1,2)/math.sqrt(32)).softmax(-1)@tokens
        return torch.cat((raw,query,context),dim=-1)

    def mix_latent(self, latent):
        for block in self.forecast_blocks:
            latent = block(latent)
        return latent

    def future_parts(self, x, calendar):
        features = self.backbone_features(x,calendar)
        initial = self.latent_encoder(features)
        refined = self.mix_latent(initial)
        return dict(features=features,latent_input=initial,latent_output=refined)

    def forward(self, x, calendar):
        parts = self.future_parts(x,calendar)
        return self.head(torch.cat((parts['features'],parts['latent_output']),dim=-1)).squeeze(-1)

    @torch.no_grad()
    def mixing_audit(self, x, calendar):
        parts = self.future_parts(x,calendar)
        latent = parts['latent_input']
        displacement = torch.linalg.vector_norm(parts['latent_output']-latent,dim=-1)
        epsilon = 1e-3
        direction = torch.linspace(-1.,1.,24,device=x.device,dtype=x.dtype)
        # Same batch shape on each side prevents size-dependent GEMM roundoff
        # from being mistaken for a cross-lead dependence in the control.
        base = latent[:1].expand(24,-1,-1).contiguous()
        changed = base + epsilon*torch.eye(24,device=x.device,dtype=x.dtype)[:,:,None]*direction
        response = torch.linalg.vector_norm(self.mix_latent(changed)-self.mix_latent(base),dim=-1).T/epsilon
        offdiag = response.masked_select(~torch.eye(24,device=x.device,dtype=torch.bool))
        as_list = lambda a:a.detach().cpu().tolist()
        return dict(method=self.method,parameters=int(sum(p.numel() for p in self.parameters())),
                    examples=int(len(x)),forecast_hours=24,latent_width=24,blocks=2,
                    mixing_axis='forecast hours' if self.method=='horizon_mix' else 'within-hour latent features',
                    labels_used=False,known_future_inputs_only=True,
                    displacement_l2_by_lead=as_list(displacement.mean(0)),
                    displacement_l2_max_by_lead=as_list(displacement.amax(0)),
                    latent_response_matrix=as_list(response),
                    latent_response_offdiagonal_max=float(offdiag.max().cpu()),
                    latent_response_epsilon=epsilon,
                    latent_response_scope='First fixed monitor input; response rows, perturbed-hour columns; fixed linspace(-1,1,24) feature direction; finite perturbation, not a forecast Jacobian or causal attribution',
                    maximum_abs_latent=float(parts['latent_output'].abs().max().cpu()),
                    displacement_scope='L2 across24 latent features per input/lead, then mean over the fixed input set',
                    full_forecast_bound_claimed=False)


def Forecast(method):
    assert META_DIM is not None and method in METHODS
    if method in NEW_METHODS:
        return ForecastMixingContext(method)
    if method == 'fixed_clean':
        return FixedRead()
    return legacy.Forecast(dict(context_huber='context_patch',lstm_huber='lstm',
                               tcn_huber='tcn',operator_huber='operator',
                               affine_huber='affine_huber')[method])


def forward_model(model,x,calendar,history_scale=None):
    return model(x,calendar)


def check_contract():
    from model_contract import run_checks
    return run_checks()
