"""Lagged training-only slopes for a square-root of per-building Huber risk."""
from collections import Counter
import hashlib

import numpy as np
import torch
from torch.nn import functional as F


RISK_METHODS = ("adaptive_building_risk", "static_building_risk")
UNITS = ("normalized", "rescaled_kwh")


def doubled_huber(absolute_error):
    clipped = np.minimum(absolute_error, 1.)
    return clipped ** 2 + 2. * (absolute_error - clipped)


class BuildingRisk:
    def __init__(self, train, stream, raw_unit_scale, settings, device, adaptive):
        self.adaptive = adaptive
        self.epsilon = float(settings["epsilon"])
        self.rate = float(settings["rate_per_sample"])
        self.cap = tuple(settings["relative_cap"])
        self.mix = float(settings["weighted_fraction_of_time_term"])
        assert self.epsilon > 0 and 0 < self.rate < 1 and 0 <= self.mix <= 1
        assert 0 < self.cap[0] <= 1 <= self.cap[1]
        count = len(stream.origin_counts)
        groups = np.empty(len(stream.origin_indices), dtype=np.int64)
        groups[stream.origin_indices] = np.repeat(np.arange(count), stream.origin_counts)
        probability = np.repeat(1. / (len(stream.site_counts) * stream.site_counts), stream.site_counts)
        assert len(groups) == len(train["y"]) and np.allclose(probability.sum(), 1.)
        origin_errors = np.asarray(train["baseline"], dtype=np.float64) - np.asarray(train["y"], dtype=np.float64)
        scale = np.asarray(train["scale"], dtype=np.float64)
        assert np.isfinite(origin_errors).all() and np.isfinite(scale).all() and (scale > 0).all()
        assert raw_unit_scale > 0
        risk = []
        for errors in (origin_errors / scale[:, None], origin_errors / raw_unit_scale):
            per_origin = doubled_huber(np.abs(errors)).mean(axis=-1)
            risk.append(np.bincount(groups, weights=per_origin, minlength=count) / stream.origin_counts)
        expected = np.stack(risk, axis=-1)
        assert np.isfinite(expected).all() and (expected >= 0).all()
        start = stream.origin_indices[stream.origin_offsets]
        self.keys = list(zip(np.asarray(train["site_id"])[start].tolist(),
                             np.asarray(train["building_id"])[start].tolist()))
        assert len(set(self.keys)) == count and sorted(self.keys) == self.keys
        site_count = Counter(site for site, _ in self.keys)
        assert list(site_count.values()) == stream.site_counts.tolist()
        self.signature = hashlib.sha256(groups.astype("<i8").tobytes() + expected.astype("<f8").tobytes()).hexdigest()
        self.group_index = torch.as_tensor(groups, device=device)
        self.initial = torch.as_tensor(expected, dtype=torch.float32, device=device)
        self.risk = self.initial.clone()
        self.probability = torch.as_tensor(probability, dtype=torch.float32, device=device)[:, None]
        self.seen = torch.zeros(count, dtype=torch.int64, device=device)
        self.base_inverse = (self.probability * torch.rsqrt(self.initial + self.epsilon**2)).sum(0)
        self.initial_weights = self.weights()

    @torch.no_grad()
    def weights(self):
        inverse = torch.rsqrt(self.risk + self.epsilon**2)
        capped = (inverse / self.base_inverse).clamp(*self.cap)
        return capped / (self.probability * capped).sum(0)

    @torch.no_grad()
    def observe(self, groups, energy):
        counts = torch.zeros_like(self.seen).scatter_add_(0, groups, torch.ones_like(groups))
        self.seen.add_(counts)
        if self.adaptive:
            updates = torch.zeros_like(self.risk).scatter_add_(0, groups[:, None].expand(-1, 2), energy)
            observed = updates / counts.clamp_min(1)[:, None]
            # Exponent by the within-batch count, with 0 exposures producing exactly 0 weight.
            alpha = (1. - (1. - self.rate) ** counts)[:, None]
            self.risk.copy_(torch.lerp(self.risk, observed, alpha))

    def temporal_terms(self, error, raw_error, indices):
        groups = self.group_index.index_select(0, indices)
        weights = self.weights().index_select(0, groups)
        hubers = torch.stack([F.huber_loss(e, torch.zeros_like(e), delta=1., reduction="none").mean(-1)
                              for e in (error, raw_error)], dim=-1)
        weighted = (weights * hubers).mean(0)
        self.observe(groups, hubers.detach() * 2.)
        return weighted.unbind()

    def state_dict(self):
        return dict(signature=self.signature, adaptive=self.adaptive, risk=self.risk, seen=self.seen)

    def load_state_dict(self, state, exposures):
        assert state["signature"] == self.signature and state["adaptive"] == self.adaptive
        assert state["risk"].shape == self.risk.shape and state["seen"].shape == self.seen.shape
        assert torch.isfinite(state["risk"]).all() and (state["risk"] >= 0).all()
        assert (state["seen"] >= 0).all() and int(state["seen"].sum()) == exposures
        self.risk.copy_(state["risk"])
        self.seen.copy_(state["seen"])

    def summary(self):
        values = self.weights().cpu().numpy()
        probability = self.probability.cpu().numpy()
        drift = (np.abs(values - self.initial_weights.cpu().numpy()) * probability).sum(0)
        quantiles = np.quantile(values, [0., .1, .5, .9, 1.], axis=0)
        return dict(expected_weights=(values*probability).sum(0).tolist(),
                    weight_quantiles=quantiles.T.tolist(),
                    mean_absolute_weight_drift=drift.tolist(),
                    exposures=int(self.seen.sum()), buildings_seen=int(torch.count_nonzero(self.seen)))

    def profile(self):
        risk = self.risk.cpu().tolist()
        initial_risk = self.initial.cpu().tolist()
        weights = self.weights().cpu().tolist()
        initial_weights = self.initial_weights.cpu().tolist()
        seen = self.seen.cpu().tolist()
        mass = self.probability.squeeze(-1).cpu().tolist()
        rows = [dict(site=s, building=b, sampled_exposures=seen[i], sampling_mass=mass[i],
                     initial_risk=initial_risk[i], terminal_risk=risk[i],
                     initial_weights=initial_weights[i], terminal_weights=weights[i])
                for i, (s,b) in enumerate(self.keys)]
        return dict(scope="fit only", adaptive=self.adaptive, unit_order=UNITS, group_signature=self.signature,
                    terminal_summary=self.summary(), rows=rows)
