"""Gaussian CRPS used only as a training auxiliary and diagnostic."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from legacy_models import ContextPatch


class ScaleContextPatch(ContextPatch):
    def __init__(self):
        super().__init__()
        self.scale_head = nn.Linear(32, 1)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.constant_(self.scale_head.bias, math.log(math.expm1(.95)))

    def point_and_scale(self, history, calendar, detach_scale=False):
        features = self.features(history, calendar)
        hidden = self.head[1](self.head[0](features))
        latent = self.head[3](self.head[2](hidden))
        point = self.head[4](latent).squeeze(-1)
        scale_input = latent.detach() if detach_scale else latent
        sigma = .05 + F.softplus(self.scale_head(scale_input).squeeze(-1))
        return point, sigma


def gaussian_crps(error, sigma):
    absolute = error.abs()
    z = absolute / sigma
    return (absolute * torch.erf(z / math.sqrt(2.))
            + sigma * (math.sqrt(2. / math.pi) * torch.exp(-.5 * z.square())
                       - 1. / math.sqrt(math.pi)))
