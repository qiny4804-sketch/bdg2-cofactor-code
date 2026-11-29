"""PyTorch adaptation of the TiDE architecture for the common BDG2 inputs."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout, normalize):
        super().__init__()
        self.main = nn.Sequential(nn.Linear(input_size, hidden_size), nn.ReLU(),
                                  nn.Linear(hidden_size, output_size), nn.Dropout(dropout))
        self.skip = nn.Linear(input_size, output_size)
        self.norm = nn.LayerNorm(output_size) if normalize else nn.Identity()

    def forward(self, x):
        return self.norm(self.main(x) + self.skip(x))


def dense_blocks(input_size, hidden_size, output_size, depth, dropout, normalize):
    layers = []
    for layer in range(depth):
        size = output_size if layer == depth - 1 else hidden_size
        layers.append(ResidualBlock(input_size, hidden_size, size, dropout, normalize))
        input_size = size
    return nn.Sequential(*layers)


class TiDE(nn.Module):
    """Project known future features, decode by horizon, and add the learned history skip."""

    def __init__(self, context_size, spec):
        super().__init__()
        history = spec["history"]
        self.horizon = spec["horizon"]
        self.clock_size = spec["clock_features"]
        self.decoder_width = spec["decoder_width"]
        clock_width = spec["feature_width"]
        hidden = spec["dense_hidden"]
        dropout = spec["dropout"]
        norm = spec["layer_norm"]
        self.feature_projection = ResidualBlock(self.clock_size, spec["feature_hidden"], clock_width, dropout, norm)
        combined = history + self.horizon * clock_width + context_size
        self.encoder = dense_blocks(combined, hidden, hidden, spec["encoder_blocks"], dropout, norm)
        self.decoder = dense_blocks(hidden, hidden, self.horizon * self.decoder_width,
                                    spec["decoder_blocks"], dropout, norm)
        self.temporal = ResidualBlock(self.decoder_width + clock_width, spec["temporal_hidden"], 1, dropout, False)
        self.history_skip = nn.Linear(history, self.horizon)
        if spec["zero_residual_output"]:
            for layer in (self.temporal.main[2], self.temporal.skip, self.history_skip):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, history, calendar):
        dynamic = self.feature_projection(calendar[:, :, :self.clock_size])
        context = calendar[:, 0, self.clock_size:]
        encoded = self.encoder(torch.cat((history, dynamic.flatten(1), context), dim=1))
        decoded = self.decoder(encoded).reshape(-1, self.horizon, self.decoder_width)
        correction = self.temporal(torch.cat((decoded, dynamic), dim=-1)).squeeze(-1)
        return correction + self.history_skip(history)


_configured = None


def configure(context_size, spec):
    global _configured
    _configured = (context_size, spec)


def Forecast(variant):
    if variant != "tide" or _configured is None:
        raise ValueError("The local forecast factory requires a configured TiDE baseline")
    return TiDE(*_configured)


def forward_model(model, history, calendar, history_scale=None):
    return model(history, calendar)
