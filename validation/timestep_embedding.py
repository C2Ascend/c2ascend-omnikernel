"""Sinusoidal diffusion timestep embeddings in FP32."""

import math

import torch


TOLERANCES = {torch.float32: (5e-4, 1e-4)}


def reference(t, dim, flip_sin_to_cos, downscale_freq_shift, scale, max_period):
    half = dim // 2
    bins = torch.arange(half, device=t.device, dtype=torch.float32)
    frequencies = (bins * -math.log(max_period) / (half - downscale_freq_shift)).exp()
    phase = (t.float() * scale).unsqueeze(-1) * frequencies
    halves = (phase.sin(), phase.cos())
    return torch.cat(halves[::-1] if flip_sin_to_cos else halves, dim=1)


def cases(device):
    t = torch.tensor([0.0, 0.5, 1.0, 999.0], dtype=torch.float32, device=device)
    yield "full", (t, 256, False, 1.0, 1.0, 10000)
    yield "flipped", (t.half(), 130, True, 0.0, 0.5, 1000)
    yield "strided", (t.bfloat16()[::2], 514, False, 0.5, 2.0, 10000)
    yield "empty", (t[:0], 128, True, 0.0, 1.0, 10000)
    yield "benchmark", (torch.linspace(0, 999, 32, device=device), 1536, True, 1.0, 1.0, 10000)


def invalid_cases(device):
    t = torch.zeros(1, device=device)
    yield (t, 63, False, 0.0, 1.0, 10000), ValueError
    yield (t, 64, False, 32.0, 1.0, 10000), ValueError
    yield (t, 64, False, 1.0, 1.0, 0), ValueError
