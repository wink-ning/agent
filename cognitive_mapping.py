"""Assign the same evidence to separate or shared cognitive inputs."""

import torch
from torch import nn


class CognitiveMapping(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode != "base":
            self.strength = nn.Parameter(torch.full((3,), 0.1))

    def forward(self, features, available, reliability, neighbors, omitted=None):
        if self.mode == "base":
            return torch.zeros_like(features)
        # Unavailable dimensions contribute zero. Reliability scales available observations.
        evidence = features * available * (0.5 + 0.5 * reliability)
        social = (evidence[..., 0] + neighbors) * available[..., 0]
        evidence = torch.stack((social, evidence[..., 1], evidence[..., 2]), dim=-1)
        if omitted is not None:
            keep = torch.arange(3, device=evidence.device) != omitted
            evidence = evidence * keep
        contributions = evidence * self.strength
        if self.mode == "unified":
            return (contributions.sum(-1, keepdim=True) / (3 ** 0.5)).expand_as(contributions)
        return contributions
