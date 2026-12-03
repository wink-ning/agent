"""An ACT-R-inspired retrieval and production-competition prototype."""

import torch
from torch import nn
from torch.nn import functional as F


class ACTREngine(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory_gain = nn.Parameter(torch.tensor(0.2))
        self.retrieval_threshold = nn.Parameter(torch.tensor(0.0))
        self.reply_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, baseline, memory, modulation):
        stimulus, cognition, emotion = modulation.unbind(-1)
        activation = F.softplus(self.memory_gain) * memory + cognition
        # A soft retrieval threshold represents noise in memory retrieval and rule matching.
        match_logit = activation + stimulus - self.retrieval_threshold
        match_probability = match_logit.sigmoid()
        reply_utility = baseline + self.reply_bias + stimulus + emotion
        no_action_utility = torch.zeros_like(reply_utility)
        probability = (reply_utility - no_action_utility + F.logsigmoid(match_logit)).sigmoid()
        return probability, {
            "social_stimulus": stimulus,
            "memory_activation": activation,
            "rule_match_probability": match_probability,
            "reply_utility": reply_utility,
            "no_action_utility": no_action_utility,
            "reply_probability": probability,
        }
