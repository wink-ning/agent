"""Fit PHEME reply intensities, then evaluate closed-loop rollouts."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import poisson
from torch import nn


SINGLE_DIMENSION = {"only_topology": 0, "only_cognitive": 1, "only_affect": 2}
SUITES = {
    "initial": ("homogeneous", "activity", "fixed", "gated", "feedback"),
    "entry": ("activity", "entry", "entry_graph", "entry_gate"),
    "masked": ("masked_time", "masked_fixed", "masked_gated"),
    "single": ("activity", *SINGLE_DIMENSION, "fixed"),
    "recent": ("activity", "entry", "entry_static", "entry_graph", "entry_recent"),
}
STRATEGIES = tuple(dict.fromkeys(strategy for suite in SUITES.values() for strategy in suite))
GATED_STRATEGIES = ("gated", "feedback", "entry_gate", "masked_gated")
FEATURE_STRATEGIES = ("fixed", "masked_fixed", *GATED_STRATEGIES)
PENALTIES = (0.003, 0.03, 0.12)


def advance_recent(recent, previous):
    """Give each user weight 1, 1/2 or 1/4 by their most recent reply bin."""
    carried = torch.where(recent > 0.25, recent * 0.5, 0.0)
    return torch.where(previous > 0, 1.0, carried)


def feature_scaler(scenes):
    values = np.array([row for scene in scenes for row in scene["features"]], dtype=float)
    columns = [column[np.isfinite(column)] for column in values.T]
    means = np.asarray([column.mean() if column.size else 0.0 for column in columns])
    scales = np.asarray([max(column.std(), 0.05) if column.size else 1.0 for column in columns])
    return means, scales


def tensors(scenes, scaler):
    steps = len(scenes[0]["outcomes"])
    users = max(len(scene["users"]) for scene in scenes)
    n = len(scenes)
    valid = np.zeros((n, users), dtype=bool)
    initial = np.zeros((n, users))
    raw = np.full((n, users, 3), np.nan)
    reliability = np.zeros_like(raw)
    adjacency = np.zeros((n, users, users))
    outcomes = np.zeros((n, steps, users))
    inputs = np.zeros((n, steps, 4))
    for i, scene in enumerate(scenes):
        size = len(scene["users"])
        valid[i, :size] = True
        initial[i, :size] = scene["early_counts"]
        raw[i, :size] = np.asarray(scene["features"], dtype=float)
        reliability[i, :size] = scene["reliability"]
        outcomes[i, :, :size] = scene["outcomes"]
        for user, neighbors in enumerate(scene["neighbors"]):
            adjacency[i, user, neighbors] = 1 / max(len(neighbors), 1)
        inputs[i, :, 0] = np.log1p(scene["early_total"]) - 1.5
        inputs[i, :, 1] = np.log1p(size) - 2.5
        inputs[i, :, 2] = scene["early_second_half_share"] - 0.5
        inputs[i, :, 3] = np.log1p(np.arange(steps))
    available = ~np.isnan(raw)
    features = np.where(available, np.clip((raw - scaler[0]) / scaler[1], -2, 2), 0)
    return tuple(torch.as_tensor(x, dtype=torch.bool if x.dtype == bool else torch.float32)
                 for x in (inputs, valid, initial, features, available, reliability, adjacency, outcomes))


class ReplyPolicy(nn.Module):
    def __init__(self, strategy):
        super().__init__()
        self.strategy = strategy
        self.time_only = strategy in SUITES["masked"]
        self.time_weights = nn.Parameter(
            torch.tensor([-3., -.4] if self.time_only else [-3., .5, 0., 0., -.4, 0.])
        )
        if not self.time_only and strategy != "homogeneous":
            self.activity_weight = nn.Parameter(torch.zeros(()))
        if strategy.startswith("entry"):
            self.entry_weights = nn.Parameter(torch.zeros(3))
        if strategy in ("entry_graph", "entry_gate"):
            self.graph_entry_weights = nn.Parameter(torch.zeros(3))
        if strategy in ("entry_static", "entry_recent"):
            self.topology_weight = nn.Parameter(torch.zeros(()))
        if strategy in FEATURE_STRATEGIES:
            self.feature_weights = nn.Parameter(torch.zeros(3))
        if strategy in SINGLE_DIMENSION:
            self.dimension_weight = nn.Parameter(torch.zeros(()))
        if strategy in GATED_STRATEGIES:
            self.gate_bias = nn.Parameter(torch.zeros(3))
            self.gate_reliability = nn.Parameter(torch.zeros(3))
            self.cross = nn.Parameter(torch.zeros(3, 3))
        if strategy in ("feedback", "entry_gate"):
            self.neighbor_gate = nn.Parameter(torch.zeros(3))

    def forward(self, inputs, valid, initial, features, available, reliability, adjacency, previous, joined, recent=None):
        w = self.time_weights
        if self.time_only:
            base = w[0] + w[1] * inputs[..., 3].unsqueeze(-1)
        else:
            base = w[0] + (inputs @ w[1:5]).unsqueeze(-1)
            # A bounded self-excitation coefficient limits runaway cascades.
            base = base + 0.6 * w[5].tanh() * previous.sum(-1, keepdim=True).log1p()
            if self.strategy != "homogeneous":
                base = base + self.activity_weight * initial.log1p()
        if self.strategy.startswith("entry"):
            stage = joined.float()
            base = base + (
                self.entry_weights[0] * stage
                + self.entry_weights[1] * previous.log1p()
                + self.entry_weights[2] * stage * inputs[..., 3].unsqueeze(-1)
            )
        if self.strategy in ("feedback", "entry_graph", "entry_gate"):
            neighbors = torch.einsum("sij,s...j->s...i", adjacency, (previous > 0).float())
        if self.strategy in ("entry_graph", "entry_gate"):
            newcomer = (~joined).float()
            base = base + (
                self.graph_entry_weights[0] * features[..., 0] * newcomer
                + self.graph_entry_weights[1] * neighbors
                + self.graph_entry_weights[2] * neighbors * newcomer
            )
        if self.strategy == "entry_static":
            base = base + self.topology_weight * features[..., 0] * (~joined)
        if self.strategy == "entry_recent":
            neighbor_recency = torch.einsum("sij,s...j->s...i", adjacency, recent)
            base = base + self.topology_weight * neighbor_recency * (~joined)
        if self.strategy in SINGLE_DIMENSION:
            # Match the per-dimension scale of fixed fusion, with other inputs removed.
            base = base + self.dimension_weight * features[..., SINGLE_DIMENSION[self.strategy]] / 3
        if self.strategy in FEATURE_STRATEGIES:
            gates = torch.zeros_like(features)
            if self.strategy in GATED_STRATEGIES:
                cross = self.cross * (1 - torch.eye(3))
                gates = self.gate_bias + reliability * self.gate_reliability + features @ cross
                if self.strategy in ("feedback", "entry_gate"):
                    gates = gates + neighbors.unsqueeze(-1) * self.neighbor_gate
            # Keep the denominator constant across missingness patterns. Missing dimensions
            # contribute zero and do not amplify the remaining topology score.
            gates = gates.masked_fill(~available, -8)
            gates = torch.where(available, gates.clamp(-4, 4).exp(), torch.zeros_like(gates))
            shares = gates / (gates.sum(-1, keepdim=True) + (~available).sum(-1, keepdim=True)).clamp_min(1e-7)
            base = base + (shares * features * self.feature_weights).sum(-1)
        return torch.where(valid, base.clamp(-12, 2).exp(), 0.0)


def fit_policy(strategy, penalty, dataset):
    inputs, valid, initial, features, available, reliability, adjacency, observed = dataset
    previous = torch.cat((initial[:, None, :], observed[:, :-1]), dim=1)
    joined = previous.cumsum(dim=1) > 0
    recent = None
    if strategy == "entry_recent":
        state = torch.zeros_like(initial)
        history = []
        for previous_bin in previous.unbind(dim=1):
            state = advance_recent(state, previous_bin)
            history.append(state)
        recent = torch.stack(history, dim=1)
    model = ReplyPolicy(strategy)
    opt = torch.optim.LBFGS(model.parameters(), max_iter=65, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        rate = model(
            inputs, valid[:, None], initial[:, None], features[:, None], available[:, None],
            reliability[:, None], adjacency, previous, joined, recent,
        )
        nll = ((rate - observed * rate.clamp_min(1e-8).log()) * valid[:, None]).sum() / (valid.sum() * inputs.shape[1])
        counts = rate.sum(-1)
        target = observed.sum(-1)
        curve = nn.functional.smooth_l1_loss(counts.log1p(), target.log1p())
        peak = nn.functional.smooth_l1_loss(counts.amax(-1).log1p(), target.amax(-1).log1p())
        regularization = sum(p.square().sum() for name, p in model.named_parameters() if name != "time_weights")
        loss = nll + 0.45 * curve + 0.10 * peak + penalty * regularization
        loss.backward()
        return loss

    opt.step(closure)
    return model.eval()


@torch.inference_mode()
def rollouts(model, dataset, seeds):
    inputs, valid, initial, features, available, reliability, adjacency, outcomes = dataset
    n, steps, users = outcomes.shape
    # Reuse uniforms across variants so noise is paired at scene/seed/user/step level.
    uniforms = np.random.default_rng(20261203).random((steps, n, seeds, users))
    previous = initial[:, None].expand(-1, seeds, -1)
    joined = previous > 0
    replied_during_prediction = torch.zeros_like(joined)
    recent = joined.float()
    counts = np.empty((n, seeds, steps))
    actions = []
    for step in range(steps):
        rate = model(inputs[:, step, None], valid[:, None], initial[:, None],
                     features[:, None], available[:, None], reliability[:, None], adjacency, previous, joined, recent)
        draw = poisson.ppf(uniforms[step], rate.expand(-1, seeds, -1).numpy())
        counts[:, :, step] = draw.sum(-1)
        actions.append(draw[0, 0].astype(int).tolist())
        previous = torch.from_numpy(draw).float()
        replied_during_prediction |= previous > 0
        joined = (initial[:, None] > 0) | replied_during_prediction
        recent = advance_recent(recent, previous)
    target = outcomes.sum(-1).numpy()
    primary = np.abs(np.log1p(counts) - np.log1p(target[:, None])).mean(-1).mean(-1)
    peak = np.abs(counts.max(-1) - target[:, None].max(-1)).mean(-1)
    volume = np.abs(counts.sum(-1) - target[:, None].sum(-1)).mean(-1)
    entrance_probability = replied_during_prediction.float().mean(dim=1).numpy()
    actual_entrance = (outcomes.sum(dim=1) > 0).numpy()
    squared_error = (entrance_probability - actual_entrance) ** 2
    brier = {}
    for name, group in (
        ("user_brier", valid),
        ("early_user_brier", valid & (initial > 0)),
        ("newcomer_brier", valid & (initial == 0)),
    ):
        mask = group.numpy()
        denominator = mask.sum(-1)
        brier[name] = np.divide(
            (squared_error * mask).sum(-1), denominator,
            out=np.full(n, np.nan), where=denominator > 0,
        )
    return primary, peak, volume, counts[0, 0].astype(int).tolist(), actions, brier


def evaluate(splits, output, seeds, suite="initial"):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    scaler = feature_scaler(splits["train"])
    train = tensors(splits["train"], scaler)
    validation = tensors(splits["validation"], scaler)
    models = {}
    results = {}
    for strategy in SUITES[suite]:
        candidates = []
        for penalty in (0.03,) if strategy in ("homogeneous", "masked_time") else PENALTIES:
            model = fit_policy(strategy, penalty, train)
            primary, peak, _, _, _, _ = rollouts(model, validation, min(seeds, 32))
            candidates.append((float(primary.mean()), float(peak.mean()), penalty, model))
        mae, peak, penalty, model = min(candidates, key=lambda row: row[:3])
        models[strategy] = model
        results[strategy] = {"penalty": penalty, "validation_log1p_mae": mae, "validation_peak_error": peak}
        print("VALIDATION", strategy, results[strategy], flush=True)

    # The held-out event outcomes are first scored after the models and penalties are fixed.
    test = tensors(splits["test"], scaler)
    details = []
    examples = {}
    for strategy, model in models.items():
        primary, peak, volume, example, actions, brier_scores = rollouts(model, test, seeds)
        results[strategy].update(test_log1p_mae=float(primary.mean()), test_peak_error=float(peak.mean()),
                                 test_volume_error=float(volume.mean()))
        for key, values in brier_scores.items():
            finite = values[np.isfinite(values)]
            results[strategy][f"test_{key}"] = float(finite.mean()) if finite.size else None
        for index, (scene, mae, amplitude, total) in enumerate(zip(splits["test"], primary, peak, volume)):
            details.append({"strategy": strategy, "event": scene["event"], "scene": scene["scene"],
                            "log1p_mae": mae, "peak_error": amplitude, "volume_error": total,
                            **{key: values[index] if np.isfinite(values[index]) else ""
                               for key, values in brier_scores.items()}})
        examples[strategy] = {"reply_counts": example, "actions": actions}
        print("TEST", strategy, results[strategy], flush=True)
    with (output / "heldout_scene_metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    first = splits["test"][0]
    (output / "example_rollout.json").write_text(json.dumps(
        {"scene": first["scene"], "users": first["users"], "strategies": examples},
        indent=2), encoding="utf-8")
    (output / "study_results.json").write_text(json.dumps({
        "suite": suite,
        "seeds_per_scene": seeds,
        "scenes": {key: [scene["scene"] for scene in group] for key, group in splits.items()},
        "root_replies_excluded": {key: sum(s["root_future_replies_excluded"] for s in group)
                                  for key, group in splits.items()},
        "results": results,
    }, indent=2), encoding="utf-8")
    (output / "calibrated_parameters.json").write_text(json.dumps({
        "feature_mean": scaler[0].tolist(), "feature_scale": scaler[1].tolist(),
        "models": {
            name: {key: value.detach().tolist() for key, value in model.state_dict().items()}
            for name, model in models.items()
        },
    }, indent=2), encoding="utf-8")


def evaluate_topology(scenes, output, seeds, include_recent=False):
    """Leave each event out in turn to test the graph signal on a broader sample."""
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    event_scores = []
    for event in sorted({scene["event"] for scene in scenes}):
        train = [scene for scene in scenes if scene["event"] != event]
        test = [scene for scene in scenes if scene["event"] == event]
        scaler = feature_scaler(train)
        training = tensors(train, scaler)
        heldout = tensors(test, scaler)
        variants = ("entry", "entry_graph", "entry_static", "entry_recent") if include_recent else ("entry", "entry_graph")
        for strategy in variants:
            model = fit_policy(strategy, 0.03, training)
            mae, peak, _, _, _, brier_scores = rollouts(model, heldout, seeds)
            brier = brier_scores["newcomer_brier"]
            valid_brier = brier[np.isfinite(brier)]
            row = {
                "event": event, "strategy": strategy, "scenes": len(test),
                "log1p_mae": float(mae.mean()), "peak_error": float(peak.mean()),
                "newcomer_brier": float(valid_brier.mean()) if valid_brier.size else None,
            }
            event_scores.append(row)
            print(row, flush=True)
    with (output / "topology_by_event.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(event_scores[0]))
        writer.writeheader()
        writer.writerows(event_scores)
