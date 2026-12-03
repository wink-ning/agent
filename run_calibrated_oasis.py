"""Check a calibrated rollout by executing it step by step in OASIS."""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import poisson

from calibrated_policy import STRATEGIES, ReplyPolicy, advance_recent, tensors
from run_pilot import OBSERVATION_MINUTES, read_scene, simulate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    args = parser.parse_args()
    if args.database.exists():
        raise FileExistsError(args.database)
    splits = json.loads(args.prepared.read_text(encoding="utf-8"))
    parameters = json.loads((args.study / "calibrated_parameters.json").read_text(encoding="utf-8"))
    example = json.loads((args.study / "example_rollout.json").read_text(encoding="utf-8"))
    results = json.loads((args.study / "study_results.json").read_text(encoding="utf-8"))
    scene = next(item for item in splits["test"] if item["scene"] == example["scene"])
    profile = args.data / "processed" / f"{scene['scene']}.csv"
    root, text, replies, graph, _ = read_scene(args.data, scene["scene"], profile)
    observed = [row for row in replies if row[0] <= OBSERVATION_MINUTES]
    model = ReplyPolicy(args.strategy).eval()
    model.load_state_dict({
        key: torch.tensor(value) for key, value in parameters["models"][args.strategy].items()
    })
    scaler = np.array(parameters["feature_mean"]), np.array(parameters["feature_scale"])
    steps = len(scene["outcomes"])
    # The engine reads only initialization and the previous round's simulated actions.
    blank_scene = {**scene, "outcomes": [[0] * len(scene["users"]) for _ in range(steps)]}
    inputs, valid, initial, features, available, reliability, adjacency, _ = tensors([blank_scene], scaler)
    candidate_width = max(len(item["users"]) for item in splits["test"])
    uniforms = np.random.default_rng(20261203).random(
        (steps, len(splits["test"]), results["seeds_per_scene"], candidate_width)
    )[:, 0, 0, :len(scene["users"])]
    joined = initial > 0
    recent = torch.zeros_like(initial)

    @torch.inference_mode()
    def choose_replies(step, previous_counts):
        nonlocal joined, recent
        previous = torch.tensor([[previous_counts[user] for user in scene["users"]]], dtype=torch.float32)
        joined = joined | (previous > 0)
        recent = advance_recent(recent, previous)
        rate = model(inputs[:, step], valid, initial, features, available, reliability, adjacency, previous, joined, recent)
        draws = poisson.ppf(uniforms[step], rate[0].numpy()).astype(int)
        return [user for user, count in zip(scene["users"], draws) for _ in range(count)]

    counts, users, _, _ = asyncio.run(simulate(
        profile, args.database, root, text, observed, graph, "all", 42, args.strategy,
        {}, {}, choose_replies=choose_replies,
    ))
    if list(counts.values()) != example["strategies"][args.strategy]["reply_counts"]:
        raise RuntimeError("OASIS rollout did not match the batch study")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "scene": scene["scene"], "strategy": args.strategy, "agents": users,
        "bins_checked": len(counts), "simulated_replies": sum(counts.values()),
        "matches_batch_rollout": True,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
