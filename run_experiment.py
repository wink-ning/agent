"""Run the minimal, event-held-out PHEME cognitive mapping pilot."""

import argparse
import asyncio
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from actr_engine import ACTREngine
from calibrated_policy import ReplyPolicy, feature_scaler, tensors
from calibrated_study import BIN_COUNT, label_concentration
from cognitive_mapping import CognitiveMapping
from evaluate import curve_metrics, decision_metrics, paired_intervals, plot_results, summarize, write_csv
from heterogeneity import DIMENSIONS, build_features, extract_text_features
from run_pilot import BIN_MINUTES, OBSERVATION_MINUTES, PREDICTION_END, read_scene, simulate

CONTROLS = {"Base": "activity", "Fusion": "fixed", "Gated Fusion": "gated"}
ACTR = {"ACT-R Base": "base", "ACT-R Unified": "unified", "ACT-R Mapping": "mapping"}
ABLATIONS = {"w/o Topology": 0, "w/o Cognition": 1, "w/o Emotion": 2, "w/o All": "all"}
SEEDS = (41, 42, 43, 44, 45)


class AgentPolicy(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.reply_prior = ReplyPolicy(CONTROLS.get(name, "activity"))
        if name in ACTR:
            self.mapping = CognitiveMapping(ACTR[name])
            self.engine = ACTREngine()

    def step(self, inputs, valid, initial, features, available, reliability, graph,
             previous, memory, omitted=None):
        rate = self.reply_prior(inputs, valid, initial, features, available, reliability,
                                graph, previous, memory > 0)
        if self.name in CONTROLS:
            return -torch.expm1(-rate), {}
        prior = (-torch.expm1(-rate)).clamp(1e-6, 1-1e-6).logit()
        neighbors = torch.einsum("sij,sj->si", graph, previous)
        modulation = self.mapping(features, available, reliability, neighbors, omitted)
        if omitted == "all":
            raise ValueError("Use a base mapping for the all-dimensions ablation")
        probability, trace = self.engine(prior, memory.log1p(), modulation)
        return probability * valid, trace


def build_scene(path, data, model, cache):
    name = path.stem
    root, root_text, replies, graph, _ = read_scene(data, name, path)
    observed = [r for r in replies if r[0] <= OBSERVATION_MINUTES]
    # The candidate set comes only from the actual early replies.
    users = sorted({user for _, user, _ in observed if user != root})
    if not users:
        return None
    known = set(users) | {root}
    graph = {(a,b) for a,b in graph if a in known and b in known}
    _, extracted = extract_text_features(root_text, observed, model, cache / f"{name}.json")
    available_text = {u for u in users if str(u) in extracted}
    features, following = build_features(users, graph, root, extracted)
    user_index = {u: i for i,u in enumerate(users)}
    counts = Counter(u for _,u,_ in observed)
    outcomes = np.zeros((BIN_COUNT, len(users)), dtype=int)
    excluded = 0
    for time, user, _ in replies:
        if OBSERVATION_MINUTES < time <= PREDICTION_END:
            if user in user_index:
                index = math.ceil((time - OBSERVATION_MINUTES) / BIN_MINUTES) - 1
                outcomes[index, user_index[user]] += 1
            else:
                excluded += 1
    return {
        "scene": name, "event": name.rsplit("_", 1)[0], "users": users,
        "early_counts": [counts[u] for u in users], "early_total": len(observed),
        "early_second_half_share": sum(t > OBSERVATION_MINUTES/2 for t,_,_ in observed) / len(observed),
        "features": [[features[u][dim] for dim in DIMENSIONS] for u in users],
        "reliability": [[float(bool(graph))] + [
            label_concentration(extracted.get(str(u), {}).get(dim+"_probabilities"))
            * min(1, features[u]["observed_texts"]/3) for dim in DIMENSIONS[1:]
        ] for u in users],
        "neighbors": [[user_index[v] for v in sorted(following[u]) if v in user_index] for u in users],
        "outcomes": outcomes.tolist(), "has_text": [u in available_text for u in users],
        "excluded_future_replies": excluded,
    }


def run_steps(model, dataset, uniforms=None, omitted=None):
    inputs, valid, initial, features, available, reliability, graph, _ = dataset
    previous = initial
    memory = initial
    probabilities, actions = [], []
    for step in range(inputs.shape[1]):
        p, _ = model.step(inputs[:, step], valid, initial, features, available,
                          reliability, graph, previous, memory, omitted)
        probabilities.append(p)
        # The training rollout carries expected model actions, never future replies.
        previous = p if uniforms is None else (uniforms[:, step] < p).float()
        actions.append(previous)
        memory = 0.75 * memory + previous
    return torch.stack(probabilities, 1), torch.stack(actions, 1)


def fit(name, dataset, epochs):
    model = AgentPolicy(name)
    opt = torch.optim.Adam(model.parameters(), lr=0.12)
    valid = dataset[1][:, None].expand_as(dataset[-1])
    labels = (dataset[-1] > 0).float()
    for _ in range(epochs):
        opt.zero_grad()
        p, _ = run_steps(model, dataset)
        loss = nn.functional.binary_cross_entropy(p[valid].clamp(1e-7, 1-1e-7), labels[valid])
        loss += .002 * sum(v.square().sum() for v in model.parameters())
        loss.backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def evaluate_event(model, dataset, scenes, omitted=None):
    probabilities, counts, actions = [], [], []
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        p, a = run_steps(model, dataset, torch.rand(dataset[-1].shape, generator=rng), omitted)
        probabilities.append(p.numpy()); actions.append(a.numpy())
        counts.append(a.sum(-1).numpy())
    probabilities, counts, actions = map(np.asarray, (probabilities, counts, actions))
    output = []
    for index, scene in enumerate(scenes):
        n = len(scene["users"])
        actual = np.array(scene["outcomes"])
        output.append({
            "scene": scene["scene"], "event": scene["event"], "has_text": scene["has_text"],
            "labels": (actual > 0).astype(int), "probabilities": probabilities[:, index, :, :n],
            "actual_counts": actual.sum(-1), "simulated_counts": counts[:, index],
            "curves": [curve_metrics(row, actual.sum(-1)) for row in counts[:, index]],
            "user_ids": scene["users"], "simulated_actions": actions[:, index, :, :n].astype(int),
            "example_actions": actions[0, index, :, :n].astype(int).tolist(),
        })
    return output


def mechanism(model):
    rows = []
    within = torch.ones(1, 1, 3)
    with torch.inference_mode():
        for dim, name in enumerate(DIMENSIONS):
            for value in np.linspace(-2, 2, 17):
                f = torch.zeros(1, 1, 3)
                f[..., dim] = float(value)
                mapped = model.mapping(f, within.bool(), within, torch.zeros(1,1))
                _, trace = model.engine(torch.full((1,1), -3.0), torch.ones(1,1), mapped)
                rows.append({"dimension": name, "value": value, **{k: float(v.item()) for k,v in trace.items()}})
    return rows


def verify_oasis(data, output, database):
    if database.exists():
        raise FileExistsError(database)
    sample = json.loads((output/"oasis_example_actions.json").read_text(encoding="utf-8"))
    original = data/"processed"/f"{sample['scene']}.csv"
    root, root_text, replies, graph, _ = read_scene(data, sample["scene"], original)
    actor_ids = [root, *sample["users"]]
    remap = {user: i for i, user in enumerate(actor_ids)}
    with original.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        profiles = {int(row[""]): row for row in reader}
    database.parent.mkdir(parents=True, exist_ok=True)
    filtered = database.with_suffix(".csv")
    with filtered.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for user in actor_ids:
            writer.writerow({**profiles[user], "": remap[user]})
    graph = {(remap[a],remap[b]) for a,b in graph if a in remap and b in remap}
    observed = [(t,remap[u],body) for t,u,body in replies if t <= OBSERVATION_MINUTES]

    def select(step, previous_counts):
        del previous_counts
        return [remap[u] for u, replied in zip(sample["users"], sample["actions"][step]) if replied]

    counts, agents, _, _ = asyncio.run(simulate(
        filtered, database, 0, root_text, observed, graph, "all", SEEDS[0], "rule", {}, {},
        choose_replies=select,
    ))
    if list(counts.values()) != sample["simulated_counts"]:
        raise RuntimeError("OASIS replies did not match the cognitive mapping rollout")
    (output/"oasis_verification.json").write_text(json.dumps({
        "scene": sample["scene"], "agents_including_author": agents,
        "provenance": "replay of frozen ACT-R Mapping actions",
        "bins_verified": len(counts), "simulated_replies": sum(counts.values()),
        "matches_batch": True,
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    for key in ("data", "model", "cache", "pilot", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--verify-oasis", type=Path, metavar="SQLITE_PATH")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.verify_oasis:
        verify_oasis(args.data, args.output, args.verify_oasis)
        return
    pilot = json.loads(args.pilot.read_text(encoding="utf-8"))
    names = sorted({r["scene"] for split in pilot.values() for r in split})
    scenes = []
    for name in names:
        scene = build_scene(args.data/"processed"/f"{name}.csv", args.data, args.model, args.cache)
        if scene is not None:
            scenes.append(scene)
    variants = (*CONTROLS, *ACTR, *ABLATIONS)
    events = sorted({s["event"] for s in scenes})
    records = {name: [] for name in variants}
    curves = []
    weights = {}
    for event in events:
        train = [s for s in scenes if s["event"] != event]
        test = [s for s in scenes if s["event"] == event]
        scaler = feature_scaler(train)
        training, heldout = tensors(train, scaler), tensors(test, scaler)
        for name in (*CONTROLS, *ACTR):
            model = fit(name, training, args.epochs)
            records[name].extend(evaluate_event(model, heldout, test))
            if name == "ACT-R Mapping":
                for ablation, dimension in ABLATIONS.items():
                    if dimension == "all":
                        # Keep all trained engine/prior parameters and silence feature modulation.
                        model.mapping.mode = "base"
                        records[ablation].extend(evaluate_event(model, heldout, test))
                        model.mapping.mode = "mapping"
                    else:
                        records[ablation].extend(evaluate_event(model, heldout, test, dimension))
                curves.extend({"heldout_event": event, **row} for row in mechanism(model))
                weights[event] = {k:v.detach().tolist() for k,v in model.state_dict().items()}
        print("Finished", event, len(test), flush=True)
    out = args.output
    write_csv(out/"model_comparison.csv", summarize(records, (*CONTROLS, *ACTR), len(SEEDS)))
    write_csv(out/"ablations.csv", summarize(records, ("ACT-R Mapping", *ABLATIONS), len(SEEDS)))
    write_csv(out/"paired_intervals.csv", paired_intervals(records, ("ACT-R Base", "ACT-R Unified", "Gated Fusion")))
    write_csv(out/"mechanism.csv", curves)
    groups = []
    for name in (*CONTROLS, *ACTR):
        for flag in (True, False):
            probability, truth = [], []
            for item in records[name]:
                mask = np.array(item["has_text"]) == flag
                probability.extend(item["probabilities"].mean(0)[:, mask].ravel())
                truth.extend(item["labels"][:, mask].ravel())
            groups.append({"model": name, "has_text": flag, "decisions": len(truth), "positive": int(sum(truth)),
                           **decision_metrics(np.array(probability), np.array(truth))})
    write_csv(out/"text_coverage.csv", groups)
    trace = []
    for name in variants:
        for item in records[name]:
            for i, seed in enumerate(SEEDS):
                for step, count in enumerate(item["actual_counts"]):
                    trace.append({"model": name, "event": item["event"], "scene": item["scene"], "seed": seed,
                                  "end_minute": OBSERVATION_MINUTES+(step+1)*BIN_MINUTES,
                                  "actual_replies": int(count), "replies": int(item["simulated_counts"][i, step])})
    write_csv(out/"rollout_log.csv", trace)
    with gzip.open(out/"user_decision_log.csv.gz", "wt", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "event", "scene", "seed", "end_minute", "agent_id",
                         "has_early_text", "actual_reply", "reply_probability", "simulated_reply"))
        for name, items in records.items():
            for item in items:
                for i, seed in enumerate(SEEDS):
                    for step, labels in enumerate(item["labels"]):
                        for u, agent in enumerate(item["user_ids"]):
                            writer.writerow((name, item["event"], item["scene"], seed,
                                             OBSERVATION_MINUTES+(step+1)*BIN_MINUTES, agent,
                                             item["has_text"][u], labels[u], item["probabilities"][i, step, u],
                                             item["simulated_actions"][i, step, u]))
    (out/"fitted_mapping.json").write_text(json.dumps(weights, indent=2), encoding="utf-8")
    (out/"protocol.json").write_text(json.dumps({
        "scenes": len(scenes), "events": events, "seeds": SEEDS, "epochs": args.epochs,
        "candidate_users": sum(len(s["users"]) for s in scenes),
        "eligible_future_replies": sum(sum(map(sum, s["outcomes"])) for s in scenes),
        "future_replies_outside_cohort": sum(s["excluded_future_replies"] for s in scenes),
        "scenes_with_future_replies": sum(bool(sum(map(sum,s["outcomes"]))) for s in scenes),
        "within_cohort_graph_edges": sum(len(v) for s in scenes for v in s["neighbors"]),
        "graph_snapshot_timestamp_verified": False,
    }, indent=2), encoding="utf-8")
    example = records["ACT-R Mapping"][0]
    sample = next(s for s in scenes if s["scene"] == example["scene"])
    (out/"oasis_example_actions.json").write_text(json.dumps(
        {"scene": example["scene"], "users": sample["users"], "actions": example["example_actions"],
         "simulated_counts": example["simulated_counts"][0].tolist()}, indent=2), encoding="utf-8")
    plot_results(out, curves, records)


if __name__ == "__main__":
    main()
