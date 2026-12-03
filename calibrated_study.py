"""Event-disjoint calibration study for the first innovation."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from heterogeneity import DIMENSIONS, build_features, extract_text_features
from run_pilot import BIN_MINUTES, OBSERVATION_MINUTES, PREDICTION_END, read_scene


EVENT_SPLIT = {
    "train": ("sydneysiege", "ferguson", "putinmissing", "prince-toronto"),
    "validation": ("germanwings-crash", "ebola-essien"),
    "test": ("charliehebdo", "ottawashooting"),
}
PRIOR_TEST_INSPECTIONS = {"charliehebdo_552805488631758849", "ottawashooting_524964948683005952",
                          "ottawashooting_524927281048080385"}
BIN_COUNT = (PREDICTION_END - OBSERVATION_MINUTES) // BIN_MINUTES
SCENES_PER_EVENT = 8


def label_concentration(probabilities):
    if not probabilities:
        return 0.0
    return 1 + sum(p * math.log(p) for p in probabilities.values() if p > 0) / math.log(3)


def scene_record(scene, event, root, user_count, graph, observed, replies, extracted):
    users = [user for user in range(user_count) if user != root]
    features, following = build_features(users, graph, root, extracted)
    early_counts = Counter(user for _, user, _ in observed)
    first_half = sum(time <= OBSERVATION_MINUTES / 2 for time, _, _ in observed)
    outcomes = [[0] * len(users) for _ in range(BIN_COUNT)]
    user_index = {user: i for i, user in enumerate(users)}
    root_future_replies = 0
    for time, user, _ in replies:
        if OBSERVATION_MINUTES < time <= PREDICTION_END:
            step = math.ceil((time - OBSERVATION_MINUTES) / BIN_MINUTES) - 1
            if user in user_index:
                outcomes[step][user_index[user]] += 1
            else:
                root_future_replies += 1
    return {
        "scene": scene,
        "event": event,
        "users": users,
        "early_counts": [early_counts[user] for user in users],
        "early_total": len(observed),
        "early_second_half_share": (len(observed) - first_half) / len(observed),
        "features": [[features[user][d] for d in DIMENSIONS] for user in users],
        "reliability": [
            [float(bool(graph))] + [
                label_concentration(extracted.get(str(user), {}).get(f"{d}_probabilities"))
                * min(1, features[user]["observed_texts"] / 3)
                for d in DIMENSIONS[1:]
            ] for user in users
        ],
        "neighbors": [
            [user_index[other] for other in sorted(following[user]) if other in user_index]
            for user in users
        ],
        "outcomes": outcomes,
        "root_future_replies_excluded": root_future_replies,
    }


def all_topology_scenes(data):
    scenes = []
    for profile in sorted((data / "processed").glob("*.csv")):
        scene = profile.stem
        root, _, replies, graph, user_count = read_scene(data, scene, profile)
        observed = [row for row in replies if row[0] <= OBSERVATION_MINUTES]
        if observed and user_count >= 2:
            scenes.append(scene_record(
                scene, scene.rsplit("_", 1)[0], root, user_count, graph, observed, replies, {}
            ))
    return scenes


def prepare(data, model, cache_dir, destination, followup_from=None):
    prior = json.loads(followup_from.read_text(encoding="utf-8")) if followup_from else None
    excluded = PRIOR_TEST_INSPECTIONS | {item["scene"] for item in prior["test"]} if prior else PRIOR_TEST_INSPECTIONS
    splits = {}
    for split, events in EVENT_SPLIT.items():
        if prior and split != "test":
            splits[split] = prior[split]
            continue
        selected = []
        for event in events:
            candidates = [
                path for path in (data / "processed").glob(f"{event}_*.csv")
                if path.stem not in excluded
            ]
            candidates.sort(key=lambda p: hashlib.sha256(p.stem.encode()).hexdigest())
            event_scenes = 0
            for profile in candidates:
                scene = profile.stem
                root, text, replies, graph, user_count = read_scene(data, scene, profile)
                observed = [row for row in replies if row[0] <= OBSERVATION_MINUTES]
                if not observed or user_count < 2:
                    continue
                _, extracted = extract_text_features(text, observed, model, cache_dir / f"{scene}.json")
                selected.append(
                    scene_record(scene, event, root, user_count, graph, observed, replies, extracted)
                )
                event_scenes += 1
                print(split, scene, "text coverage", len(extracted), "/", user_count, flush=True)
                if event_scenes == SCENES_PER_EVENT:
                    break
        splits[split] = selected
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(splits), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="command", required=True)
    prep = actions.add_parser("prepare")
    prep.add_argument("--data", required=True, type=Path)
    prep.add_argument("--model", required=True, type=Path)
    prep.add_argument("--cache", required=True, type=Path)
    prep.add_argument("--prepared", required=True, type=Path)
    prep.add_argument("--followup-from", type=Path, help="Keep training/validation and select previously unscored scenes")
    fit = actions.add_parser("evaluate")
    fit.add_argument("--prepared", required=True, type=Path)
    fit.add_argument("--output", required=True, type=Path)
    fit.add_argument("--seeds", type=int, default=64)
    fit.add_argument("--suite", choices=("initial", "entry", "masked", "single", "recent"), default="initial")
    topology = actions.add_parser("topology")
    topology.add_argument("--data", required=True, type=Path)
    topology.add_argument("--output", required=True, type=Path)
    topology.add_argument("--seeds", type=int, default=64)
    topology.add_argument("--include-recent", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data, args.model, args.cache, args.prepared, args.followup_from)
    elif args.command == "evaluate":
        from calibrated_policy import evaluate
        evaluate(json.loads(args.prepared.read_text(encoding="utf-8")), args.output, args.seeds, args.suite)
    else:
        from calibrated_policy import evaluate_topology
        evaluate_topology(all_topology_scenes(args.data), args.output, args.seeds, args.include_recent)


if __name__ == "__main__":
    main()
