import argparse
import ast
import asyncio
import csv
import json
import math
import random
import sqlite3
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from heterogeneity import DIMENSIONS, build_features, extract_text_features, reply_probability


SCENE = "sydneysiege_544391176137089024"
OBSERVATION_MINUTES = 10
PREDICTION_END = 250
BIN_MINUTES = 10


def read_scene(data_dir, scene, profile_path):
    with profile_path.open(encoding="utf-8", newline="") as file:
        profiles = list(csv.DictReader(file))
    agent_ids = {int(row["user_id"]): int(row[""]) for row in profiles}
    if len(agent_ids) != len(profiles) or list(agent_ids.values()) != list(range(len(profiles))):
        raise ValueError(f"Invalid profile indexing for {scene}")
    follow_edges = set()
    for row in profiles:
        follower = agent_ids[int(row["user_id"])]
        for platform_id in ast.literal_eval(row["following_list"]):
            followee = agent_ids.get(int(platform_id))
            if followee is not None and followee != follower:
                follow_edges.add((follower, followee))

    source = json.loads(
        (data_dir / "processed" / "source_tweet.json").read_text(encoding="utf-8")
    )[scene]
    root_user = agent_ids[int(source["user"]["id_str"])]
    references = json.loads(
        (data_dir / "ref_data" / f"{scene}.json").read_text(encoding="utf-8")
    )
    roots = []
    replies = []
    for user, messages in references.items():
        user = int(user)
        for message in messages:
            if (
                user == root_user
                and str(message["structure"]) == str(source["id_str"])
                and not message.get("response_chain")
            ):
                roots.append(message["content"])
            else:
                replies.append((message["time_gap"], user, message["content"]))
    [root_text] = roots
    return root_user, root_text, sorted(replies), follow_edges, len(profiles)


async def simulate(
    profile_path, db_path, root_user, root_text, observed, follow_edges, exposure, seed,
    strategy, features, following, choose_replies=None,
):
    import oasis
    from camel.models.stub_model import StubModel
    from camel.types import ModelType
    from oasis import ActionType, ManualAction, generate_twitter_agent_graph
    from oasis.social_platform.platform import Platform

    graph = await generate_twitter_agent_graph(
        profile_path=str(profile_path),
        model=StubModel(ModelType.STUB),
        available_actions=[ActionType.FOLLOW, ActionType.CREATE_POST, ActionType.CREATE_COMMENT],
    )
    agents = dict(graph.get_agents())
    env = oasis.make(
        agent_graph=graph,
        platform=Platform(db_path=str(db_path), recsys_type="random"),
        database_path=str(db_path),
    )
    rng = random.Random(seed)
    expected = {}
    candidates = sorted(set(agents) - {root_user})
    eligible = set(candidates)
    if exposure == "followers":
        eligible = {follower for follower, followee in follow_edges if followee == root_user}
    previous_repliers = {user for _, user, _ in observed}
    previous_counts = Counter(user for _, user, _ in observed)
    decision_log = []
    await env.reset()
    try:
        follow_actions = {}
        for follower, followee in sorted(follow_edges):
            follow_actions.setdefault(agents[follower], []).append(
                ManualAction(
                    action_type=ActionType.FOLLOW, action_args={"followee_id": followee}
                )
            )
        await env.step(follow_actions)
        await env.step({
            agents[root_user]: ManualAction(
                action_type=ActionType.CREATE_POST, action_args={"content": root_text}
            )
        })
        with sqlite3.connect(db_path) as db:
            [(post_id,)] = db.execute("SELECT post_id FROM post")

        def comment(text):
            return ManualAction(
                action_type=ActionType.CREATE_COMMENT,
                action_args={"post_id": post_id, "content": text},
            )

        # Historical replies are injected together at initialization and excluded from scoring.
        initial_actions = {}
        for _, user, content in observed:
            initial_actions.setdefault(agents[user], []).append(comment(content))
        await env.step(initial_actions)
        rate_per_user = len(observed) / len(candidates)
        bins = range(OBSERVATION_MINUTES, PREDICTION_END, BIN_MINUTES)
        for index, start in enumerate(bins, start=1):
            base_probability = min(1.0, rate_per_user / (1 + index))
            if choose_replies is not None:
                selected = choose_replies(index - 1, previous_counts)
            else:
                # Draw for every candidate in both conditions so exposure is the only change.
                selected = []
                for user in candidates:
                    probability = base_probability
                    eligible_user = user in eligible
                    if strategy != "rule":
                        neighbors = following.get(user, set())
                        feedback = len(neighbors & previous_repliers) / len(neighbors) if neighbors else 0.0
                        probability, weights = reply_probability(
                            base_probability, features[user], feedback, gated=strategy == "gated"
                        )
                    replied = rng.random() < probability and eligible_user
                    if replied:
                        selected.append(user)
                    if strategy != "rule":
                        decision_log.append({
                            "start_min_exclusive": start,
                            "agent_id": user,
                            "eligible": eligible_user,
                            "base_reply_probability": base_probability,
                            "reply_probability_if_exposed": probability,
                            "previous_neighbor_reply_fraction": feedback,
                            **{key: features[user][key] for key in DIMENSIONS},
                            **{f"{key}_weight": weights[key] for key in DIMENSIONS},
                            "replied": replied,
                        })
            if not set(selected) <= eligible:
                raise ValueError("A policy selected a user outside the exposure set")
            expected[start] = len(selected)
            reply_actions = {}
            for user in selected:
                reply_actions.setdefault(agents[user], []).append(
                    comment("Simulated reply used for the reply-count experiment.")
                )
            await env.step(reply_actions)
            with sqlite3.connect(db_path) as db:
                previous_counts = Counter(dict(db.execute(
                    "SELECT user_id, COUNT(*) FROM comment WHERE created_at = ? GROUP BY user_id",
                    (index + 2,),
                )))
            if previous_counts != Counter(selected):
                raise RuntimeError(f"OASIS failed to execute all scheduled replies in bin {start}")
            previous_repliers = set(previous_counts)
    finally:
        await env.close()

    with sqlite3.connect(db_path) as db:
        grouped = dict(db.execute("SELECT created_at, COUNT(*) FROM comment GROUP BY created_at"))
        imported_edges = set(db.execute("SELECT follower_id, followee_id FROM follow"))
        if imported_edges != follow_edges:
            raise RuntimeError("The OASIS follow graph differs from the PHEME scene")
        assert db.execute(
            "SELECT COUNT(*) FROM comment WHERE post_id <> ?", (post_id,)
        ).fetchone()[0] == 0
        simulated_authors = {
            user for (user,) in db.execute("SELECT DISTINCT user_id FROM comment WHERE created_at > 2")
        }
        if not simulated_authors <= eligible:
            raise RuntimeError("A simulated reply came from a user outside the exposure set")
    if len(observed) != grouped.get(2, 0):
        raise RuntimeError(f"Historical replies did not reach OASIS: {grouped}")
    counts = {
        start: grouped.get(index + 3, 0)
        for index, start in enumerate(expected)
    }
    if counts != expected:
        raise RuntimeError(f"OASIS reply counts differ from scheduled actions: {grouped}")
    return counts, len(agents), len(eligible), decision_log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scene", default=SCENE)
    parser.add_argument("--exposure", choices=("all", "followers"), default="all")
    parser.add_argument("--strategy", choices=("rule", "fixed", "gated"), default="rule")
    parser.add_argument("--feature-model", type=Path, help="Local instruct model for text features")
    parser.add_argument("--feature-cache", type=Path, help="Share observation-only scores across strategies")
    args = parser.parse_args()
    if args.strategy != "rule" and not (args.feature_model and args.feature_model.is_dir()):
        parser.error("--strategy fixed or gated requires --feature-model with downloaded model files")
    if args.database.exists():
        raise FileExistsError(args.database)
    profile = args.data / "processed" / f"{args.scene}.csv"
    root_user, root_text, replies, follow_edges, user_count = read_scene(args.data, args.scene, profile)
    observed = [reply for reply in replies if reply[0] <= OBSERVATION_MINUTES]
    features, following = {}, {}
    model_name = None
    if args.strategy != "rule":
        model_name, extracted = extract_text_features(
            root_text, observed, args.feature_model, args.feature_cache
        )
        features, following = build_features(
            (user for user in range(user_count) if user != root_user),
            follow_edges, root_user, extracted,
        )
    actual = Counter(
        OBSERVATION_MINUTES
        + (math.ceil((minutes - OBSERVATION_MINUTES) / BIN_MINUTES) - 1) * BIN_MINUTES
        for minutes, _, _ in replies
        if OBSERVATION_MINUTES < minutes <= PREDICTION_END
    )
    args.output.mkdir(parents=True, exist_ok=True)
    simulated, users, exposed_users, decision_log = asyncio.run(
        simulate(
            profile, args.database, root_user, root_text, observed, follow_edges,
            args.exposure, args.seed, args.strategy, features, following,
        )
    )
    with (args.output / "reply_curve.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["start_min_exclusive", "end_min_inclusive", "observed_replies", "simulated_replies"])
        for start, count in simulated.items():
            writer.writerow([start, start + BIN_MINUTES, actual[start], count])
    actual_peak = max(actual[start] for start in simulated)
    simulated_peak = max(simulated.values())
    metrics = {
        "oasis_version": version("camel-oasis"),
        "scene": args.scene,
        "seed": args.seed,
        "agents": users,
        "exposure": args.exposure,
        "strategy": args.strategy,
        "eligible_reply_users": exposed_users,
        "follow_edges": len(follow_edges),
        "historical_replies_injected": len(observed),
        "actual_future_replies": sum(actual.values()),
        "simulated_future_replies": sum(simulated.values()),
        "count_mae": sum(abs(actual[k] - v) for k, v in simulated.items()) / len(simulated),
        "log1p_mae": sum(abs(math.log1p(actual[k]) - math.log1p(v)) for k, v in simulated.items()) / len(simulated),
        "actual_peak_replies": actual_peak,
        "simulated_peak_replies": simulated_peak,
        "peak_reply_count_absolute_error": abs(simulated_peak - actual_peak),
    }
    if decision_log:
        with (args.output / "decision_trace.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(decision_log[0]))
            writer.writeheader()
            writer.writerows(decision_log)
        metrics["feature_model"] = model_name
        metrics["users_with_observed_text_features"] = sum(
            item["cognitive"] is not None for item in features.values()
        )
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
