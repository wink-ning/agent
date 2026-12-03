"""Metrics and paired event bootstrap for the cognitive mapping experiment."""

import csv
import numpy as np
from sklearn.metrics import average_precision_score


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def decision_metrics(probability, labels):
    if not labels.size:
        return {"brier": None, "log_loss": None, "pr_auc": None}
    p = np.clip(probability, 1e-7, 1 - 1e-7)
    return {
        "brier": float(np.mean((p - labels) ** 2)),
        "log_loss": float(-np.mean(labels * np.log(p) + (1-labels) * np.log1p(-p))),
        "pr_auc": float(average_precision_score(labels, p)) if len(np.unique(labels)) == 2 else None,
    }


def curve_metrics(simulated, actual):
    return {
        "curve_mae": float(np.mean(np.abs(np.log1p(simulated) - np.log1p(actual)))),
        "peak_error": float(abs(simulated.max() - actual.max())),
    }


def summarize(records, variants, seeds):
    rows = []
    for variant in variants:
        items = records[variant]
        row = {"model": variant, "scenes": len(items)}
        for metric in ("brier", "log_loss", "pr_auc", "curve_mae", "peak_error"):
            if metric in ("curve_mae", "peak_error"):
                values = [np.mean([r["curves"][i][metric] for r in items]) for i in range(seeds)]
            else:
                values = [decision_metrics(
                    np.concatenate([r["probabilities"][i].ravel() for r in items]),
                    np.concatenate([r["labels"].ravel() for r in items]),
                )[metric] for i in range(seeds)]
            available = [v for v in values if v is not None]
            row[f"{metric}_mean"] = float(np.mean(available)) if available else None
            row[f"{metric}_sd"] = float(np.std(available, ddof=1)) if len(available) > 1 else None
        rows.append(row)
    return rows


def paired_intervals(records, comparisons):
    rng = np.random.default_rng(20261203)
    rows = []
    for target in comparisons:
        ours, control = records["ACT-R Mapping"], records[target]
        events = sorted({item["event"] for item in ours})
        indices = {
            ev: np.array([i for i, item in enumerate(ours) if item["event"] == ev])
            for ev in events
        }
        def delta(selected):
            a = [ours[i] for i in selected]
            b = [control[i] for i in selected]
            y = np.concatenate([x["labels"].ravel() for x in a])
            lhs = decision_metrics(np.concatenate([r["probabilities"].mean(0).ravel() for r in a]), y)
            rhs = decision_metrics(np.concatenate([r["probabilities"].mean(0).ravel() for r in b]), y)
            return [None if lhs[k] is None else lhs[k] - rhs[k] for k in ("brier", "log_loss", "pr_auc")] + [
                np.mean([np.mean([x[k] for x in r["curves"]]) for r in a])
                - np.mean([np.mean([x[k] for x in r["curves"]]) for r in b])
                for k in ("curve_mae", "peak_error")
            ]
        sampled = [delta(np.concatenate([indices[e] for e in rng.choice(events, len(events), replace=True)]))
                   for _ in range(500)]
        observed = delta(np.arange(len(ours)))
        for i, name in enumerate(("brier", "log_loss", "pr_auc", "curve_mae", "peak_error")):
            values = [r[i] for r in sampled if r[i] is not None]
            rows.append({"comparison": f"Mapping minus {target}", "metric": name,
                         "delta": observed[i], "events": len(events),
                         "lower_95": float(np.quantile(values, .025)) if values else None,
                         "upper_95": float(np.quantile(values, .975)) if values else None})
    return rows


def plot_results(output, mechanisms, records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = [
        ("topology", "social_stimulus", "Social stimulus"),
        ("cognitive", "memory_activation", "Memory activation"),
        ("affect", "reply_utility", "Reply-rule utility"),
    ]
    fig, panels = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    for axis, (dimension, variable, label) in zip(panels, targets):
        rows = [r for r in mechanisms if r["dimension"] == dimension]
        xs = sorted({r["value"] for r in rows})
        scores = [np.mean([r[variable] for r in rows if r["value"] == x]) for x in xs]
        axis.plot(xs, scores, color="#19477a")
        axis.set(xlabel=f"{dimension} (standardized)", ylabel=label)
        axis.grid(alpha=.2)
    fig.savefig(output/"mechanism_response.png", dpi=150)
    plt.close(fig)

    selected = max(records["ACT-R Mapping"], key=lambda r: r["actual_counts"].sum())
    x = np.arange(10, 251, 10)
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    axis.stairs(selected["actual_counts"], x, label="Observed", color="#19477a", linewidth=2)
    for name, style in (("ACT-R Mapping", "-"), ("ACT-R Unified", "--"), ("Base", ":")):
        item = next(r for r in records[name] if r["scene"] == selected["scene"])
        axis.stairs(item["simulated_counts"].mean(0), x, label=name, linestyle=style)
    axis.set(title=f"Replies among users known by minute 10\n{selected['scene']}",
             xlabel="Minutes since source post", ylabel="Replies per 10-minute bin")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.2)
    fig.savefig(output/"observed_vs_simulated.png", dpi=150)
    plt.close(fig)
