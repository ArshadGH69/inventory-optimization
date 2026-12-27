"""Evaluate a frozen checkpoint and tuned baselines on identical held-out paths."""
import json
from pathlib import Path
import numpy as np
from store import q_policy, fixed, target, calendar, totals, metrics

ROOT = Path(__file__).parent


def policies(data):
    return {"Double DQN": q_policy(data["weights"]), "Fixed lot": fixed(*data["fixed"]),
            "Order up to": target(data["target"]), "Calendar": calendar(data["buffer"])}


def evaluate(data, seeds=range(5000, 5200)):
    trials = {k: totals(v, seeds) for k, v in policies(data).items()}
    report = {k: metrics(v) for k, v in trials.items()}
    delta = trials["Double DQN"][:, 0] - trials["Fixed lot"][:, 0]
    samples = np.random.default_rng(7).choice(delta, (5000, len(delta)), replace=True)
    report["paired_profit_difference"] = {
        "mean": round(delta.mean(), 2),
        "bootstrap_95_pct": np.quantile(samples.mean(axis=1), [.025, .975]).round(2).tolist()
    }
    return report


if __name__ == "__main__":
    result = evaluate(json.loads((ROOT / "policy.json").read_text()))
    text = json.dumps(result, indent=2)
    print(text)
    (ROOT / "results.json").write_text(text + "\n")
