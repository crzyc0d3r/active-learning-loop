"""Benchmark query strategies on the scikit-learn digits dataset.

Compares margin/entropy uncertainty sampling and the cooperative pseudo-label
variant against a random-sampling baseline, at identical labeling budgets.
Prints a per-round table and saves learning curves to learning_curves.png.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from active_learning import ActiveLearner

SEED = 42
BATCH = 25
ROUNDS = 10
SEED_SIZE = 30


def model_factory():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=SEED),
    )


def main() -> None:
    X, y = load_digits(return_X_y=True)
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=500, random_state=SEED, stratify=y
    )

    # Upper bound: what the model reaches with the whole pool labeled.
    full = model_factory().fit(X_pool, y_pool)
    upper = full.score(X_test, y_test)

    configs = {
        "random": dict(strategy="random"),
        "margin": dict(strategy="margin"),
        "entropy": dict(strategy="entropy"),
        "margin+coop": dict(strategy="margin", cooperative=True),
    }

    results = {}
    for name, kwargs in configs.items():
        learner = ActiveLearner(
            model_factory, batch_size=BATCH, rounds=ROUNDS, seed=SEED, **kwargs
        )
        results[name] = learner.run(X_pool, y_pool, X_test, y_test, seed_size=SEED_SIZE)

    header = f"{'labels':>7} | " + " | ".join(f"{name:>12}" for name in results)
    print(f"pool={len(X_pool)}  test={len(X_test)}  full-pool upper bound={upper:.4f}\n")
    print(header)
    print("-" * len(header))
    for i in range(ROUNDS + 1):
        n_labeled = results["random"][i].n_labeled
        row = " | ".join(f"{results[name][i].test_accuracy:>12.4f}" for name in results)
        print(f"{n_labeled:>7} | {row}")

    final = {name: hist[-1].test_accuracy for name, hist in results.items()}
    budget = results["random"][-1].n_labeled
    print(f"\nAt a budget of {budget} labels ({budget / len(X_pool):.1%} of the pool):")
    for name, acc in sorted(final.items(), key=lambda kv: -kv[1]):
        print(f"  {name:>12}: {acc:.4f}  (gap to full-pool model: {upper - acc:+.4f})")
    coop_last = results["margin+coop"][-1]
    print(f"\nCooperative round also used {coop_last.n_pseudo} pseudo-labeled samples.")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, hist in results.items():
        ax.plot(
            [r.n_labeled for r in hist],
            [r.test_accuracy for r in hist],
            marker="o",
            label=name,
        )
    ax.axhline(upper, color="gray", linestyle="--", label=f"all {len(X_pool)} labels")
    ax.set_xlabel("labeled samples")
    ax.set_ylabel("test accuracy")
    ax.set_title("Active learning on digits: uncertainty sampling vs random")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("learning_curves.png", dpi=150)
    print("\nSaved learning_curves.png")


if __name__ == "__main__":
    main()
