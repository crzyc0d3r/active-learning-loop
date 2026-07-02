"""The active learning loop.

Simulates the label-few / train / query cycle:

1. Label a tiny random seed set.
2. Train a probabilistic model on everything labeled so far.
3. Score the unlabeled pool with a query strategy.
4. "Ask the oracle" for labels on the lowest-scoring (most uncertain) batch.
5. Repeat.

The oracle is simulated by revealing the ground-truth labels of the queried
pool samples, which is the standard way to benchmark strategies offline.

The cooperative variant additionally pseudo-labels unlabeled samples the model
is already very confident about and adds them to the training set for that
round (using the model's own predictions as labels).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import numpy as np

from .strategies import STRATEGIES


@dataclass
class RoundResult:
    round: int
    n_labeled: int
    n_pseudo: int
    test_accuracy: float


class ActiveLearner:
    def __init__(
        self,
        model_factory: Callable,
        strategy: str = "margin",
        batch_size: int = 25,
        rounds: int = 12,
        cooperative: bool = False,
        confidence_floor: float = 0.95,
        seed: int = 0,
    ):
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
        self.model_factory = model_factory
        self.strategy = strategy
        self.batch_size = batch_size
        self.rounds = rounds
        self.cooperative = cooperative
        self.confidence_floor = confidence_floor
        self.seed = seed

    def run(
        self,
        X_pool: np.ndarray,
        y_pool: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        seed_size: int = 30,
    ) -> List[RoundResult]:
        rng = np.random.default_rng(self.seed)
        n = len(X_pool)
        labeled = np.zeros(n, dtype=bool)
        labeled[rng.choice(n, size=seed_size, replace=False)] = True

        score_fn = STRATEGIES[self.strategy]
        history: List[RoundResult] = []

        for round_idx in range(self.rounds + 1):
            X_train, y_train = X_pool[labeled], y_pool[labeled]
            model = self.model_factory()
            model.fit(X_train, y_train)

            n_pseudo = 0
            if self.cooperative:
                unl_idx = np.flatnonzero(~labeled)
                if len(unl_idx):
                    proba = model.predict_proba(X_pool[unl_idx])
                    confident = proba.max(axis=1) >= self.confidence_floor
                    n_pseudo = int(confident.sum())
                    if n_pseudo:
                        pseudo_y = model.classes_[proba[confident].argmax(axis=1)]
                        X_aug = np.vstack([X_train, X_pool[unl_idx[confident]]])
                        y_aug = np.concatenate([y_train, pseudo_y])
                        model = self.model_factory()
                        model.fit(X_aug, y_aug)

            history.append(
                RoundResult(
                    round=round_idx,
                    n_labeled=int(labeled.sum()),
                    n_pseudo=n_pseudo,
                    test_accuracy=float(model.score(X_test, y_test)),
                )
            )

            if round_idx == self.rounds:
                break

            unl_idx = np.flatnonzero(~labeled)
            if len(unl_idx) == 0:
                break

            proba = model.predict_proba(X_pool[unl_idx])
            scores = score_fn(proba, rng)
            k = min(self.batch_size, len(unl_idx))
            queried = unl_idx[np.argsort(scores)[:k]]
            labeled[queried] = True  # simulated oracle reveals y_pool[queried]

        return history
