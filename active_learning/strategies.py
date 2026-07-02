"""Query strategies.

Every strategy maps a matrix of predicted class probabilities (n_samples,
n_classes) to a score per sample. The active learning loop always queries the
samples with the LOWEST scores, so each function is written so that "low score"
means "the model is least sure about this sample".
"""

from __future__ import annotations

import numpy as np


def margin_score(proba: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Gap between the highest and second-highest class probability.

    A small gap means the model is torn between two classes, which is exactly
    the kind of sample worth sending to a human annotator.
    """
    top2 = np.sort(proba, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


def least_confidence_score(proba: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Probability of the predicted class. Low max-probability = uncertain."""
    return proba.max(axis=1)


def entropy_score(proba: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Negative predictive entropy (negated so that low score = high entropy)."""
    eps = 1e-12
    entropy = -(proba * np.log(proba + eps)).sum(axis=1)
    return -entropy


def random_score(proba: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Uniform random scores: the baseline every real strategy must beat."""
    rng = rng if rng is not None else np.random.default_rng()
    return rng.random(proba.shape[0])


STRATEGIES = {
    "margin": margin_score,
    "least_confidence": least_confidence_score,
    "entropy": entropy_score,
    "random": random_score,
}
