# active-learning-loop

Build a supervised model when you have (almost) no labeled data.

Labeling is expensive; model training is cheap. Active learning exploits that
asymmetry: instead of labeling a dataset upfront, you label a tiny seed set,
train a weak model, and then spend your labeling budget only on the samples
the model is *least sure about*. Confidently-predicted samples carry little
new information, so paying an annotator for them is wasted money.

This repo implements the full loop and benchmarks it honestly:

1. **Seed** — label a small random subset of the pool.
2. **Train** — fit a probabilistic classifier on everything labeled so far.
3. **Score** — compute an uncertainty score for every unlabeled sample
   (margin between top-2 class probabilities, least confidence, or entropy).
4. **Query** — send the most uncertain batch to the oracle for labels.
5. **Repeat** — until the budget runs out or accuracy is good enough.

It also includes the **cooperative learning** variant: samples the model is
already *very* confident about are pulled into training with the model's own
predictions as pseudo-labels, squeezing extra signal out of the unlabeled pool
for free. The one thing to be careful about is the confidence measure itself —
if it is poorly calibrated, every subsequent round inherits the damage, which
is why the demo compares strategies against a random-sampling baseline and a
full-pool upper bound rather than reporting a single number.

## Code map

| Path | What it does |
| --- | --- |
| `active_learning/strategies.py` | Query strategies: margin, least-confidence, entropy, random baseline. Low score = query first. |
| `active_learning/loop.py` | `ActiveLearner` — the seed/train/score/query cycle, with optional cooperative pseudo-labeling. |
| `demo.py` | Benchmark on the digits dataset: per-round accuracy table, final-budget comparison, learning-curve plot. |
| `requirements.txt` | numpy, scikit-learn, matplotlib. |

## How the loop fits together

```mermaid
flowchart TD
    A[Unlabeled pool] -->|random seed| B[Labeled set]
    B --> C[Train probabilistic model]
    C --> D[Predict on remaining pool]
    D --> E{Query strategy}
    E -->|lowest-confidence batch| F[Oracle labels them]
    F --> B
    D -->|"confidence >= floor<br/>(cooperative variant)"| G[Pseudo-labels]
    G --> C
    C --> H[Evaluate on held-out test set]
```

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

Expected outcome on the digits dataset: with ~280 labels (about a fifth of the
pool), margin sampling lands within a fraction of a point of the model trained
on all ~1300 labels, while random sampling at the same budget lags noticeably.
The script prints the round-by-round table and writes `learning_curves.png`.

To try a different strategy or dataset, swap the `model_factory` /
`configs` in `demo.py` — any estimator with `predict_proba` works.
