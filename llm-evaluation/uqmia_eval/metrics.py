"""Per-model metrics for the multiple-choice evaluation.

Every function takes plain numpy arrays so it can be tested in isolation.

Conventions
-----------
- ``correct``: 1 if the model's top option was the keyed answer, else 0.
- ``conf``:    probability the model assigned to the option it chose
               (softmax over the four answer-letter logits).
- ``probs``:   (n_items, 4) softmax probabilities over the options.
- ``key``:     (n_items,) index of the keyed answer in ``probs``.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- accuracy
def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return np.nan, np.nan
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ---------------------------------------------------- AUROC (DeLong 1988)
def _midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def _delong_components(y: np.ndarray, s: np.ndarray):
    """Structural components of the AUROC (Sun & Xu 2014 fast DeLong)."""
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    tx, ty = _midrank(pos), _midrank(neg)
    tz = _midrank(np.concatenate([pos, neg]))
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v10 = (tz[:m] - tx) / n          # one per positive
    v01 = 1 - (tz[m:] - ty) / m      # one per negative
    return auc, v10, v01


def auroc_delong(y, s, alpha: float = 0.05):
    """AUROC with a DeLong confidence interval. Returns (auc, lo, hi)."""
    y, s = np.asarray(y), np.asarray(s, float)
    if y.min() == y.max():
        return np.nan, np.nan, np.nan
    auc, v10, v01 = _delong_components(y, s)
    var = v10.var(ddof=1) / len(v10) + v01.var(ddof=1) / len(v01)
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(var)
    return auc, max(0.0, auc - z * se), min(1.0, auc + z * se)


def paired_auroc_bootstrap(y_a, s_a, y_b, s_b, n_boot=5000, seed=0, alpha=0.05):
    """Difference AUROC(b) - AUROC(a) on the same items.

    The correctness labels differ between conditions, so the two AUROCs are
    computed on different positive/negative splits of the same items and the
    classical paired DeLong test does not apply. Items are resampled jointly
    (same draw for both conditions) to keep the pairing.
    """
    from sklearn.metrics import roc_auc_score
    y_a, s_a, y_b, s_b = map(np.asarray, (y_a, s_a, y_b, s_b))
    est = roc_auc_score(y_b, s_b) - roc_auc_score(y_a, s_a)
    rng = np.random.default_rng(seed)
    n = len(y_a)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y_a[i].min() == y_a[i].max() or y_b[i].min() == y_b[i].max():
            continue
        out.append(roc_auc_score(y_b[i], s_b[i]) - roc_auc_score(y_a[i], s_a[i]))
    out = np.asarray(out)
    lo, hi = np.percentile(out, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, lo, hi


# ------------------------------------------------------------- calibration
def ece(correct, conf, n_bins: int = 10) -> float:
    """Top-label expected calibration error, equal-width bins (Guo et al.)."""
    correct, conf = np.asarray(correct, float), np.asarray(conf, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def reliability_bins(correct, conf, n_bins: int = 10):
    """Per-bin (mean confidence, accuracy, count) for reliability diagrams."""
    correct, conf = np.asarray(correct, float), np.asarray(conf, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append((edges[b], edges[b + 1],
                     conf[m].mean() if m.any() else np.nan,
                     correct[m].mean() if m.any() else np.nan,
                     int(m.sum())))
    return rows


def brier(probs, key) -> float:
    """Multiclass Brier score: mean over items of sum_k (p_k - 1[k=key])^2."""
    probs = np.asarray(probs, float)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(key)), key] = 1
    return float(((probs - onehot) ** 2).sum(1).mean())


def nll(probs, key, eps: float = 1e-12) -> float:
    """Mean negative log-likelihood of the keyed answer."""
    probs = np.asarray(probs, float)
    return float(-np.log(np.clip(probs[np.arange(len(key)), key], eps, 1)).mean())


def bootstrap_ci(fn, *arrays, n_boot=5000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of ``fn(*arrays)``, resampling items."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        vals.append(fn(*(a[i] for a in arrays)))
    return tuple(np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]))
