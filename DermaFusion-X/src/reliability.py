"""Patient-clustered inference. Only NumPy is needed for the public tests."""

import math

import numpy as np


def _groups(ids, n):
    ids = np.asarray(ids)
    if (
        ids.shape != (n,)
        or not n
        or any(str(k).strip().lower() in {"", "none", "nan", "<na>"} for k in ids)
    ):
        raise ValueError("Each row needs a patient group")
    return np.unique(ids, return_inverse=True)[1]


def _probabilities(p):
    p = np.asarray(p, float)
    if (
        p.ndim != 2
        or not p.size
        or p.shape[1] < 2
        or not np.all(np.isfinite(p))
        or np.any((p < 0) | (p > 1))
        or not np.allclose(p.sum(1), 1, atol=1e-6)
    ):
        raise ValueError("Expected one normalized probability vector per row")
    return p


def _labels(y, p):
    y = np.asarray(y)
    if (
        y.shape != (len(p),)
        or y.dtype.kind not in "iu"
        or np.any((y < 0) | (y >= p.shape[1]))
    ):
        raise ValueError("Invalid target indices")
    return y


def patient_cutoff(prob, labels, patients, alpha=0.1):
    """Use the worst true-label score for each calibration patient."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    p = _probabilities(prob)
    y = _labels(labels, p)
    group = _groups(patients, len(y))
    scores = np.zeros(group.max() + 1)
    np.maximum.at(scores, group, 1 - p[np.arange(len(y)), y])
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        return 1.0
    return float(np.sort(scores)[rank - 1])


def prediction_sets(prob, cutoff):
    if not 0 <= cutoff <= 1:
        raise ValueError("Invalid cutoff")
    return (1 - _probabilities(prob)) <= cutoff


def coverage(sets, y, patients):
    sets = np.asarray(sets)
    if sets.dtype != bool or sets.ndim != 2:
        raise ValueError("Expected membership matrix")
    y = _labels(y, sets)
    group = _groups(patients, len(y))
    ok = sets[np.arange(len(y)), y]
    missed = np.bincount(group, weights=~ok)
    sizes = sets.sum(1)
    return dict(
        patients=len(missed),
        covered=int(sum(missed == 0)),
        patient_coverage=float(np.mean(missed == 0)),
        image_coverage=float(ok.mean()),
        mean_size=float(sizes.mean()),
        empty=int(sum(sizes == 0)),
        singletons=int(sum(sizes == 1)),
    )


def paired_accuracy(y, a, b, patients, seed=42, draws=10000):
    """Image accuracy difference with whole-patient bootstrap and paired sign flips."""
    y, a, b = map(np.asarray, (y, a, b))
    if y.ndim != 1 or y.shape != a.shape or a.shape != b.shape or draws < 1:
        raise ValueError("Predictions must be aligned")
    groups = _groups(patients, len(y))
    count = np.bincount(groups)
    delta = np.bincount(groups, weights=(a == y).astype(int) - (b == y).astype(int))
    rng = np.random.default_rng(seed)
    resamples = []
    extreme = 0
    for start in range(0, draws, 256):
        shape = (min(256, draws - start), len(count))
        idx = rng.integers(len(count), size=shape)
        resamples.extend(delta[idx].sum(1) / count[idx].sum(1))
        signs = 2 * rng.integers(2, size=shape) - 1
        extreme += int((abs((signs * delta).sum(1)) >= abs(delta.sum())).sum())
    return dict(
        patients=len(count),
        delta=float(delta.sum() / len(y)),
        ci95=np.quantile(resamples, [0.025, 0.975]).tolist(),
        p_two_sided=(1 + extreme) / (1 + draws),
        draws=draws,
    )


def overlap(a, b):
    """IoU of top-decile regions. Exclude flat or non-finite maps explicitly."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not a.size:
        raise ValueError("Heatmaps must align")
    if any(not np.isfinite(x).all() or np.ptp(x) < 1e-7 for x in (a, b)):
        return None
    u, v = [(x >= np.quantile(x, 0.90)) & (x > 0) for x in (a, b)]
    union = (u | v).sum()
    return float((u & v).sum() / union) if union else None
