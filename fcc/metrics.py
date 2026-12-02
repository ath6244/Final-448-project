"""Fast numpy metrics, bootstrap CIs, paired tests, calibration."""
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from .config import BINARY_TRUE, BINARY_TRUE_SENS, LABEL2IDX, LABELS

K = len(LABELS)
_BIN = np.array([int(l in BINARY_TRUE) for l in LABELS])
_BIN_SENS = np.array([int(l in BINARY_TRUE_SENS) for l in LABELS])


def to_idx(labels):
    return np.array([LABEL2IDX[l] for l in labels], dtype=int)


def confusion(g, p, k):
    return np.bincount(g * k + p, minlength=k * k).reshape(k, k)


def macro_f1_from_cm(cm):
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)  # = 2tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1.mean()


def qwk_from_cm(cm):
    k = cm.shape[0]
    n = cm.sum()
    if n == 0:
        return np.nan
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    expected = np.outer(cm.sum(1), cm.sum(0)) / n
    den = (w * expected).sum()
    return 1.0 - (w * cm).sum() / den if den > 0 else np.nan


def all_metrics(g, p):
    """g, p: ordinal index arrays (0..5). Returns dict of every per-condition metric."""
    cm = confusion(g, p, K)
    gb, pb = _BIN[g], _BIN[p]
    gs, ps = _BIN_SENS[g], _BIN_SENS[p]
    return {
        "acc6": (g == p).mean(), "f1_6": macro_f1_from_cm(cm),
        "acc2": (gb == pb).mean(), "f1_2": macro_f1_from_cm(confusion(gb, pb, 2)),
        "acc2s": (gs == ps).mean(), "f1_2s": macro_f1_from_cm(confusion(gs, ps, 2)),
        "mae": np.abs(g - p).mean(), "qwk": qwk_from_cm(cm),
    }


METRIC_NAMES = ["acc6", "f1_6", "acc2", "f1_2", "acc2s", "f1_2s", "mae", "qwk"]


def bootstrap_indices(n, B=10_000, seed=0):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def bootstrap_metrics(g, p, idx):
    """Returns {metric: array of B bootstrap values}."""
    out = {m: np.empty(len(idx)) for m in METRIC_NAMES}
    for b, ix in enumerate(idx):
        r = all_metrics(g[ix], p[ix])
        for m in METRIC_NAMES:
            out[m][b] = r[m]
    return out


def ci(arr, alpha=0.05):
    a = arr[~np.isnan(arr)]
    if len(a) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(a, 100 * alpha / 2)), float(np.percentile(a, 100 * (1 - alpha / 2))))


def paired_bootstrap_p(diffs):
    """Two-sided p-value for H0: diff = 0 from bootstrap distribution of the paired difference."""
    d = diffs[~np.isnan(diffs)]
    if len(d) == 0:
        return np.nan
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(min(1.0, max(p, 1 / len(d))))


def mcnemar_exact(correct_a, correct_b):
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    table = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
    return float(mcnemar(table, exact=True).pvalue), int(table[0][1]), int(table[1][0])


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = ~np.isnan(p)
    p, y = p[ok], y[ok]
    if len(p) == 0:
        return np.nan
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean()
                     for i in range(bins) if (b == i).any()))
