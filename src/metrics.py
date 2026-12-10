"""Multi-label metrics and paired bootstrap tests. y: (n, L) 0/1 array, p: (n, L) scores."""
import numpy as np


def prf_micro(y, pred):
    tp = float((y * pred).sum())
    fp = float(((1 - y) * pred).sum())
    fn = float((y * (1 - pred)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return prec, rec, f1


def micro_f1(y, p, thr=0.5):
    return prf_micro(y, (p >= thr).astype(np.float32))[2]


def macro_f1(y, p, thr=0.5, min_support=1):
    """Mean F1 over the codes that occur at least min_support times in y."""
    pred = (p >= thr).astype(np.float32)
    tp = (y * pred).sum(0)
    fp = ((1 - y) * pred).sum(0)
    fn = (y * (1 - pred)).sum(0)
    keep = y.sum(0) >= min_support
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)
    return float(f1[keep].mean()) if keep.any() else 0.0


def topk_mask(p, k):
    idx = np.argpartition(-p, kth=min(k, p.shape[1] - 1) - 1, axis=1)[:, :k]
    m = np.zeros_like(p, dtype=np.float32)
    np.put_along_axis(m, idx, 1.0, axis=1)
    return m


def recall_at_k(y, p, k=5):
    """Share of all true codes that land in the top-k suggestions (pooled over notes)."""
    return float((y * topk_mask(p, k)).sum() / max(y.sum(), 1))


def recall_at_k_cap(y, k=5):
    """Best possible recall@k: a note with more than k true codes cannot have them all in the top k."""
    return float(np.minimum(y.sum(1), k).sum() / max(y.sum(), 1))


def precision_at_k(y, p, k=5):
    return float((y * topk_mask(p, k)).sum() / (k * len(y)))


def all_in_topk(y, p, k=5):
    """Share of notes (with at least one true code) whose true codes are all inside the top k."""
    has = y.sum(1) > 0
    hit = (y * topk_mask(p, k)).sum(1) == y.sum(1)
    return float(hit[has].mean()) if has.any() else 0.0


def mean_average_precision(y, p):
    """Mean over notes with at least one true code of the average precision of the ranking."""
    order = np.argsort(-p, axis=1)
    ys = np.take_along_axis(y, order, axis=1)
    cum = np.cumsum(ys, axis=1)
    prec = cum / np.arange(1, y.shape[1] + 1)
    n_pos = ys.sum(1)
    has = n_pos > 0
    ap = (prec * ys).sum(1)[has] / n_pos[has]
    return float(ap.mean()) if has.any() else 0.0


def best_threshold(y, p, grid=None):
    """Single global threshold that maximises micro-F1."""
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    f = [micro_f1(y, p, t) for t in grid]
    i = int(np.argmax(f))
    return float(grid[i]), float(f[i])


def summary(y, p, thr):
    prec, rec, f1 = prf_micro(y, (p >= thr).astype(np.float32))
    return {
        "micro_f1": f1, "micro_precision": prec, "micro_recall": rec,
        "macro_f1": macro_f1(y, p, thr),
        "recall_at_5": recall_at_k(y, p, 5), "recall_at_5_cap": recall_at_k_cap(y, 5),
        "recall_at_10": recall_at_k(y, p, 10),
        "precision_at_5": precision_at_k(y, p, 5),
        "all_true_in_top5": all_in_topk(y, p, 5),
        "map": mean_average_precision(y, p),
        "threshold": thr, "n_notes": int(len(y)), "n_true_codes": int(y.sum()),
    }


def doc_stats(y, p, thr):
    """Per-note counts from which every bootstrap replicate can be computed cheaply."""
    pred = (p >= thr).astype(np.float32)
    order = np.argsort(-p, axis=1)
    ys = np.take_along_axis(y, order, axis=1)
    n_pos = ys.sum(1)
    prec = np.cumsum(ys, axis=1) / np.arange(1, y.shape[1] + 1)
    ap = np.where(n_pos > 0, (prec * ys).sum(1) / np.maximum(n_pos, 1), np.nan)
    return {"tp": (y * pred).sum(1), "fp": ((1 - y) * pred).sum(1), "fn": (y * (1 - pred)).sum(1),
            "hit5": (y * topk_mask(p, 5)).sum(1), "n_true": y.sum(1), "ap": ap}


def _metric(st, idx, metric):
    """Metric of resampled notes; idx is (replicates, n) or (n,)."""
    if metric == "micro_f1":
        tp, fp, fn = st["tp"][idx].sum(-1), st["fp"][idx].sum(-1), st["fn"][idx].sum(-1)
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)
    if metric == "recall_at_5":
        return st["hit5"][idx].sum(-1) / np.maximum(st["n_true"][idx].sum(-1), 1e-9)
    if metric == "map":
        return np.nanmean(st["ap"][idx], axis=-1)
    raise ValueError(metric)


def _resamples(n, n_boot, seed, block=200):
    rng = np.random.default_rng(seed)
    for b in range(0, n_boot, block):
        yield rng.integers(0, n, (min(block, n_boot - b), n))


def bootstrap_ci(y, p, thr, metric="micro_f1", n_boot=5000, seed=0):
    """95% interval of a metric from resampling notes with replacement."""
    st = doc_stats(y, p, thr)
    vals = np.concatenate([_metric(st, idx, metric) for idx in _resamples(len(y), n_boot, seed)])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap(y, pa, pb, thr_a, thr_b, metric="micro_f1", n_boot=10000, seed=0):
    """Paired bootstrap of metric(A) - metric(B): the same resampled notes score both systems.

    Returns the observed difference, its 95% interval and a two-sided p-value (twice the
    share of replicates in which the difference has the opposite sign or is zero).
    """
    sa, sb = doc_stats(y, pa, thr_a), doc_stats(y, pb, thr_b)
    full = np.arange(len(y))
    obs = float(_metric(sa, full, metric) - _metric(sb, full, metric))
    d = np.concatenate([_metric(sa, idx, metric) - _metric(sb, idx, metric)
                        for idx in _resamples(len(y), n_boot, seed)])
    pval = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": obs, "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)),
            "p_value": float(min(pval, 1.0))}
