"""Baseline: TF-IDF features, one logistic regression per code.

    python train_tfidf.py --data ~/cs441_final/data --out ~/cs441_final/runs/tfidf_full_bi \
        --view full --ngram 2 --C 1 4 16 64
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import metrics as M
from data import load_jsonl, load_mimic


def fit_one(X, y, C):
    if y.sum() == 0:
        return np.zeros(X.shape[1], dtype=np.float32), -10.0
    clf = LogisticRegression(C=C, solver="liblinear", max_iter=200)
    clf.fit(X, y)
    return clf.coef_[0].astype(np.float32), float(clf.intercept_[0])


def predict(X, W, b):
    z = X @ W.T + b
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="full", choices=["full", "narrative"])
    ap.add_argument("--ngram", type=int, default=2)
    ap.add_argument("--C", type=float, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--max-features", type=int, default=2_000_000)
    ap.add_argument("--train-size", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--extra", nargs="*", default=[], help="name=path.jsonl sets to score with the chosen model")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    tr_x, tr_y, _ = load_mimic(args.data, "train", args.view, args.train_size)
    va_x, va_y, _ = load_mimic(args.data, "val", args.view)
    print(f"train {len(tr_x):,} val {len(va_x):,}  load {time.time() - t0:.0f}s", flush=True)

    vec = TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, args.ngram),
                          min_df=args.min_df, max_features=args.max_features, sublinear_tf=True,
                          dtype=np.float32)
    Xtr = vec.fit_transform(tr_x)
    Xva = vec.transform(va_x)
    print(f"features {Xtr.shape[1]:,}  vectorise {time.time() - t0:.0f}s", flush=True)

    grid, best = [], None
    for C in args.C:
        res = Parallel(n_jobs=args.jobs)(delayed(fit_one)(Xtr, tr_y[:, j], C) for j in range(tr_y.shape[1]))
        W = np.stack([r[0] for r in res])
        b = np.array([r[1] for r in res], dtype=np.float32)
        p = predict(Xva, W, b)
        thr, f1 = M.best_threshold(va_y, p)
        s = M.summary(va_y, p, thr)
        s["C"] = C
        grid.append(s)
        print(f"C={C:<6} val micro-F1 {f1:.4f} @thr {thr:.2f}  R@5 {s['recall_at_5']:.4f}  mAP {s['map']:.4f}"
              f"  [{time.time() - t0:.0f}s]", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, C, thr, W, b, p)

    f1, C, thr, W, b, p_val = best
    np.save(os.path.join(args.out, "probs_val.npy"), p_val)
    joblib.dump({"vectorizer": vec, "W": W, "b": b, "view": args.view}, os.path.join(args.out, "model.joblib"))

    te_x, te_y, _ = load_mimic(args.data, "test", args.view)
    p_te = predict(vec.transform(te_x), W, b)
    np.save(os.path.join(args.out, "probs_mimic_test.npy"), p_te)
    out = {"kind": "tfidf", "args": vars(args), "n_train": len(tr_x), "n_features": int(Xtr.shape[1]),
           "grid": grid, "best_C": C, "threshold": thr, "val": M.summary(va_y, p_val, thr),
           "mimic_test": M.summary(te_y, p_te, thr), "seconds": time.time() - t0}
    for item in args.extra:
        name, path = item.split("=", 1)
        x, y, _ = load_jsonl(path, "full")
        pe = predict(vec.transform(x), W, b)
        np.save(os.path.join(args.out, f"probs_{name}.npy"), pe)
        out[name] = M.summary(y, pe, thr)
    json.dump(out, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("best_C", "threshold", "val", "mimic_test")}, indent=1))


if __name__ == "__main__":
    main()
