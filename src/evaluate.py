"""Final evaluation: one results.json with every run's validation numbers and, for the
systems named in --final, test metrics with bootstrap intervals and paired tests.

A system is a run name, or several joined with '+' (their probabilities are averaged).
'prior' is the no-text baseline that ranks codes by how common they are in training.

    python evaluate.py --runs ~/cs441_final/runs --data ~/cs441_final/data \
        --pmc-dev dev.jsonl --pmc-test test.jsonl --out results.json \
        --final prior tfidf=tfidf_full_uni bert=final_x ens=tfidf_full_uni+final_x
"""
import argparse
import itertools
import json
import os

import numpy as np

import metrics as M
from data import load_jsonl, multi_hot

SETS = ("val", "mimic_test", "pmc_dev", "pmc_test")
BOOT = ("micro_f1", "recall_at_5", "map")


def mimic_labels(data_dir):
    import pandas as pd

    df = pd.read_parquet(os.path.join(data_dir, "mimic_icd10_top50.parquet"), columns=["split", "labels"])
    return {s: multi_hot(df[df.split == s]["labels"].tolist()) for s in ("train", "val", "test")}


def per_label(y, p, thr, labels):
    pred = (p >= thr).astype(np.float32)
    top5 = M.topk_mask(p, 5)
    rows = []
    for j, l in enumerate(labels):
        tp, fp, fn = float((y[:, j] * pred[:, j]).sum()), float(((1 - y[:, j]) * pred[:, j]).sum()), float((y[:, j] * (1 - pred[:, j])).sum())
        rows.append({"code": l["code"], "support": int(y[:, j].sum()), "tp": tp, "fp": fp, "fn": fn,
                     "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
                     "in_top5": float((y[:, j] * top5[:, j]).sum())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pmc-dev", required=True)
    ap.add_argument("--pmc-test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final", nargs="+", required=True, help="label=run[+run...] or 'prior'")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    labels = json.load(open(os.path.join(args.data, "labels.json")))
    ym = mimic_labels(args.data)
    Y = {"val": ym["val"], "mimic_test": ym["test"],
         "pmc_dev": load_jsonl(args.pmc_dev)[1], "pmc_test": load_jsonl(args.pmc_test)[1]}
    prior = ym["train"].mean(0)

    res = {"runs": {}, "final": {}, "tests": [], "per_label": {}, "sets": {}}
    for s in SETS:
        res["sets"][s] = {"n_notes": int(len(Y[s])), "labels_per_note": float(Y[s].sum(1).mean()),
                          "share_no_label": float((Y[s].sum(1) == 0).mean()),
                          "prevalence": Y[s].mean(0).tolist(), "recall_at_5_cap": M.recall_at_k_cap(Y[s], 5)}
    res["sets"]["train"] = {"n_notes": int(len(ym["train"])), "prevalence": prior.tolist()}

    for name in sorted(os.listdir(args.runs)):
        mp = os.path.join(args.runs, name, "metrics.json")
        if os.path.exists(mp):
            m = json.load(open(mp))
            res["runs"][name] = {k: m.get(k) for k in ("kind", "args", "n_train", "n_features", "grid", "history",
                                                       "best_epoch", "best_C", "threshold", "val", "mimic_test",
                                                       "pmc_dev", "pmc_test", "seconds", "chunks_per_note_train")}

    def probs(system, s):
        if system == "prior":
            return np.tile(prior, (len(Y[s]), 1)).astype(np.float32)
        ps = [np.load(os.path.join(args.runs, r, f"probs_{s}.npy")) for r in system.split("+")]
        return np.mean(ps, axis=0)

    P, thr = {}, {}
    for item in args.final:
        label, system = (item.split("=", 1) + [item])[:2] if "=" in item else (item, item)
        P[label] = {s: probs(system, s) for s in SETS}
        thr[label] = {"mimic_val": M.best_threshold(Y["val"], P[label]["val"])[0],
                      "pmc_dev": M.best_threshold(Y["pmc_dev"], P[label]["pmc_dev"])[0]}
        out = {"system": system, "thresholds": thr[label]}
        for s in ("val", "mimic_test", "pmc_dev", "pmc_test"):
            for proto in ("mimic_val", "pmc_dev"):
                if proto == "pmc_dev" and not s.startswith("pmc"):
                    continue
                t = thr[label][proto]
                summ = M.summary(Y[s], P[label][s], t)
                if s in ("mimic_test", "pmc_test"):
                    summ["ci"] = {m: M.bootstrap_ci(Y[s], P[label][s], t, m, n_boot=min(args.n_boot, 5000)) for m in BOOT}
                out[f"{s}@{proto}"] = summ
        res["final"][label] = out
        res["per_label"][label] = per_label(Y["pmc_test"], P[label]["pmc_test"], thr[label]["mimic_val"], labels)
        print(label, {k: round(out[k]["micro_f1"], 4) for k in out if "@" in k}, flush=True)

    for a, b in itertools.combinations(P, 2):
        for s in ("mimic_test", "pmc_test"):
            for proto in ("mimic_val", "pmc_dev"):
                if proto == "pmc_dev" and s != "pmc_test":
                    continue
                for m in BOOT:
                    if m != "micro_f1" and proto == "pmc_dev":
                        continue  # ranking metrics do not depend on the threshold
                    t = M.paired_bootstrap(Y[s], P[a][s], P[b][s], thr[a][proto], thr[b][proto], m, args.n_boot)
                    res["tests"].append(dict(a=a, b=b, set=s, threshold_from=proto, metric=m, **t))
    json.dump(res, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
