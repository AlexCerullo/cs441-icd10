"""Combine the two annotation passes.

    python merge.py agree      # agreement statistics + annot/disagreements.jsonl
    python merge.py finalize   # agreed labels + annot/adjudication.jsonl -> data/pmc_dev.jsonl, data/pmc_test.jsonl
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
LABELS = json.load(open(os.path.join(DATA, "labels.json")))
IDX = {l["code"]: l["idx"] for l in LABELS}


def load_pass(p):
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "annot", p, "out", "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            bad = [c["code"] for c in r["codes"] if c["code"] not in IDX]
            if bad:
                print(f"  {p} {r['id']}: unknown codes dropped {bad}")
            if r["id"] in out:
                print(f"  {p} {r['id']}: duplicate, keeping the first")
                continue
            r["codes"] = [c for c in r["codes"] if c["code"] in IDX]
            out[r["id"]] = r
    return out


def matrix(ann, ids):
    y = np.zeros((len(ids), len(LABELS)), dtype=int)
    for i, pid in enumerate(ids):
        for c in ann[pid]["codes"]:
            y[i, IDX[c["code"]]] = 1
    return y


def kappa(a, b):
    a, b = a.ravel(), b.ravel()
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe)


def agree():
    sel = [json.loads(l) for l in open(os.path.join(HERE, "selected.jsonl"), encoding="utf-8")]
    ids = [s["pmcid"] for s in sel]
    p1, p2 = load_pass("pass1"), load_pass("pass2")
    for name, p in (("pass1", p1), ("pass2", p2)):
        missing = [i for i in ids if i not in p]
        extra = [i for i in p if i not in set(ids)]
        print(f"{name}: {len(p)} reports, missing {len(missing)} {missing[:5]}, unexpected {len(extra)} {extra[:5]}")
    ids = [i for i in ids if i in p1 and i in p2]
    a, b = matrix(p1, ids), matrix(p2, ids)
    both, only1, only2 = int((a & b).sum()), int((a & ~b & 1).sum()), int((~a & b & 1).sum())
    stats = {
        "n_reports": len(ids), "n_cells": int(a.size),
        "codes_pass1": int(a.sum()), "codes_pass2": int(b.sum()),
        "both": both, "only_pass1": only1, "only_pass2": only2,
        "cohen_kappa": float(kappa(a, b)),
        "positive_agreement": 2 * both / max(a.sum() + b.sum(), 1),
        "cell_agreement": float((a == b).mean()),
        "reports_identical": float((a == b).all(1).mean()),
        "mean_jaccard": float(np.mean([(x & y).sum() / max((x | y).sum(), 1) if (x | y).sum() else 1.0
                                       for x, y in zip(a, b)])),
    }
    per_code = []
    for l in LABELS:
        j = l["idx"]
        n1, n2, nb = int(a[:, j].sum()), int(b[:, j].sum()), int((a[:, j] & b[:, j]).sum())
        per_code.append({"code": l["code"], "pass1": n1, "pass2": n2, "both": nb})
    stats["per_code"] = per_code
    json.dump(stats, open(os.path.join(HERE, "annot", "agreement.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "per_code"}, indent=1))
    n = 0
    with open(os.path.join(HERE, "annot", "disagreements.jsonl"), "w", encoding="utf-8") as f:
        for i, pid in enumerate(ids):
            for j in np.nonzero(a[i] != b[i])[0]:
                code = LABELS[j]["code"]
                src, by = (p1, "pass1") if a[i, j] else (p2, "pass2")
                ev = next(c.get("evidence", "") for c in src[pid]["codes"] if c["code"] == code)
                f.write(json.dumps({"id": pid, "code": code, "assigned_by": by, "evidence": ev,
                                    "comment_pass1": p1[pid].get("comment", ""),
                                    "comment_pass2": p2[pid].get("comment", ""),
                                    "codes_pass1": [c["code"] for c in p1[pid]["codes"]],
                                    "codes_pass2": [c["code"] for c in p2[pid]["codes"]]}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} disagreements in {len(set(json.loads(l)['id'] for l in open(os.path.join(HERE, 'annot', 'disagreements.jsonl'), encoding='utf-8')))} reports")


def finalize():
    sel = [json.loads(l) for l in open(os.path.join(HERE, "selected.jsonl"), encoding="utf-8")]
    p1, p2 = load_pass("pass1"), load_pass("pass2")
    adj = {}
    for line in open(os.path.join(HERE, "annot", "adjudication.jsonl"), encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            adj[(r["id"], r["code"])] = r
    out = {"dev": [], "test": []}
    unresolved, evid = 0, []
    for s in sel:
        pid = s["pmcid"]
        c1 = {c["code"]: c for c in p1[pid]["codes"]}
        c2 = {c["code"]: c for c in p2[pid]["codes"]}
        codes = sorted(set(c1) & set(c2), key=lambda c: IDX[c])
        for c in sorted(set(c1) ^ set(c2)):
            d = adj.get((pid, c))
            if d is None:
                unresolved += 1
            elif d["keep"]:
                codes.append(c)
        for (apid, c), d in adj.items():  # codes both passes missed, added at adjudication
            if apid == pid and d["keep"] and c not in codes:
                codes.append(c)
        codes = sorted(set(codes), key=lambda c: IDX[c])
        for c in codes:
            ev = (c1.get(c) or c2.get(c) or {}).get("evidence") or adj.get((pid, c), {}).get("evidence", "")
            evid.append({"id": pid, "code": c, "evidence": ev})
        out[s["split"]].append({"id": pid, "text": s["text"], "labels": [IDX[c] for c in codes], "codes": codes,
                                "title": s["title"], "journal": s["journal"], "year": s["year"],
                                "license": s["license"], "query": s["query"],
                                "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pid}/"})
    if unresolved:
        print(f"{unresolved} disagreements have no adjudication yet; they were left out (treated as not assigned)")
    for split, rows in out.items():
        with open(os.path.join(DATA, f"pmc_{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = [len(r["labels"]) for r in rows]
        print(f"{split}: {len(rows)} reports, {sum(n)} codes, {np.mean(n):.2f} per report, "
              f"{sum(x == 0 for x in n)} with none, {len(set(c for r in rows for c in r['codes']))} distinct codes")
    with open(os.path.join(DATA, "pmc_label_evidence.jsonl"), "w", encoding="utf-8") as f:
        for e in evid:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    {"agree": agree, "finalize": finalize}[sys.argv[1]]()
