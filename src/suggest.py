"""The application: read one clinical note and print the top-5 suggested ICD-10 codes,
each with its probability, its description and the passage of the note the model relied on.

    python suggest.py --run ~/cs441_final/runs/<run> --labels ~/cs441_final/data/labels.json note.txt
"""
import argparse
import json
import os
import sys

import numpy as np

from textprep import clean


def snippet(text, a, b, pad=30):
    a, b = max(0, a - pad), min(len(text), b + pad)
    return ("..." if a > 0 else "") + text[a:b].strip() + ("..." if b < len(text) else "")


def suggest_bert(run, text, k):
    import torch

    from predict import load_bert
    from train_bert import CACHE_CHUNKS, Batcher

    model, tok, a = load_bert(run)
    enc = tok(text, add_special_tokens=False, truncation=True, max_length=CACHE_CHUNKS * 510,
              return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"], dtype=np.int32)
    offs = enc["offset_mapping"]
    bat = Batcher([ids], tok, a["max_chunks"])
    ids_t, mask, owner, pos = (t.to("cuda") for t in bat.collate([0]))
    n_tok = len(bat.toks[0])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        if a["agg"] == "laat":
            z, att, _ = model(ids_t, mask, owner, pos, 1, return_attention=True)
        else:
            z, att = model(ids_t, mask, owner, pos, 1), None
    p = torch.sigmoid(z.float())[0].cpu().numpy()
    top = np.argsort(-p)[:k]
    ev = {}
    if att is not None and n_tok:
        L = ids_t.shape[1]
        tok_pos = np.arange(n_tok)
        flat = (tok_pos // bat.body) * L + 1 + tok_pos % bat.body  # where each note token sits in the padded layout
        att = att[0].float().cpu().numpy()[flat]  # (tokens, labels)
        w = min(16, n_tok)
        for j in top:
            s = np.convolve(att[:, j], np.ones(w), mode="valid")  # most-attended 16-token window
            i = int(np.argmax(s))
            ev[int(j)] = snippet(text, offs[i][0], offs[min(i + w, n_tok) - 1][1])
    return p, top, ev


def suggest_tfidf(run, text, k):
    import joblib

    m = joblib.load(os.path.join(run, "model.joblib"))
    x = m["vectorizer"].transform([text])
    p = 1.0 / (1.0 + np.exp(-(x @ m["W"].T + m["b"])))[0]
    top = np.argsort(-p)[:k]
    names = m["vectorizer"].get_feature_names_out()
    ev = {}
    xi = x.tocoo()
    for j in top:
        contrib = xi.data * m["W"][j, xi.col]
        best = xi.col[np.argsort(-contrib)[:4]]
        ev[int(j)] = "top terms: " + ", ".join(names[b] for b in best)
    return p, top, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("note", help="text file with one clinical note ('-' for stdin)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    raw = sys.stdin.read() if args.note == "-" else open(args.note, encoding="utf-8").read()
    text = clean(raw)
    labels = json.load(open(args.labels))
    kind = json.load(open(os.path.join(args.run, "metrics.json")))["kind"]
    p, top, ev = (suggest_tfidf if kind == "tfidf" else suggest_bert)(args.run, text, args.k)
    rows = [{"rank": r + 1, "code": labels[j]["code"], "probability": float(p[j]),
             "description": labels[j]["description"], "evidence": ev.get(int(j), "")}
            for r, j in enumerate(top)]
    if args.json:
        print(json.dumps(rows, indent=1))
        return
    print(f"Top {args.k} suggested ICD-10 codes")
    for r in rows:
        print(f"{r['rank']:2d}. {r['code']:8s} {r['probability']:.2f}  {r['description']}")
        if r["evidence"]:
            print(f"      \"{r['evidence']}\"")


if __name__ == "__main__":
    main()
