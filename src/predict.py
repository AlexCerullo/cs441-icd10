"""Score JSONL sets (the case reports) with a trained run and store the probabilities.

    python predict.py --run ~/cs441_final/runs/tfidf_full_uni --sets pmc_dev=dev.jsonl pmc_test=test.jsonl
"""
import argparse
import json
import os

import numpy as np

import metrics as M
from data import N_LABELS, load_jsonl


def score_tfidf(run, texts):
    import joblib

    from train_tfidf import predict

    m = joblib.load(os.path.join(run, "model.joblib"))
    return predict(m["vectorizer"].transform(texts), m["W"], m["b"])


def load_bert(run, device="cuda"):
    import torch

    from train_bert import ChunkClassifier, load_tokenizer

    a = json.load(open(os.path.join(run, "metrics.json")))["args"]
    tok = load_tokenizer(a["encoder"], a["cased"])
    model = ChunkClassifier(a["encoder"], N_LABELS, a["agg"])
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location="cpu"))
    return model.to(device).eval(), tok, a


def score_bert(run, texts, device="cuda"):
    from train_bert import CACHE_CHUNKS, Batcher, predict, tokenize

    model, tok, a = load_bert(run, device)
    return predict(model, Batcher(tokenize(tok, texts, CACHE_CHUNKS * 510), tok, a["max_chunks"]), device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    args = ap.parse_args()
    mpath = os.path.join(args.run, "metrics.json")
    meta = json.load(open(mpath))
    for item in args.sets:
        name, path = item.split("=", 1)
        texts, y, _ = load_jsonl(path, "full")
        p = score_tfidf(args.run, texts) if meta["kind"] == "tfidf" else score_bert(args.run, texts)
        np.save(os.path.join(args.run, f"probs_{name}.npy"), p)
        meta[name] = M.summary(y, p, meta["threshold"])
        print(os.path.basename(args.run), name, json.dumps({k: round(v, 4) for k, v in meta[name].items()
                                                              if k in ("micro_f1", "recall_at_5", "map")}))
    json.dump(meta, open(mpath, "w"), indent=1)


if __name__ == "__main__":
    main()
