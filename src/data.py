"""Loading the MIMIC splits (parquet, cluster only) and the case-report sets (JSONL)."""
import json
import os

import numpy as np

from textprep import view as apply_view

N_LABELS = 50


def multi_hot(label_lists, n=N_LABELS):
    y = np.zeros((len(label_lists), n), dtype=np.float32)
    for i, l in enumerate(label_lists):
        if len(l):
            y[i, list(l)] = 1.0
    return y


def load_mimic(data_dir, split, view="full", limit=None, seed=0):
    import pandas as pd

    df = pd.read_parquet(os.path.join(data_dir, "mimic_icd10_top50.parquet"))
    df = df[df.split == split]
    if limit and limit < len(df):
        df = df.sample(n=limit, random_state=seed)
    texts = [apply_view(t, view) for t in df.text]
    return texts, multi_hot(df["labels"].tolist()), df.hadm_id.astype(str).tolist()


def load_jsonl(path, view="full"):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    texts = [apply_view(r["text"], view) for r in rows]
    return texts, multi_hot([r["labels"] for r in rows]), [str(r["id"]) for r in rows]


def load_labels(data_dir):
    return json.load(open(os.path.join(data_dir, "labels.json")))
