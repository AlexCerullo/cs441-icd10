"""Build the training / validation data from raw MIMIC-IV (runs on the secure cluster only).

Reads the raw PhysioNet files (hosp/diagnoses_icd.csv.gz, note/discharge.csv.gz,
hosp/d_icd_diagnoses.csv.gz), keeps admissions coded in ICD-10 that have a discharge
summary, finds the 50 most frequent ICD-10 diagnosis codes, and splits by patient.

Only aggregate statistics are printed or written to stats.json; note text never leaves
the cluster.

    python prepare_mimic.py --raw /path/to/raw --dicd /path/to/d_icd_diagnoses.csv.gz --out ~/cs441_final/data
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

TOP_K = 50
SEED = 441


def dotted(code: str) -> str:
    """MIMIC stores ICD-10-CM codes without the dot: E785 -> E78.5."""
    return code if len(code) <= 3 else code[:3] + "." + code[3:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="dir with hosp/diagnoses_icd.csv.gz and note/discharge.csv.gz")
    ap.add_argument("--dicd", required=True, help="d_icd_diagnoses.csv.gz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dx = pd.read_csv(os.path.join(args.raw, "hosp", "diagnoses_icd.csv.gz"), dtype={"icd_code": str})
    dx = dx[dx.icd_version == 10].copy()
    dx["icd_code"] = dx.icd_code.str.strip()
    print(f"ICD-10 diagnosis rows: {len(dx):,}; admissions: {dx.hadm_id.nunique():,}")

    notes = pd.read_csv(
        os.path.join(args.raw, "note", "discharge.csv.gz"),
        usecols=["note_id", "subject_id", "hadm_id", "note_seq", "text"],
    )
    print(f"discharge summaries: {len(notes):,}")
    # one summary per admission: keep the longest when an admission has several
    notes["n_char"] = notes.text.str.len()
    notes = notes.sort_values(["hadm_id", "n_char"], ascending=[True, False]).drop_duplicates("hadm_id")
    notes = notes[notes.hadm_id.isin(dx.hadm_id.unique())].reset_index(drop=True)
    print(f"admissions with ICD-10 codes and a discharge summary: {len(notes):,}")

    dx = dx[dx.hadm_id.isin(notes.hadm_id)]
    per_adm = dx.drop_duplicates(["hadm_id", "icd_code"])
    freq = per_adm.icd_code.value_counts()
    top = freq.head(TOP_K)
    code2idx = {c: i for i, c in enumerate(top.index)}

    names = pd.read_csv(args.dicd, dtype={"icd_code": str})
    names = names[names.icd_version == 10].set_index("icd_code").long_title.to_dict()

    lab = per_adm[per_adm.icd_code.isin(code2idx)].copy()
    lab["idx"] = lab.icd_code.map(code2idx)
    lab_lists = lab.groupby("hadm_id").idx.apply(lambda s: sorted(s.tolist()))
    notes["labels"] = notes.hadm_id.map(lab_lists).apply(lambda v: v if isinstance(v, list) else [])
    notes["n_codes_all"] = notes.hadm_id.map(per_adm.groupby("hadm_id").size()).fillna(0).astype(int)

    # split by patient so no patient appears in two splits
    rng = np.random.default_rng(SEED)
    subj = np.sort(notes.subject_id.unique())
    rng.shuffle(subj)
    n = len(subj)
    split_of = {}
    for i, s in enumerate(subj):
        split_of[s] = "train" if i < 0.8 * n else ("val" if i < 0.9 * n else "test")
    notes["split"] = notes.subject_id.map(split_of)

    out = notes[["hadm_id", "subject_id", "split", "text", "labels", "n_codes_all"]]
    out.to_parquet(os.path.join(args.out, "mimic_icd10_top50.parquet"), index=False)

    n_words = notes.text.str.split().str.len()
    n_lab = notes.labels.str.len()
    train = notes[notes.split == "train"]
    train_counts = np.zeros(TOP_K, dtype=int)
    for l in train.labels:
        train_counts[l] += 1
    labels = [
        {
            "idx": i,
            "code": dotted(c),
            "mimic_code": c,
            "description": names.get(c, ""),
            "n_admissions": int(top[c]),
            "n_train": int(train_counts[i]),
        }
        for c, i in code2idx.items()
    ]
    with open(os.path.join(args.out, "labels.json"), "w") as f:
        json.dump(labels, f, indent=1)

    stats = {
        "n_admissions": int(len(notes)),
        "n_patients": int(n),
        "split_sizes": notes.split.value_counts().to_dict(),
        "split_patients": notes.groupby("split").subject_id.nunique().to_dict(),
        "distinct_icd10_codes": int(freq.size),
        "top50_share_of_code_assignments": float(top.sum() / freq.sum()),
        "notes_with_zero_top50": int((n_lab == 0).sum()),
        "labels_per_note": {"mean": float(n_lab.mean()), "median": float(n_lab.median()),
                            "p90": float(n_lab.quantile(0.9)), "max": int(n_lab.max())},
        "share_notes_more_than_5_labels": float((n_lab > 5).mean()),
        "all_codes_per_note_mean": float(notes.n_codes_all.mean()),
        "words_per_note": {q: float(n_words.quantile(float(q))) for q in ["0.1", "0.5", "0.9", "0.99"]},
        "words_per_note_mean": float(n_words.mean()),
    }
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    for l in labels:
        print(f"{l['idx']:2d} {l['code']:9s} {l['n_admissions']:6d}  {l['description']}")


if __name__ == "__main__":
    main()
