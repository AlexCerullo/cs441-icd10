# ICD-10 code suggester for clinical notes (CS 441 final project)

Reads the text of a clinical note and suggests the ICD-10 diagnosis codes to bill, as a ranked
top-5 list over the 50 most common codes. Trained on MIMIC-IV discharge summaries, evaluated on
a test set I built from open-access case reports in PubMed Central.

## Layout

| Path | What it is |
| --- | --- |
| `src/prepare_mimic.py` | raw MIMIC-IV -> notes with top-50 ICD-10 labels, split by patient |
| `src/textprep.py` | text cleaning and the MIMIC section filter ("full" / "narrative" views) |
| `src/train_tfidf.py` | baseline: TF-IDF + one logistic regression per code |
| `src/train_bert.py` | BERT on 512-token chunks with three ways to combine chunks |
| `src/predict.py` | score the case-report sets with a trained run |
| `src/evaluate.py` | test metrics, bootstrap intervals, paired bootstrap tests |
| `src/suggest.py` | the application: note in, top-5 codes with evidence out |
| `src/metrics.py`, `src/data.py` | metrics and data loading |
| `pmc/collect.py`, `pmc/queries.json` | search PMC, download, keep the case description |
| `pmc/select.py` | pick 200 reports, dev/test split, annotation batches |
| `pmc/annotation_guidelines.md` | the labelling rules, written before labelling |
| `pmc/merge.py` | agreement between the two passes, final labels |
| `data/pmc_dev.jsonl`, `data/pmc_test.jsonl` | the evaluation data (text, codes, source, licence) |
| `data/labels.json` | the 50 codes |
| `results/` | `results.json`, figures and tables |
| `slurm/` | job scripts for the cluster |

## Data

- **Training and validation**: MIMIC-IV v2.2 discharge summaries with the hospital's ICD-10
  codes. MIMIC is credentialed-access data (PhysioNet), so it is **not** in this repository
  and neither are the trained weights; `src/prepare_mimic.py` rebuilds the dataset from the
  raw PhysioNet files.
- **Evaluation**: `data/pmc_dev.jsonl` (44 reports) and `data/pmc_test.jsonl` (156 reports):
  case descriptions from open-access, Creative-Commons-licensed case reports in PubMed
  Central, labelled for this project. Every row carries its PMC id, URL, journal, year and
  licence.

## Reproduce

```bash
# on a machine with MIMIC-IV
python src/prepare_mimic.py --raw <mimic raw dir> --dicd <d_icd_diagnoses.csv.gz> --out <data dir>
python src/train_tfidf.py --data <data dir> --out runs/tfidf_full_uni --view full --ngram 1
python src/train_bert.py --data <data dir> --encoder <encoder dir> --out runs/bert --agg laat --max-chunks 8
python src/predict.py --run runs/bert --sets pmc_dev=data/pmc_dev.jsonl pmc_test=data/pmc_test.jsonl
python src/evaluate.py --runs runs --data <data dir> --pmc-dev data/pmc_dev.jsonl --pmc-test data/pmc_test.jsonl \
    --out results/results.json --final prior tfidf=tfidf_full_uni bert=bert

# the application
python src/suggest.py --run runs/bert --labels data/labels.json note.txt

# rebuild the evaluation set from PubMed Central
python pmc/collect.py && python pmc/select.py --n 200 --batches 4
```
