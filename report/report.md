# CS 441 Final Project: ICD-10 Code Suggester for Clinical Notes

| Group Member Names | NetIDs |
| --- | --- |
| Alex Cerullo | cerullo3 |

## Problem Description

**Motivation.** After a hospital visit, a medical coder reads the clinical note and assigns the ICD-10 diagnosis codes that go on the bill. There are about 70,000 codes and coders look them up by hand, so the work is slow, and a missed or wrong code means a denied claim or lost revenue. My model reads the note and suggests the codes, so the coder reviews a short list instead of starting from scratch.

**Use case.** The user is a medical coder at a hospital or clinic, each time they open a chart to code a visit. The app shows the five most likely codes, each with the passage of the note that supports it, and the coder accepts or rejects them. A person still checks every claim, so a few wrong suggestions cost little. What matters most is that the true codes are near the top of the list.

**Formalize the machine learning problem.** The input is the text of one clinical note (usually 500 to 2,500 words). The output is a probability for each of the 50 most common ICD-10 diagnosis codes. A note can have none, one or several of them, so this is multi-label text classification. The app ranks the codes by probability and shows the top 5. I score models with micro-averaged F1 over all (note, code) decisions and with recall@5, the share of true codes that land in the top 5.

## ML Approach

**Approach design.**

*Baseline: TF-IDF + logistic regression.* (1) Lower-cased word TF-IDF features (sublinear term frequency, words that occur in at least 5 notes) with one L2-regularized logistic regression per code. (2) It is the standard strong baseline for document classification, trains in minutes, and shows how far word counts get without word order or context. (3) Trained on all 97,797 training notes with liblinear. (4) I tested unigrams vs. unigrams + bigrams, C in {1, 4, 16, 64}, and the full note vs. only its narrative sections (16 settings). The best on validation was unigrams + bigrams with C = 16 on the full note (1.3 million features).

*Proposed approach: BERT over chunks with label-wise attention.* (1) The note is cut into up to 8 chunks of 512 tokens and a pretrained BERT-style encoder encodes each chunk. A label-wise attention layer then gives each code its own attention weights over all tokens of all chunks, which produces one vector and one score per code. (2) A discharge summary has about 3,300 tokens, far over BERT's 512 limit, and a code usually depends on a few words somewhere in the note. Per-code attention lets the model find those words wherever they are, and BERT reads them in context, so "no evidence of pneumonia" is not read as pneumonia. (3) Fine-tuned end to end with binary cross-entropy and AdamW for 3 epochs: 8 notes per batch, learning rate 5e-5 with linear warm-up (6% of steps) and linear decay, gradient clipping at 1.0, mixed precision, on one A100 GPU. I keep the epoch with the best validation micro-F1. (4) I tested how the chunk outputs are combined (label attention vs. the max or the mean of per-chunk scores), the number of chunks (1, 2, 4, 8), the pretrained encoder (BERT-base, Bio_ClinicalBERT, RoBERTa-PM-M3), the learning rate of the new layers (1x or 10x the encoder's) and the training text (full note vs. narrative sections). The final model uses RoBERTa-PM-M3, label attention, 8 chunks and the 10x learning rate.

*Reference systems.* Two more systems put the numbers in context: a no-text ranking that orders the 50 codes by how often they occur in training, which is the floor a model has to beat, and an ensemble that averages the TF-IDF and BERT probabilities.

**Approach innovation.**

1. **Label-wise attention across chunks.** The usual way to run BERT on a long note is to score each chunk and take the max or the mean, so each chunk decides alone. I pool at the token level instead: each code attends over all 4,080 tokens at once, so evidence in different chunks adds up. The layer comes from LAAT (Vu et al., 2020) and was used with chunked RoBERTa in PLM-ICD (Huang et al., 2022). What I did was compare it against max and mean pooling with the same encoder and data, and test whether the gain holds on text from a different source. It beats them by 0.03 and 0.07 micro-F1 on validation and by more on case reports (Table 3).
2. **The attention doubles as the explanation.** The app (`src/suggest.py`, a command-line tool: note in, top 5 codes out) shows for each suggested code the 16-token window of the note that got the most attention for that code, mapped back to the original text. The coder sees why a code was suggested, and the model needed no evidence labels to learn this. Table 1 is the output for one test report.
3. **An encoder that has seen both kinds of text.** I train on hospital notes and test on journal case reports. RoBERTa-PM-M3 was pretrained on PubMed abstracts, PMC articles and MIMIC-III notes, while Bio_ClinicalBERT saw mostly MIMIC notes and BERT-base saw neither. The choice changes little on MIMIC and a lot on case reports (Table 3).
4. **Training text curated to look like the test text.** MIMIC notes have sections a case report never has: medication lists, discharge instructions, and a "Discharge Diagnosis" list that nearly spells out the codes. I wrote a parser for the 17 section headers and trained variants on the narrative sections only (history, exam, results, hospital course), to test whether a model that can't lean on the diagnosis list transfers better.

| Rank | Code | Prob. | Description | Evidence shown by the app |
| --- | --- | --- | --- | --- |
| 1 | K21.9 | 0.95 | Gastro-esophageal reflux disease | "...hypertension, gastroesophageal reflux disease, and depression presented with..." |
| 2 | I10 | 0.92 | Essential hypertension | "A 62-year-old woman with type 2 diabetes mellitus, hypertension, ..." |
| 3 | F32.9 | 0.83 | Major depressive disorder | "...reflux disease, and depression presented with 4 days of nausea..." |
| 4 | N17.9 | 0.58 | Acute kidney failure | "...blood urea nitrogen 22 mg/dL, and creatinine 1.3 mg/dL..." |
| 5 | Z79.4 | 0.42 | Long-term use of insulin | "...medications were atorvastatin, metformin, sucralfate, pioglitazone, ..." |

*Table 1. App output for a test case report (PMC5011300; true codes I10, K21.9, F32.9, Z79.4), with the evidence quotes shortened. All four true codes are in the top 5. N17.9 is wrong, and its evidence line (a creatinine value, no diagnosis) lets the coder reject it at a glance.*

## Data

**Data design.**

*Sources.* Training and validation data come from MIMIC-IV v2.2 (PhysioNet, credentialed access): de-identified discharge summaries from Beth Israel Deaconess Medical Center with the ICD codes the hospital billed. MIMIC is a dataset built for machine learning, so the final evaluation uses data I collected and labeled for this project: 200 case reports from PubMed Central.

*Collection.* From MIMIC I kept the 122,288 admissions that were coded in ICD-10 and have a discharge summary (65,665 patients) and took the 50 most frequent diagnosis codes, which cover 35% of all code assignments (hypertension, type 2 diabetes, acute kidney failure, pneumonia, long-term anticoagulant use and so on). For the case reports I searched PubMed Central for open-access, Creative Commons articles from 2012 to 2026 with "case report" in the title, with one query per target condition (44 queries such as "history of atrial fibrillation", 68,576 hits). For each query I sampled hits at random, downloaded the article XML and kept only the case-description section of reports about a single adult patient with 250 to 1,400 words. Of 572 articles screened, 396 were usable, and I took 200 of them round-robin over the queries so that no condition dominates. They come from 75 journals.

*Curation.* Case reports have no billing codes, so every report was labeled with the 50 codes: written guidelines, two independent labeling passes, then adjudication (details below). This gave 494 code assignments, and 47 of the 50 codes occur in the test set.

*Organization.* Table 2 lists the sets. MIMIC is split 80/10/10 by patient, so no patient is in two sets. Every fourth case report of each query goes to a small development set, used only to check how thresholds transfer, and the other 156 are the final test set.

| Set | Source | Notes | Codes per note | Used for |
| --- | --- | --- | --- | --- |
| Training | MIMIC-IV | 97,797 | 5.06 | Training |
| Validation | MIMIC-IV | 12,127 | 5.05 | All model selection |
| MIMIC test | MIMIC-IV, held-out patients | 12,364 | 4.99 | In-domain test |
| Case-report development | PubMed Central | 44 | 2.30 | Checking threshold transfer |
| Case-report test | PubMed Central | 156 | 2.52 | Final test |

*Table 2. The datasets.*

**Data innovation/effort.**

- **A collection pipeline.** `pmc/collect.py` queries the NCBI E-utilities API, samples hits, parses each article's JATS XML, finds the case-description section by its heading (journals use "Case presentation", "Case report", or CARE headings like "Patient information"), strips figures, tables and citation markers, and applies the filters. Every report keeps its PMC ID, journal, year and license.
- **Written labeling rules.** `pmc/annotation_guidelines.md` has six general rules (only conditions stated as fact, nothing suspected, ruled out or from family history, no diagnosis from a lab value alone) and one rule per code that follows ICD-10-CM conventions. For example, hypertension with chronic kidney disease is I12.9 and not I10, and aspirin alone is not long-term antiplatelet use.
- **Two independent annotators and measured agreement.** Two language models (Claude Opus and Claude Sonnet) each labeled all 200 reports in a different random order. They saw only the guidelines, the code list and the case text, and had to quote the supporting phrase for every code. They agreed on 476 code assignments and disagreed on 34. Cohen's kappa is 0.96 over the 10,000 report-code decisions, and 85% of reports got identical code sets.
- **Adjudication and audit.** A third pass settled each disagreement against the guidelines with a written reason (16 of the 34 were kept), and six unclear rules were clarified. A keyword audit of the 337 places where a diagnosis word appears without the matching code found 2 missed codes. All labeling was finished before any model was scored on the reports.
- **MIMIC preparation.** I rebuilt the ICD-10 subset from the raw PhysioNet tables, split it by patient, and wrote the section parser used for the narrative-only training text.

## Experiments & Analysis

**Experiments.**

*Metrics and setup.* Each model outputs 50 probabilities per note. I report micro-F1 at one global threshold, recall@5, and mean average precision (mAP), which scores the whole ranking without a threshold. The threshold is the one with the best micro-F1 on MIMIC validation (0.40 for BERT, 0.21 for TF-IDF). All model selection uses MIMIC validation, and no choice was made on either test set. Intervals are 95% bootstrap intervals over notes (5,000 resamples). Two systems are compared with a paired bootstrap (10,000 resamples of the same notes for both).

*Validation: design choices.* The 16 TF-IDF settings score between 0.563 and 0.640 micro-F1 on validation. For BERT, each row of Table 3 changes one thing from the reference model in the first row, and all rows but the last were trained on the same 20,000 notes (about half an hour each on one A100). Figure 1 plots the validation column.

| Model | MIMIC validation micro-F1 | Case-report dev micro-F1 |
| --- | --- | --- |
| Reference: Bio_ClinicalBERT, label attention, 8 chunks, new-layer LR x10, full note | 0.707 | 0.703 |
| Max of chunk scores | 0.675 | 0.634 |
| Mean of chunk scores | 0.637 | 0.458 |
| 4 chunks | 0.642 | 0.681 |
| 2 chunks | 0.608 | 0.635 |
| 1 chunk | 0.546 | 0.599 |
| New-layer LR x1 | 0.659 | 0.640 |
| Narrative sections only | 0.674 | 0.624 |
| BERT-base encoder | 0.682 | 0.606 |
| RoBERTa-PM-M3 encoder (3 seeds) | 0.722 to 0.724 | 0.748 to 0.785 |
| **Final model: RoBERTa-PM-M3, all 97,797 notes** | **0.735** | 0.761 |

*Table 3. BERT design choices, one change at a time.*

![Figure 1|72%](../results/fig_ablations.png)

*Figure 1. The design choices of Table 3 on MIMIC validation.*

*Final test.* Table 4 and Figure 2 give the results on both test sets, and Table 5 the significance tests.

| System | MIMIC micro-F1 | MIMIC recall@5 | MIMIC mAP | Case reports micro-F1 | Case reports recall@5 | Case reports mAP |
| --- | --- | --- | --- | --- | --- | --- |
| Code frequency (no text) | 0.302 | 0.292 | 0.359 | 0.178 [0.150, 0.206] | 0.285 [0.238, 0.332] | 0.266 |
| TF-IDF + logistic regression | 0.647 | 0.547 | 0.726 | 0.483 [0.439, 0.526] | 0.672 [0.630, 0.716] | 0.607 |
| TF-IDF, narrative sections | 0.631 | 0.535 | 0.701 | 0.519 [0.474, 0.561] | 0.654 [0.608, 0.702] | 0.599 |
| **BERT + label attention (final)** | **0.742** | **0.614** | **0.818** | 0.735 [0.698, 0.771] | 0.830 [0.787, 0.870] | 0.850 |
| BERT, narrative sections | 0.732 | 0.606 | 0.806 | 0.736 [0.700, 0.769] | 0.840 [0.796, 0.881] | 0.865 |
| TF-IDF + BERT ensemble | 0.737 | 0.609 | 0.811 | 0.762 [0.727, 0.795] | 0.817 [0.775, 0.861] | 0.825 |

*Table 4. Final test results: 12,364 MIMIC notes from held-out patients and my 156 case reports, with thresholds from MIMIC validation. Brackets are 95% intervals. On MIMIC every interval is within 0.005 of the value.*

![Figure 2|84%](../results/fig_final.png)

*Figure 2. Final results with 95% bootstrap intervals.*

| Difference in micro-F1 | MIMIC test | Case-report test |
| --- | --- | --- |
| BERT minus TF-IDF | +0.095 [+0.092, +0.098], p < 0.001 | +0.251 [+0.206, +0.298], p < 0.001 |
| Ensemble minus BERT | -0.004 [-0.006, -0.003], p < 0.001 | +0.027 [+0.001, +0.053], p = 0.041 |
| BERT narrative minus BERT | -0.009 [-0.011, -0.007], p < 0.001 | +0.001 [-0.021, +0.025], p = 0.93 |
| TF-IDF narrative minus TF-IDF | -0.016 [-0.019, -0.014], p < 0.001 | +0.036 [+0.002, +0.069], p = 0.039 |

*Table 5. Paired bootstrap tests: difference, 95% interval and two-sided p-value. BERT minus TF-IDF is also significant at p < 0.001 for recall@5 and mAP on both sets.*

*Training-set size and the shift between sources.* Figure 3 (left) shows validation micro-F1 against the number of training notes. Figure 3 (right) shows that the 50 codes are about half as common in case reports as in MIMIC: 2.5 per report against 5.1 per note, and 49 of the 50 codes are rarer there. The biggest drops are background conditions that hospital coders record routinely, such as former smoker (30% of MIMIC notes, 6% of case reports) and hyperlipidemia (36% and 15%). Because of this, the MIMIC threshold is too low for BERT on case reports, where it gives precision 0.637 and recall 0.868. Tuning the threshold on the 44 development reports moves it from 0.40 to 0.55 and gives precision 0.745, recall 0.758 and micro-F1 0.752.

![Figure 3a|54%](../results/fig_learning.png) ![Figure 3b|40%](../results/fig_prevalence.png)

*Figure 3. Left: MIMIC validation micro-F1 by training-set size. Right: how often each code occurs in MIMIC training notes and in the test case reports (points under the line are rarer in case reports).*

*Errors.* For the 32 codes with at least 5 test occurrences, BERT ranks a true code in the top 5 at least 75% of the time for 27 of them and every time for 12. The two weak codes are long-term anticoagulant and antiplatelet use (5 of 17 and 4 of 12), where the only evidence is a drug name in a medication list. At the MIMIC threshold BERT makes 341 correct, 194 wrong and 52 missed code assignments on the test reports, and 111 of the 194 false positives come from 7 codes. These are codes that MIMIC's coders assign from context or lab values but a case report rarely states: former smoker (29, and 19 of those reports never mention smoking), acute kidney failure (17, of which 14 quote a creatinine value and only 2 say acute kidney injury), acidosis (15), acute blood-loss anemia (14), acute respiratory failure (13), hospital as place of occurrence (12) and do-not-resuscitate status (11).

**Conclusions.**

1. **BERT with label attention beats the TF-IDF baseline, and by much more on text it was not trained on.** Micro-F1 goes from 0.647 to 0.742 on MIMIC held-out patients and from 0.483 to 0.735 on my case reports, both with p < 0.001 (Table 5). TF-IDF loses 0.16 micro-F1 when it moves from hospital notes to case reports and BERT loses 0.007 (Figure 2). BERT trained on 20,000 notes is already 0.08 above TF-IDF trained on all 97,797 (Figure 3).
2. **The goal from my proposal is met.** I proposed that the true codes should be in the top 5 at least 80% of the time. On case reports recall@5 is 0.830, and in 72% of the reports that have a code, all of their codes are in the top 5 (TF-IDF: 0.672 and 44%). On MIMIC recall@5 is 0.614 because a note has 5 of the 50 codes on average, which caps recall@5 at 0.730. Recall@10 there is 0.851, so for discharge summaries the app should show 10 suggestions.
3. **Reading the whole note, label attention and the encoder are what make it work (Table 3, Figure 1).** One chunk gives 0.546 and eight give 0.707. Label attention beats the max (+0.032) and the mean (+0.070) of chunk scores, and by more on the development reports. The 10x learning rate for the new layers is worth 0.048. Going from BERT-base to RoBERTa-PM-M3 adds 0.040 on MIMIC validation and about 0.16 on the development reports, which fits with it being the only encoder pretrained on journal text as well as clinical notes.
4. **Narrative-only training and the ensemble did not help, so the final model is BERT alone on the full note.** Narrative-only BERT is 0.009 worse on MIMIC and the same on case reports (p = 0.93). The ensemble is slightly worse on MIMIC, and its micro-F1 gain on case reports (+0.027) drops to +0.010 (p = 0.40) once thresholds are tuned on the development reports, while its recall@5 and mAP are lower. It mostly acts as a higher threshold.
5. **The shift between the two sources is in how often codes occur, not in how well they are ranked.** BERT ranks codes as well on case reports as on MIMIC (mAP 0.850 and 0.818), but the codes are half as frequent there, so the MIMIC threshold over-predicts. 44 labeled reports were enough to fix the threshold, and the errors that remain sit in 7 codes. More hospital notes do not help: the model trained on 20,000 notes gets the same 0.735 on case reports. So before using the model on notes from a new source, I would recalibrate each code on a small labeled sample from that source.

**Experimental Thoroughness and Innovation.**

- **Two test sets**: 12,364 MIMIC notes from held-out patients for in-domain performance and my own 156 case reports for the final evaluation, with 95% bootstrap intervals on every final number and a paired bootstrap test for every comparison.
- **A floor and a ceiling**: a no-text reference that ranks codes by frequency (it already gets 0.302 micro-F1 on MIMIC), and the best possible recall@5 on each set (0.730 on MIMIC, 0.931 on case reports).
- **One change at a time** on a fixed 20,000-note subset: 11 BERT runs covering pooling, number of chunks, encoder, learning rate and training text, plus a 16-setting TF-IDF grid and learning curves for both models.
- **Three seeds to measure noise.** The seeds differ by 0.002 on MIMIC validation and by 0.037 on the 44 development reports, which is why everything was chosen on MIMIC validation.
- **A threshold-transfer test.** Every case-report result was computed with the MIMIC threshold and with a threshold tuned on the development reports. This separated the real gain (BERT over TF-IDF, +0.224 either way) from threshold effects (the ensemble and the narrative TF-IDF model).
- **An error analysis by code**, where I read the false positives on the test reports and traced them to how the two sources assign codes.

## Video

[https://drive.google.com/file/d/16a9_II6z481TrlZfsHzqWzei5lxaP9Ut/view](https://drive.google.com/file/d/16a9_II6z481TrlZfsHzqWzei5lxaP9Ut/view)

## Acknowledgments / Attribution

**Link to your code (required!!)**

https://github.com/AlexCerullo/cs441-icd10

**Link to your data**

The case-report evaluation set is in the repository: `data/pmc_dev.jsonl` and `data/pmc_test.jsonl` (text, codes, PMC ID, URL, journal, year, license) and `data/pmc_label_evidence.jsonl` (the quote that supports each label). MIMIC-IV cannot be redistributed. Credentialed users can get it from PhysioNet (https://physionet.org/content/mimiciv/2.2/ and https://physionet.org/content/mimic-iv-note/2.2/), and `src/prepare_mimic.py` rebuilds my splits from the raw files.

**External citations or resources**

- MIMIC-IV: Johnson et al., "MIMIC-IV, a freely accessible electronic health record dataset", Scientific Data, 2023. MIMIC-IV-Note v2.2: Johnson et al., PhysioNet, 2023.
- Case reports: PubMed Central open-access articles (license listed per report), fetched with the NCBI E-utilities API.
- BERT: Devlin et al., NAACL 2019. Bio_ClinicalBERT: Alsentzer et al., Clinical NLP Workshop 2019. RoBERTa-base-PM-M3-Voc: Lewis et al., "Pretrained Language Models for Biomedical and Clinical Tasks", Clinical NLP Workshop 2020.
- Label attention: Vu et al., "A Label Attention Model for ICD Coding from Clinical Text" (LAAT), IJCAI 2020. Chunked pretrained models for ICD coding: Huang et al., "PLM-ICD", Clinical NLP Workshop 2022. Top-50 ICD coding on MIMIC: Mullenbach et al., "Explainable Prediction of Medical Codes from Clinical Text" (CAML), NAACL 2018.
- Software: PyTorch, Hugging Face Transformers, scikit-learn, NumPy, matplotlib.
- Labeling: Claude Opus and Claude Sonnet (Anthropic) were the two annotators, as described in the Data section.

**Group member contributions**

I worked alone.

**Did group members contribute roughly equally or unequally?**

Not applicable (one member).
