# Annotation guidelines: ICD-10-CM codes for case reports

Written before any report was labelled. The task: read the case description of one published
case report and decide, for each of the 50 codes in `data/labels.json`, whether a coder would
assign it to that patient's hospital encounter. Only these 50 codes exist for this task.

## General rules

1. **Stated and confirmed only.** Assign a code only when the report states the condition for
   this patient as a fact. Do not assign anything that is suspected, possible, "cannot be ruled
   out", part of a differential, ruled out, or belongs to a relative (family history).
2. **Chronic conditions count.** A comorbidity listed in the history ("history of hypertension",
   "known type 2 diabetes") is a current chronic condition and is coded, as hospital coders do.
   A condition explicitly described as resolved in the past and not a "history of" status code
   in the list is not coded.
3. **Conditions that develop during the stay count** when the report confirms them (acute kidney
   injury, pneumonia, urinary tract infection, hyponatremia ...).
4. **Do not infer a diagnosis from numbers alone.** A sodium of 128 with no word "hyponatremia",
   a BMI of 33 with no word "obese"/"obesity", a low haemoglobin with no word "anemia": no code.
   A drug list alone does not create a diagnosis (levothyroxine without "hypothyroidism": no code),
   except for the three long-term drug-use codes below, which are defined by the drug.
5. **Specificity.** These codes are mostly the "unspecified" member of a family. When the report
   gives detail that moves the patient to a more specific code outside the list, the listed code
   is **not** assigned (examples under each code).
6. **Evidence.** For every code assigned, copy the shortest phrase of the report that supports it.

## Code-by-code rules

**Circulatory**
- `I10` Essential hypertension: hypertension stated, and the patient has **neither** chronic
  kidney disease **nor** heart failure. ICD-10-CM presumes the link, so hypertension + CKD is
  `I12.9`, hypertension + heart failure is `I11.0`, and hypertension + both is `I13.0`; `I10`
  is then not assigned. Pulmonary, portal, gestational and secondary hypertension are not `I10`.
- `I12.9` Hypertensive CKD: hypertension and CKD stage 1-4 or unspecified, without heart failure.
  (With stage 5 or dialysis the code is `I12.0`, not in the list.)
- `I11.0` Hypertensive heart disease with heart failure: hypertension and heart failure, no CKD.
- `I13.0` Hypertension + heart failure + CKD stage 1-4 or unspecified.
- `I50.32` Chronic diastolic heart failure: chronic heart failure with preserved ejection
  fraction / diastolic heart failure. Acute, acute-on-chronic, systolic or unspecified heart
  failure are other codes.
- `I25.10` Coronary artery disease of native vessels without angina: CAD / ischaemic heart
  disease / coronary atherosclerosis stated, no angina described in this episode.
- `I25.2` Old myocardial infarction: a past (healed) MI. Not the MI of the current episode.
- `Z95.5` Coronary stent present (previous PCI with stent). `Z95.1` Previous coronary bypass graft.
- `I48.91` Atrial fibrillation with no type given. `I48.0` Paroxysmal atrial fibrillation.
  Persistent, permanent or chronic AF, and atrial flutter, are other codes: assign neither.
- `Z86.73` Past stroke or TIA with no residual deficit described. With lasting deficits it is a
  sequela code, not in the list.
- `Z86.718` Past deep vein thrombosis (or other venous thrombosis). Past pulmonary embolism
  alone is `Z86.711`, not in the list.

**Endocrine / metabolic**
- `E11.9` Type 2 diabetes without complications: type 2 diabetes (or "diabetes mellitus" in an
  adult with no type given) and no diabetic complication stated. Any complication (nephropathy
  or CKD, neuropathy, retinopathy, foot ulcer, hyperglycaemia, ketoacidosis ...) moves it out.
- `E11.22` Type 2 diabetes with diabetic CKD: type 2 diabetes and CKD (the link is presumed) or
  diabetic nephropathy with CKD.
- `Z79.4` Long-term insulin: insulin is part of the patient's regular treatment (before
  admission or prescribed for ongoing use). Insulin given only during the acute stay: no.
- `E78.5` Hyperlipidemia / dyslipidemia, unspecified. "Hypercholesterolemia" (pure) and "mixed
  hyperlipidemia" are other codes.
- `E03.9` Hypothyroidism with no cause given. Post-surgical, post-ablative, Hashimoto's,
  congenital or drug-induced hypothyroidism are other codes.
- `E66.9` Obesity stated without "morbid"/"severe"/class 3. `M10.9` Gout, no further detail.
- `E87.1` Hyponatremia stated (not when the report attributes it to SIADH, which is `E22.2`).
- `E87.2` Acidosis: metabolic, lactic or respiratory acidosis stated. Diabetic ketoacidosis is
  a diabetes code: no `E87.2`.

**Kidney / urinary**
- `N17.9` Acute kidney injury / acute renal failure stated, with no named pathology. Acute
  tubular necrosis is `N17.0`: no.
- `N18.3` CKD stage 3 (3a or 3b) stated. `N18.9` CKD with no stage. Stage 4, 5 or end-stage
  renal disease: neither.
- `N39.0` Urinary tract infection, site not given. Pyelonephritis, cystitis, prostatitis, or
  urosepsis without the words "urinary tract infection": no.
- `N40.0` Benign prostatic hyperplasia without lower urinary tract symptoms attributed to it.

**Respiratory**
- `J44.9` COPD, not in exacerbation and without an acute lower respiratory infection
  (those are `J44.1` / `J44.0`). Emphysema alone is `J43.9`: no.
- `J45.909` Asthma, no severity given, not in exacerbation.
- `J96.01` Acute respiratory failure with hypoxia: the report says acute (hypoxemic / hypoxic)
  respiratory failure. "Hypoxia", "desaturation" or oxygen use alone: no. With hypercapnia: no.
- `J18.9` Pneumonia with no organism identified. Aspiration pneumonia (`J69.0`), COVID-19 or
  any organism-specific pneumonia: no.
- `G47.33` Obstructive sleep apnea.

**Blood**
- `D64.9` Anemia with no type or cause given. Iron-deficiency, blood-loss, chronic-disease,
  haemolytic, aplastic, B12/folate ... anemia are other codes.
- `D62` Acute blood-loss anemia: anemia / haemoglobin drop that the report attributes to acute
  bleeding (including surgical blood loss).
- `D69.6` Thrombocytopenia with no cause type given. ITP, heparin-induced, TTP, drug-induced
  stated as such: no.

**Mental / nervous / symptoms**
- `F32.9` Depression / depressive disorder, no further detail. Recurrent major depression,
  bipolar disorder: no.
- `F41.9` Anxiety / anxiety disorder, no further detail. Generalised anxiety disorder, panic
  disorder: no.
- `G47.00` Insomnia. `G89.29` Chronic pain stated as a condition (not "chronic pain syndrome",
  and not an acute pain complaint). `K59.00` Constipation. `K21.9` Gastro-oesophageal reflux
  disease without oesophagitis.

**Status and history codes**
- `Z87.891` Former smoker (quit, ex-smoker, "history of smoking" now stopped).
- `F17.210` Current cigarette smoker ("smoker", "smokes N packs a day", "active tobacco use").
  A smoking history with no statement of whether it continues ("30 pack-year history"):
  assign `Z87.891` only if stopping is stated, `F17.210` only if current use is stated,
  otherwise neither.
- `Z79.01` Long-term anticoagulant (warfarin, apixaban, rivaroxaban, dabigatran, edoxaban,
  long-term heparin). `Z79.02` Long-term antiplatelet (clopidogrel, ticagrelor, prasugrel,
  dipyridamole). **Aspirin alone is `Z79.82`, not in the list.** The drug must be regular
  treatment, not started and stopped within the stay.
- `Z66` Do-not-resuscitate status stated.
- `Z23` A vaccine was given during the described encounter.
- `Y92.9`, `Y92.230`, `Y92.239` Place-of-occurrence codes for an external cause (injury, adverse
  drug event, complication of care). The official guideline says not to use `Y92.9` when the
  place is not stated, so `Y92.9` is never assigned here. `Y92.230` only when an external-cause
  event is explicitly said to have happened in the patient's hospital room; `Y92.239` when it
  happened in hospital with no room or unit stated.

## Output

One JSON object per report:
`{"id": "PMC…", "codes": [{"code": "I10", "evidence": "history of hypertension"}], "comment": ""}`
An empty `codes` list is a valid answer.

## Clarifications made at adjudication

Added after the two passes were compared and before any model was scored on these reports.
They settle points the rules above left open; the disagreements they decided are listed in
`annot/adjudication.jsonl`.

1. **`D62` and general rule 4.** Rule 4 (no diagnosis from a number alone) and the `D62` rule
   (a haemoglobin drop the report attributes to acute bleeding) pulled in opposite directions:
   one pass assigned `D62` five times, the other never. Resolution: `D62` is assigned when the
   report documents acute bleeding and a fall in haemoglobin that goes with it (usually with
   transfusion), even without the word "anemia". Not when the cause of the fall is uncertain
   ("most likely", haemolysis, no bleeding source).
2. **Place-of-occurrence codes (`Y92.230`, `Y92.239`, `Y92.9`) are never assigned.** One pass
   assigned `Y92.239` three times and the other never; case reports do not record where an
   adverse event happened in a way that can be coded consistently. These three codes therefore
   have no positive example in the evaluation set.
3. **Findings that appear only at follow-up after the encounter are not coded.**
4. **Cilostazol counts as a long-term antiplatelet (`Z79.02`).**
5. **Acute kidney injury with a biopsy that names the lesion** (acute tubular injury,
   glomerulonephritis) is not `N17.9`.
6. **"Chronic constipation" is `K59.09` and opioid-induced constipation is `K59.03`**: neither
   is `K59.00`.
