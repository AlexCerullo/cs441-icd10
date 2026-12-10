"""Print, for every disagreement between the two passes, the sentences of the report that
bear on that code, so each one can be settled against the guidelines.

    python adjudicate_context.py > annot/disagreement_context.txt
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = {
    "I10": "hypertens|kidney disease|renal (insufficiency|failure|disease)|CKD|heart failure|HFpEF",
    "I12.9": "hypertens|kidney disease|renal (insufficiency|failure|disease)|CKD|heart failure|HFpEF|dialysis|stage",
    "I11.0": "hypertens|kidney disease|CKD|heart failure|HFpEF|ejection",
    "I13.0": "hypertens|kidney disease|CKD|heart failure|HFpEF|ejection",
    "I50.32": "heart failure|ejection fraction|diastolic|HFpEF",
    "I25.10": "coronary|ischa?emic heart|CAD|angina",
    "I25.2": "myocardial infarction|\\bMI\\b|STEMI",
    "Z95.5": "stent|\\bPCI\\b|percutaneous coronary|angioplasty",
    "Z95.1": "bypass|CABG",
    "I48.91": "fibrillation|\\bAF\\b|flutter",
    "I48.0": "fibrillation|\\bAF\\b|flutter",
    "Z86.73": "stroke|\\bTIA\\b|isch(a)?emic attack|infarct|cerebrovascular",
    "Z86.718": "thrombosis|\\bDVT\\b|embol",
    "E11.9": "diabet|T2DM|neuropath|retinopath|nephropath|hyperglyc|ketoacidosis|kidney disease|CKD",
    "E11.22": "diabet|T2DM|nephropath|kidney disease|CKD|renal",
    "Z79.4": "insulin",
    "E78.5": "lipid|cholesterol",
    "E03.9": "thyroid|Hashimoto",
    "E66.9": "obes|BMI|body mass",
    "M10.9": "gout",
    "E87.1": "hyponatr|sodium|SIADH",
    "E87.2": "acidosis|\\bpH\\b|lactate",
    "N17.9": "kidney injury|\\bAKI\\b|renal failure|creatinine|tubular",
    "N18.9": "kidney disease|CKD|renal (insufficiency|failure)|eGFR|dialysis|stage",
    "N18.3": "kidney disease|CKD|renal (insufficiency|failure)|eGFR|dialysis|stage",
    "N39.0": "urinary tract infection|\\bUTI\\b|pyelonephritis|cystitis|urosepsis",
    "N40.0": "prostat|\\bBPH\\b",
    "J44.9": "COPD|obstructive pulmonary|emphysema|exacerbation",
    "J45.909": "asthma",
    "J96.01": "respiratory failure|hypox|intubat",
    "J18.9": "pneumonia",
    "G47.33": "sleep apn",
    "D64.9": "an(a)?emi|h(a)?emoglobin",
    "D62": "an(a)?emi|h(a)?emoglobin|transfus|blood loss|bleed|h(a)?emorrhag",
    "D69.6": "thrombocytopeni|platelet",
    "F32.9": "depress",
    "F41.9": "anxi",
    "G47.00": "insomnia",
    "G89.29": "chronic pain|chronic .{0,20}pain",
    "K59.00": "constipat",
    "K21.9": "reflux|GERD|GORD|esophagitis",
    "Z87.891": "smok|tobacco|pack|cigarette|nicotine",
    "F17.210": "smok|tobacco|pack|cigarette|nicotine",
    "Z79.01": "warfarin|apixaban|rivaroxaban|dabigatran|edoxaban|heparin|enoxaparin|anticoag",
    "Z79.02": "clopidogrel|ticagrelor|prasugrel|antiplatelet|aspirin|DAPT|dipyridamole|cilostazol",
    "Z66": "resuscit|\\bDNR\\b|comfort",
    "Z23": "vaccin|immuni[sz]",
    "Y92.230": "hospital|room|fall|adverse", "Y92.239": "hospital|room|fall|adverse", "Y92.9": "adverse|injur",
}


def main():
    texts = {json.loads(l)["pmcid"]: json.loads(l)["text"] for l in open(os.path.join(HERE, "selected.jsonl"), encoding="utf-8")}
    for k, line in enumerate(open(os.path.join(HERE, "annot", "disagreements.jsonl"), encoding="utf-8"), 1):
        d = json.loads(line)
        sents = re.split(r"(?<=[.!?])\s+|\n", texts[d["id"]])
        pat = re.compile(KEYS[d["code"]], re.I)
        hits, n = [], 0
        for s in sents:
            if pat.search(s) and n < 900:
                s = s if len(s) < 330 else s[:330] + "..."
                hits.append(s)
                n += len(s)
        c = "; ".join(x for x in (d["comment_pass1"] and "p1: " + d["comment_pass1"], d["comment_pass2"] and "p2: " + d["comment_pass2"]) if x)
        print(f"#{k} {d['id']} {d['code']} assigned by {d['assigned_by']} | evidence: {d['evidence']}")
        print(f"   p1 {d['codes_pass1']} p2 {d['codes_pass2']}" + (f" | {c}" if c else ""))
        for h in hits:
            print("   - " + h)


if __name__ == "__main__":
    main()
