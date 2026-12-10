"""Pick the case reports to annotate from candidates.jsonl and write annotation batches.

Reports are taken round-robin over the search queries so that no condition dominates,
then split 1:3 into a small development set and the test set. The annotation batches hold
only an id and the case text (not the query that found the report), in random order.

    python select.py --n 200 --batches 4
"""
import argparse
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 441


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batches", type=int, default=4)
    args = ap.parse_args()
    rng = random.Random(SEED)
    cands = [json.loads(l) for l in open(os.path.join(HERE, "candidates.jsonl"), encoding="utf-8")]
    by_q = {}
    for c in cands:
        by_q.setdefault(c["query"], []).append(c)
    for v in by_q.values():
        rng.shuffle(v)
    picked, seen = [], set()
    while len(picked) < args.n and any(by_q.values()):
        for q in list(by_q):
            if by_q[q] and len(picked) < args.n:
                c = by_q[q].pop()
                if c["pmcid"] not in seen:
                    seen.add(c["pmcid"])
                    picked.append(c)
    # every 4th report of each query goes to the development set
    count = {}
    for c in picked:
        k = count.get(c["query"], 0)
        c["split"] = "dev" if k % 4 == 3 else "test"
        count[c["query"]] = k + 1
    with open(os.path.join(HERE, "selected.jsonl"), "w", encoding="utf-8") as f:
        for c in picked:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    for p, seed in (("pass1", SEED + 1), ("pass2", SEED + 2)):  # each pass sees its own order
        order = picked[:]
        random.Random(seed).shuffle(order)
        d = os.path.join(HERE, "annot", p)
        os.makedirs(d, exist_ok=True)
        size = -(-len(order) // args.batches)
        for b in range(args.batches):
            with open(os.path.join(d, f"batch_{b + 1}.jsonl"), "w", encoding="utf-8") as f:
                for c in order[b * size:(b + 1) * size]:
                    f.write(json.dumps({"id": c["pmcid"], "text": c["text"]}, ensure_ascii=False) + "\n")
    n_dev = sum(c["split"] == "dev" for c in picked)
    words = sorted(c["n_words"] for c in picked)
    print(f"selected {len(picked)}: dev {n_dev}, test {len(picked) - n_dev}; "
          f"median words {words[len(words) // 2]}; queries {len(count)}")


if __name__ == "__main__":
    main()
