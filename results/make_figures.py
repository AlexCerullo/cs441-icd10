"""Figures and tables for the report, from results/results.json.

    python results/make_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results.json")))
LABELS = json.load(open(os.path.join(HERE, "..", "data", "labels.json")))

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
})


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def hbars(ax, names, vals, title, xlim, highlight=None, fmt="{:.3f}"):
    y = np.arange(len(names))[::-1]
    colors = [BLUE if (highlight is None or n == highlight) else "#9fc3ee" for n in names]
    ax.barh(y, vals, height=0.55, color=colors)
    for yi, v in zip(y, vals):
        ax.text(v + (xlim[1] - xlim[0]) * 0.012, yi, fmt.format(v), va="center", ha="left", color=INK, fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(*xlim)
    ax.set_title(title, loc="left")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def val(run, key="micro_f1", split="val"):
    r = R["runs"].get(run)
    return r[split][key] if r and r.get(split) else None


def fig_ablations():
    groups = [
        ("How chunk outputs are combined", [("label attention", "s1_bio_laat_c8"), ("max of chunk scores", "s1_bio_clsmax_c8"),
                                            ("mean of chunk scores", "s1_bio_clsmean_c8")]),
        ("How much of the note is read", [("8 chunks (4,080 tokens)", "s1_bio_laat_c8"), ("4 chunks", "s1_bio_laat_c4"),
                                          ("2 chunks", "s1_bio_laat_c2"), ("1 chunk (510 tokens)", "s1_bio_laat_c1")]),
        ("Pretrained encoder", [("RoBERTa-PM (PubMed + MIMIC-III)", "s1_rpm_laat_c8"), ("Bio_ClinicalBERT", "s1_bio_laat_c8"),
                                ("BERT-base (general English)", "s1_bert_laat_c8")]),
        ("Training text and head learning rate", [("full note, head LR x10", "s1_bio_laat_c8"),
                                                  ("narrative sections only", "s1_bio_laat_c8_narr"),
                                                  ("head LR x1", "s1_bio_laat_c8_hm1")]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.2))
    for ax, (title, items) in zip(axes.ravel(), groups):
        items = [(n, val(r)) for n, r in items if val(r) is not None]
        if not items:
            ax.axis("off")
            continue
        best = max(items, key=lambda t: t[1])[0]
        hbars(ax, [n for n, _ in items], [v for _, v in items], title, (0.45, 0.76), highlight=best)
    fig.suptitle("Design choices, scored on MIMIC validation (micro-F1; each model trained on the same 20,000 notes)",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig_ablations.png")


def fig_final(order, names):
    metrics = [("micro_f1", "Micro-F1"), ("recall_at_5", "Recall@5"), ("map", "Mean average precision")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.6 * len(order) + 1.3))
    y = np.arange(len(order))[::-1]
    for k, (ax, (m, title)) in enumerate(zip(axes, metrics)):
        for off, (setname, col, lab) in zip((0.14, -0.14), (("mimic_test@mimic_val", BLUE, "MIMIC-IV held-out patients"),
                                                             ("pmc_test@mimic_val", ORANGE, "Case reports (my test set)"))):
            v = [R["final"][s][setname][m] for s in order]
            ci = [R["final"][s][setname]["ci"][m] for s in order]
            lo = [a - c[0] for a, c in zip(v, ci)]
            hi = [c[1] - a for a, c in zip(v, ci)]
            ax.errorbar(v, y + off, xerr=[lo, hi], fmt="o", color=col, ms=5.5, lw=1.6, capsize=0, label=lab)
            for vi, yi, c in zip(v, y + off, ci):
                ax.text(c[1] + 0.012, yi, f"{vi:.3f}", va="center", ha="left", fontsize=8, color=INK)
        ax.set_title(title, loc="left")
        ax.set_yticks(y)
        ax.set_yticklabels([names[s] for s in order] if k == 0 else [""] * len(order))
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_xlim(0.1, 1.0)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.24, right=0.99, wspace=0.08, top=0.8, bottom=0.1)
    save(fig, "fig_final.png")


def fig_prevalence():
    tr = np.array(R["sets"]["train"]["prevalence"])
    te = np.array(R["sets"]["pmc_test"]["prevalence"])
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    lim = max(tr.max(), te.max()) * 1.08
    ax.plot([0, lim], [0, lim], color=GRID, lw=1.2, zorder=1)
    ax.scatter(tr, te, s=28, color=BLUE, edgecolor=SURFACE, linewidth=1, zorder=3)
    far = sorted(set(np.argsort(-np.abs(tr - te))[:9].tolist()) | {int(np.argmax(te))})
    for j in far:
        ax.annotate(LABELS[j]["code"], (tr[j], te[j]), xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("Share of MIMIC training notes with the code")
    ax.set_ylabel("Share of test case reports with the code")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("The same 50 codes are much rarer in case reports", loc="left")
    save(fig, "fig_prevalence.png")


def fig_learning(bert_small, bert_full):
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    tf = [(R["runs"][r]["n_train"], val(r)) for r in ("tfidf_full_uni_n5k", "tfidf_full_uni_n20k", "tfidf_full_uni") if r in R["runs"]]
    bt = [(R["runs"][r]["n_train"], val(r)) for r in (bert_small, bert_full) if r in R["runs"]]
    for pts, col, lab in ((tf, BLUE, "TF-IDF + logistic regression"), (bt, ORANGE, "BERT, label attention")):
        if not pts:
            continue
        x, v = zip(*pts)
        ax.plot(x, v, "-o", color=col, lw=2, ms=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.text(x[-1] * 1.07, v[-1], lab, color=INK, fontsize=8.5, va="center")
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 0.008, f"{vi:.3f}", ha="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(3500, 900000)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.02)
    ax.set_xticks([5000, 20000, 97797])
    ax.set_xticklabels(["5,000", "20,000", "97,797"])
    ax.minorticks_off()
    ax.set_xlabel("MIMIC training notes")
    ax.set_title("MIMIC validation micro-F1 by training-set size", loc="left")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    save(fig, "fig_learning.png")


def fig_per_code(system, title):
    rows = [r for r in R["per_label"][system] if r["support"] >= 5]
    rows.sort(key=lambda r: -r["support"])
    fig, ax = plt.subplots(figsize=(6.4, 0.2 * len(rows) + 1.1))
    y = np.arange(len(rows))[::-1]
    rec5 = [r["in_top5"] / r["support"] for r in rows]
    ax.barh(y, rec5, height=0.6, color=BLUE)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['code']}  (n={r['support']})" for r in rows], fontsize=7.5)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Share of the code's true occurrences ranked in the top 5")
    ax.set_title(title, loc="left", x=-0.2)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    save(fig, "fig_per_code.png")


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def tables(order, names):
    out = []
    s = R["sets"]
    out += ["## Data", "", "| Set | Notes | Codes per note | Notes with none | Best possible recall@5 |", "|---|---|---|---|---|"]
    for k, lab in (("val", "MIMIC validation"), ("mimic_test", "MIMIC test"), ("pmc_dev", "Case reports, dev"), ("pmc_test", "Case reports, test")):
        out.append(f"| {lab} | {s[k]['n_notes']:,} | {s[k]['labels_per_note']:.2f} | {100 * s[k]['share_no_label']:.0f}% | {s[k]['recall_at_5_cap']:.3f} |")
    out += ["", "## TF-IDF baseline grid (MIMIC validation micro-F1)", "", "| Run | Features | " + " | ".join(f"C={c:g}" for c in (1, 4, 16, 64)) + " |", "|---|---|---|---|---|---|"]
    for r in ("tfidf_full_uni", "tfidf_full_bi", "tfidf_narr_uni", "tfidf_narr_bi"):
        if r in R["runs"]:
            g = {x["C"]: x["micro_f1"] for x in R["runs"][r]["grid"]}
            out.append(f"| {r} | {R['runs'][r]['n_features']:,} | " + " | ".join(f"{g[c]:.3f}" if c in g else "" for c in (1, 4, 16, 64)) + " |")
    out += ["", "## BERT runs", "", "| Run | Train notes | Best epoch | Val micro-F1 | Val R@5 | Val mAP | PMC dev micro-F1 | PMC dev R@5 | PMC dev mAP | Hours |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in sorted(R["runs"].items()):
        if r["kind"] == "bert" and r.get("val"):
            d = r.get("pmc_dev") or {}
            out.append(f"| {n} | {r['n_train']:,} | {r['best_epoch']} | {r['val']['micro_f1']:.3f} | {r['val']['recall_at_5']:.3f} | {r['val']['map']:.3f} | "
                       + (f"{d['micro_f1']:.3f} | {d['recall_at_5']:.3f} | {d['map']:.3f}" if d else " | | ") + f" | {r['seconds'] / 3600:.1f} |")
    for setname, title in (("mimic_test@mimic_val", "MIMIC test (held-out patients)"), ("pmc_test@mimic_val", "Case-report test set, threshold from MIMIC validation"),
                           ("pmc_test@pmc_dev", "Case-report test set, threshold from the case-report dev set")):
        out += ["", f"## Final: {title}", "", "| System | Micro-F1 | Precision | Recall | Macro-F1 | Recall@5 | Recall@10 | mAP | All true codes in top 5 |", "|---|---|---|---|---|---|---|---|---|"]
        for k in order:
            m = R["final"][k][setname]
            ci = m.get("ci")
            f1 = f"{m['micro_f1']:.3f}" + (f" [{ci['micro_f1'][0]:.3f}, {ci['micro_f1'][1]:.3f}]" if ci else "")
            r5 = f"{m['recall_at_5']:.3f}" + (f" [{ci['recall_at_5'][0]:.3f}, {ci['recall_at_5'][1]:.3f}]" if ci else "")
            out.append(f"| {names[k]} | {f1} | {m['micro_precision']:.3f} | {m['micro_recall']:.3f} | {m['macro_f1']:.3f} | {r5} | {m['recall_at_10']:.3f} | {m['map']:.3f} | {m['all_true_in_top5']:.3f} |")
    out += ["", "## Paired bootstrap tests (10,000 resamples of notes; difference = A - B)", "", "| A | B | Set | Threshold from | Metric | Difference | 95% interval | p |", "|---|---|---|---|---|---|---|---|"]
    for t in R["tests"]:
        if t["a"] in names and t["b"] in names:
            out.append(f"| {names[t['a']]} | {names[t['b']]} | {t['set']} | {t['threshold_from']} | {t['metric']} | {t['diff']:+.3f} | [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] | {fmt_p(t['p_value'])} |")
    open(os.path.join(HERE, "tables.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    print("wrote tables.md")


if __name__ == "__main__":
    cfg = json.load(open(os.path.join(HERE, "figure_config.json")))
    fig_ablations()
    fig_final(cfg["order"], cfg["names"])
    fig_prevalence()
    fig_learning(cfg["bert_small"], cfg["bert_full"])
    fig_per_code(cfg["best"], cfg["per_code_title"])
    tables(cfg["order"], cfg["names"])
