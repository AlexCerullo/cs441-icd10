"""Collect open-access case reports from PubMed Central for the evaluation set.

For every target condition (queries.json) it searches PMC for open-access, CC-licensed
articles with "case report" in the title that mention the condition in the body, draws a
random sample of the hits, downloads the JATS XML and keeps the case-description part
(not the introduction or discussion) of single adult patients.

    python collect.py            # writes candidates.jsonl, caches XML under raw/
"""
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
TOOL = "cs441_icd_project"
SEED = 441
PER_QUERY_FETCH = 36   # random hits downloaded per query
PER_QUERY_KEEP = 9     # usable case reports kept per query
BASE = ('"case report"[Title] AND "open access"[filter] AND '
        '("cc by license"[filter] OR "cc0 license"[filter] OR "cc by-nc license"[filter] '
        'OR "cc by-sa license"[filter] OR "cc by-nc-sa license"[filter]) AND 2012:2026[pdat]')

CASE_TITLE = re.compile(
    r"^(the )?case( \d+)?$|case (presentation|report|description|summary|history|study|details|narrative|illustration)"
    r"|presentation of (the )?case|clinical (presentation|case|findings|history|course|summary)"
    r"|patient (information|presentation|history|description)|presenting concerns"
    r"|diagnostic assessment|therapeutic intervention|follow-?up and outcomes?|outcomes? and follow-?up"
    r"|^timeline$|^investigations$|^treatment$|^differential diagnosis$|^history$|^examination$", re.I)
MULTI = re.compile(r"case series|two cases|three cases|four cases|\b\d+ cases\b|cases of|report of (two|three|four|2|3|4)", re.I)
MULTI_BODY = re.compile(r"\b(case|patient) (2|two|ii)\b|second (case|patient)", re.I)
ANIMAL = re.compile(r"\b(dog|cat|canine|feline|horse|mare|cow|calf|bovine|equine|veterinary|rabbit|sheep|goat)\b", re.I)
AGE = re.compile(r"(\d{1,3})[- ]?(?:year|yr)s?[- ]?old|aged (\d{1,3})\b|(\d{1,3}) years of age|age of (\d{1,3})\b", re.I)
SKIP_TAGS = {"fig", "table-wrap", "supplementary-material", "disp-formula", "boxed-text", "fn", "table-wrap-foot"}


def get(url, params, tries=4):
    q = urllib.parse.urlencode(dict(params, tool=TOOL))
    for k in range(tries):
        try:
            req = urllib.request.Request(url + "?" + q, headers={"User-Agent": TOOL})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            time.sleep(0.4)  # NCBI allows 3 requests a second without a key
            return data
        except Exception as e:  # noqa: BLE001
            time.sleep(2 + 3 * k)
            err = e
    raise RuntimeError(f"request failed: {err}")


def search(term, retmax=1500):
    data = get(EUTILS + "esearch.fcgi", {"db": "pmc", "term": term, "retmode": "json", "retmax": retmax})
    r = json.loads(data)["esearchresult"]
    return int(r["count"]), r["idlist"]


def local(tag):
    return tag.rsplit("}", 1)[-1]


def text_of(el):
    """Text of an element without figures, tables, footnotes and citation markers."""
    out = []

    def walk(e):
        t = local(e.tag)
        if t in SKIP_TAGS or (t == "xref" and e.get("ref-type") == "bibr"):
            if e.tail:
                out.append(e.tail)
            return
        if e.text:
            out.append(e.text)
        for c in e:
            walk(c)
        if e.tail:
            out.append(e.tail)

    if el.text:
        out.append(el.text)
    for c in el:
        walk(c)
    s = re.sub(r"\s+", " ", "".join(out)).strip()
    s = re.sub(r"\s*[\[(]\s*[,;–-]*\s*[\])]", "", s)  # brackets left empty by removed citations
    return re.sub(r"\s+([.,;:])", r"\1", s)


def paragraphs(sec):
    ps = []
    for el in sec.iter():
        if local(el.tag) == "p":
            t = text_of(el)
            if t:
                ps.append(t)
    return ps


def parse(article):
    """Return a dict for one <article>, or (None, reason)."""
    meta = {"pmcid": None, "title": "", "journal": "", "year": None, "license": ""}
    for el in article.iter():
        t = local(el.tag)
        if t == "article-id" and el.get("pub-id-type") in ("pmc", "pmcid", "pmcaid") and not meta["pmcid"]:
            v = (el.text or "").strip()
            meta["pmcid"] = v if v.startswith("PMC") else "PMC" + v
        elif t == "article-title" and not meta["title"]:
            meta["title"] = text_of(el)
        elif t == "journal-title" and not meta["journal"]:
            meta["journal"] = text_of(el)
        elif t == "pub-date" and meta["year"] is None:
            y = [c.text for c in el if local(c.tag) == "year"]
            meta["year"] = int(y[0]) if y and y[0] and y[0].isdigit() else None
        elif t == "license" and not meta["license"]:
            href = next((v for k, v in el.attrib.items() if k.endswith("href")), "")
            ref = next((c.text for c in el.iter() if local(c.tag) == "license_ref" and c.text), "")
            meta["license"] = href or ref or text_of(el)[:200]
    lic = meta["license"].lower()
    m = re.search(r"creativecommons\.org/(licenses|publicdomain)/([a-z-]+)", lic)
    if not m or "nd" in m.group(2).split("-"):
        return None, "license"
    meta["license"] = "cc0" if m.group(1) == "publicdomain" else "cc-" + m.group(2)
    if MULTI.search(meta["title"]) or ANIMAL.search(meta["title"]):
        return None, "title"
    body = next((el for el in article if local(el.tag) == "body"), None)
    if body is None:
        return None, "no body"
    used, paras = [], []
    for sec in body:
        if local(sec.tag) != "sec":
            continue
        title = next((text_of(c) for c in sec if local(c.tag) == "title"), "")
        title = re.sub(r"^[\d.\s]+", "", title).strip()
        if CASE_TITLE.search(title):
            used.append(title)
            paras.extend(paragraphs(sec))
    if not paras:
        return None, "no case section"
    text = "\n".join(paras)
    n_words = len(text.split())
    if not 250 <= n_words <= 1400:
        return None, "length"
    if MULTI_BODY.search(text):
        return None, "several patients"
    ages = [int(next(g for g in m.groups() if g)) for m in AGE.finditer(text[:700])]
    if not ages or ages[0] < 18 or ages[0] > 105:
        return None, "age"
    meta.update(text=text, n_words=n_words, sections=used, age=ages[0])
    return meta, "ok"


def fetch(ids):
    """Download JATS XML for a batch of PMC ids (cached one file per id)."""
    need = [i for i in ids if not os.path.exists(os.path.join(RAW, f"{i}.xml"))]
    for k in range(0, len(need), 6):
        chunk = need[k:k + 6]
        data = get(EUTILS + "efetch.fcgi", {"db": "pmc", "id": ",".join(chunk), "retmode": "xml"})
        try:
            root = ET.fromstring(data)
        except ET.ParseError:
            continue
        arts = [a for a in root.iter() if local(a.tag) == "article"]
        for a in arts:
            pid = next((e.text for e in a.iter() if local(e.tag) == "article-id"
                        and e.get("pub-id-type") in ("pmc", "pmcid", "pmcaid")), None)
            if pid:
                pid = pid.replace("PMC", "").strip()
                ET.ElementTree(a).write(os.path.join(RAW, f"{pid}.xml"), encoding="utf-8")
        for i in chunk:  # mark ids that returned nothing so they are not requested again
            p = os.path.join(RAW, f"{i}.xml")
            if not os.path.exists(p):
                open(p, "w").write("<article/>")


def main():
    os.makedirs(RAW, exist_ok=True)
    queries = json.load(open(os.path.join(HERE, "queries.json")))
    rng = random.Random(SEED)
    seen, out, log = set(), [], []
    for q in queries:
        term = BASE + " AND (" + " OR ".join(f'"{p}"[Body - All Words]' for p in q["phrases"]) + ")"
        count, ids = search(term)
        ids = sorted(ids)
        rng.shuffle(ids)
        kept, reasons, tried = 0, {}, 0
        for k in range(0, len(ids), PER_QUERY_FETCH):
            batch = [i for i in ids[k:k + PER_QUERY_FETCH] if i not in seen]
            fetch(batch)
            for i in batch:
                if kept >= PER_QUERY_KEEP:
                    break
                seen.add(i)
                tried += 1
                try:
                    art = ET.parse(os.path.join(RAW, f"{i}.xml")).getroot()
                except ET.ParseError:
                    continue
                rec, why = parse(art)
                reasons[why] = reasons.get(why, 0) + 1
                if rec:
                    rec["query"] = q["name"]
                    rec["pmcid"] = rec["pmcid"] or f"PMC{i}"
                    out.append(rec)
                    kept += 1
            if kept >= PER_QUERY_KEEP or k >= 2 * PER_QUERY_FETCH:
                break
        log.append({"query": q["name"], "hits": count, "screened": tried, "kept": kept, "reasons": reasons})
        print(f"{q['name']:28s} hits {count:6d} screened {tried:3d} kept {kept}  {reasons}", flush=True)
    with open(os.path.join(HERE, "candidates.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(log, open(os.path.join(HERE, "collect_log.json"), "w"), indent=1)
    print(f"{len(out)} candidate case reports")


if __name__ == "__main__":
    main()
