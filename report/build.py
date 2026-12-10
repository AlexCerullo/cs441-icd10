"""Render report.md to report.html and report.pdf (Chrome headless).

Handles the Markdown subset the report uses: headings, paragraphs, bold, italics, code,
links, images, tables, ordered and unordered lists.

    python report/build.py
"""
import html
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
CSS = """
body { font: 10.5pt/1.45 Georgia, 'Times New Roman', serif; color: #111; max-width: 7.1in; margin: 0 auto; }
h1 { font: 600 17pt/1.2 'Segoe UI', Arial, sans-serif; margin: 0 0 10px; }
h2 { font: 600 13pt/1.2 'Segoe UI', Arial, sans-serif; margin: 22px 0 6px; border-bottom: 1px solid #ccc; padding-bottom: 3px; }
h3 { font: 600 11pt/1.2 'Segoe UI', Arial, sans-serif; margin: 14px 0 4px; }
p { margin: 6px 0; } li { margin: 3px 0; }
table { border-collapse: collapse; margin: 8px 0; font: 8.5pt/1.3 'Segoe UI', Arial, sans-serif; }
th, td { border: 1px solid #bbb; padding: 3px 6px; text-align: left; vertical-align: top; }
th { background: #f1f1ee; }
code { font: 9pt Consolas, monospace; background: #f3f3f0; padding: 0 2px; }
img { max-width: 100%; margin: 6px 0; }
p.fig { text-align: center; break-after: avoid; }
h2, h3, p.sub { break-after: avoid; }
tr { break-inside: avoid; }
.cap { font: 9pt/1.3 'Segoe UI', Arial, sans-serif; color: #444; margin: 2px 0 10px; }
pre { font: 8.5pt/1.35 Consolas, monospace; background: #f3f3f0; padding: 8px; white-space: pre-wrap; }
@page { size: Letter; margin: 0.7in; }
"""


def inline(t):
    t = html.escape(t, quote=False)
    # ![alt|60%](path) sets the image width
    t = re.sub(r"!\[([^\]|]*)(?:\|(\d+%))?\]\(([^)]+)\)",
               lambda m: f'<img alt="{m.group(1)}" src="{m.group(3)}"' + (f' style="width:{m.group(2)}"' if m.group(2) else "") + ">", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", t)
    return t


def convert(md):
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        l = lines[i]
        if not l.strip():
            i += 1
        elif l.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append("<pre>" + html.escape("\n".join(lines[i + 1:j])) + "</pre>")
            i = j + 1
        elif l.startswith("#"):
            n = len(l) - len(l.lstrip("#"))
            out.append(f"<h{n}>{inline(l[n:].strip())}</h{n}>")
            i += 1
        elif l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            body = [r for k, r in enumerate(rows) if not (k == 1 and all(set(c) <= set("-: ") for c in r))]
            t = "<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in body[0]) + "</tr>"
            for r in body[1:]:
                t += "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>"
            out.append(t + "</table>")
        elif re.match(r"^(\d+\.|-)\s", l):
            tag = "ol" if l[0].isdigit() else "ul"
            items = []
            while i < len(lines) and re.match(r"^(\d+\.|-)\s", lines[i]):
                items.append(re.sub(r"^(\d+\.|-)\s+", "", lines[i]))
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||```|(\d+\.|-)\s)", lines[i]):
                para.append(lines[i])
                i += 1
            text = " ".join(para)
            cls = ' class="cap"' if text.startswith(("*Figure", "*Table")) else ' class="fig"' if text.startswith("![") else ' class="sub"' if re.fullmatch(r"\*\*[^*]+\*\*", text) else ""
            out.append(f"<p{cls}>{inline(text)}</p>")
    return "\n".join(out)


def main():
    md = open(os.path.join(HERE, "report.md"), encoding="utf-8").read()
    doc = f"<!doctype html><html><head><meta charset='utf-8'><title>CS 441 Final Project</title><style>{CSS}</style></head><body>{convert(md)}</body></html>"
    hp = os.path.join(HERE, "report.html")
    open(hp, "w", encoding="utf-8").write(doc)
    pdf = os.path.join(HERE, "report.pdf")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    "file:///" + hp.replace("\\", "/")], check=True, capture_output=True, timeout=120)
    print("wrote", hp, "and", pdf, os.path.getsize(pdf), "bytes")


if __name__ == "__main__":
    main()
