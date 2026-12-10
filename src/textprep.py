"""Text cleaning shared by every model, plus the MIMIC section filter ("views")."""
import re

# Section headers of a MIMIC-IV discharge summary, in the order they usually appear.
HEADERS = [
    "chief complaint", "major surgical or invasive procedure", "history of present illness",
    "past medical history", "social history", "family history", "physical exam",
    "pertinent results", "brief hospital course", "medications on admission",
    "discharge medications", "discharge disposition", "facility", "discharge diagnosis",
    "discharge condition", "discharge instructions", "followup instructions",
]
# Sections that read like the body of a case report: the story of the patient, not the
# administrative header, the medication lists, the coded-looking diagnosis list or the
# boilerplate instructions.
NARRATIVE = {
    "chief complaint", "major surgical or invasive procedure", "history of present illness",
    "past medical history", "social history", "family history", "physical exam",
    "pertinent results", "brief hospital course",
}
_HEADER_RE = re.compile(r"^[ \t]*(" + "|".join(re.escape(h) for h in HEADERS) + r")[ \t]*:", re.I | re.M)
_BLANK_RE = re.compile(r"_{2,}")
_WS_RE = re.compile(r"\s+")


def clean(text: str) -> str:
    """Drop MIMIC's de-identification blanks (___) and collapse whitespace."""
    return _WS_RE.sub(" ", _BLANK_RE.sub(" ", text)).strip()


def sections(text: str):
    """Split a discharge summary into (header, body) pairs; text before the first header is 'preamble'."""
    out, last, name = [], 0, "preamble"
    for m in _HEADER_RE.finditer(text):
        out.append((name, text[last:m.start()]))
        name, last = m.group(1).lower(), m.start()
    out.append((name, text[last:]))
    return out


def narrative_only(text: str) -> str:
    """Keep only the narrative sections. A text with no MIMIC headers (a case report) is returned whole."""
    secs = sections(text)
    if len(secs) == 1:
        return text
    kept = [body for name, body in secs if name in NARRATIVE]
    return "\n".join(kept) if kept else text


def view(text: str, which: str = "full") -> str:
    if which == "full":
        return clean(text)
    if which == "narrative":
        return clean(narrative_only(text))
    raise ValueError(which)
