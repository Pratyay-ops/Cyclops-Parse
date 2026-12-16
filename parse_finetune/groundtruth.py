"""Read section-tree ground truth: headings, body paragraphs and tables.

Format: {"section_objects": [{"heading", "content", "tables": [{"html_content"}], "children": [...]}, ...]}.
Sub-sections live in `children`, nested to any depth; a few sections appear both at the top level and under a
parent, so each section_id is read once.
"""
import ast
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

TOK = re.compile(r"\w+", re.UNICODE)
NUMBERING = re.compile(r"^(\d+|[ivxlcdm]+|[a-z])$")


def toks(s: str) -> list[str]:
    s = unicodedata.normalize("NFKC", s or "").lower().replace("’", "'").replace("‘", "'")
    return TOK.findall(s)


def key(s: str) -> str:
    return " ".join(toks(s))


def heading_key(s: str) -> str:
    """'1.2.3 Study Design' and 'Study Design' give the same key."""
    t = toks(s)
    while t and NUMBERING.match(t[0]):
        t = t[1:]
    return " ".join(t)


def walk(sections, seen=None):
    seen = set() if seen is None else seen
    for s in sections or []:
        sid = s.get("section_id")
        if sid and sid in seen:
            continue
        if sid:
            seen.add(sid)
        yield s
        children = s.get("children") or []
        if children and isinstance(children[0], dict):
            yield from walk(children, seen)


def _tables(value) -> list[dict]:
    if isinstance(value, str):
        value = ast.literal_eval(value) if value.strip() else []
    return [t for t in value or [] if isinstance(t, dict)]


@dataclass
class GroundTruth:
    sections: list[dict]
    headings: list[str]
    paragraphs: list[str]
    tables: list[str]          # HTML of each table, in document order

    @property
    def body_text(self) -> str:
        """Headings and paragraphs, without tables (the scorer's 'text')."""
        parts = []
        for s in self.sections:
            if (s.get("heading") or "").strip():
                parts.append(s["heading"].strip())
            if s.get("content"):
                parts.append(s["content"])
        return "\n".join(parts)


def load(path: str | Path) -> GroundTruth:
    doc = json.load(open(path))
    sections = list(walk(doc.get("section_objects") or []))
    headings, paragraphs, tables = [], [], []
    for s in sections:
        h = (s.get("heading") or "").strip()
        if h:
            headings.append(h)
        for para in (s.get("content") or "").split("\n"):
            if para.strip():
                paragraphs.append(para.strip())
        tables.extend(t.get("html_content") or "" for t in _tables(s.get("tables")))
    return GroundTruth(sections, headings, paragraphs, [t for t in tables if t])
