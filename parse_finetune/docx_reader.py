"""Read DOCX files natively into the section-tree format, with learned heading detection and depth.

A DOCX file holds its text, tables and paragraph formatting exactly, so for DOCX inputs this reader replaces page
parsing: body paragraphs and tables come straight from the file in document order (running headers, footers and
table-of-contents fields are not body content). Only half of real headings use Word heading styles, so headings are
found by a gradient-boosted classifier over each paragraph's formatting and its neighbours' (style and outline level,
bold, size rank, capitals, centring, keep-with-next, page break before, spacing, typed and automatic numbering
depth, length, punctuation, position), optionally with the page route's heading cue: the file rendered to PDF and
read by the page parser and the document structure model, a paragraph is cued when its text matches a heading that
route found (fuzzy ratio >= CUE_MATCH). Each heading is placed
in the tree by rules (rule_depths): typed numbering, automatic numbering level, outline level, size rank, else the
level of an earlier heading that looks the same. A learned depth classifier is kept for comparison (depth_mode
"learned") but places headings worse in cross-validation. Labels come from aligning paragraphs to the ground-truth
tree; table-of-contents lines are never labelled headings. Documents whose labels follow the target convention can
be weighted up in training (--prefer).

Needs python-docx and scikit-learn (the `docx` extra).

Usage:
  python -m parse_finetune.docx_reader train --dataset DATASET --docs train_docs.txt --out docx_model.pkl \
      [--prefer independent_docs.txt] [--visual WORK/docstruct/blocks.jsonl [--visual-pred PRED.jsonl]]
  --visual takes the page route's blocks of the rendered files; with --visual-pred (structure model predictions,
  out-of-sample for training documents) the cue is the blocks predicted as headings, else the parser's heading classes.
  python -m parse_finetune.docx_reader read --model docx_model.pkl --docx FILE.docx [...] --out-dir trees/
  python -m parse_finetune.docx_reader score --dataset DATASET --model docx_model.pkl --docs docs.txt
"""
import argparse
import csv
import json
import pickle
import re
import statistics as st
from collections import Counter
from pathlib import Path

import docx
import numpy as np
from docx.oxml.ns import qn
from rapidfuzz import fuzz, process

from . import groundtruth as G
from .docstruct import gt_tree, hierarchy_scores, strip_numbering
from .pages import doc_id

NUM_TEXT = re.compile(r"^\s*((?:\d+\.)*\d+|[A-Z](?:\.\d+)*)[.)]?\s+\S")
TOC_LINE = re.compile(r"(\t\s*\d+\s*$)|(\.{4,}\s*\d+\s*$)|(…+\s*\d+\s*$)")   # "Safety Evaluation<tab>4"
HEADING_MATCH = 90
CUE_MATCH = 85      # the page route's headings are matched to paragraphs as the heading score matches headings
MAX_DEPTH = 5


# ------------------------------------------------------------------------------------------------ reading
def _outline(p) -> int | None:
    def lvl(pPr):
        if pPr is None:
            return None
        o = pPr.find(qn("w:outlineLvl"))
        return int(o.get(qn("w:val"))) if o is not None else None
    v = lvl(p._p.pPr)
    s, n = p.style, 0
    while v is None and s is not None and n < 10:
        name = (s.name or "").lower()
        m = re.match(r"heading\s*(\d)", name)
        v = (int(m.group(1)) - 1) if m else (0 if name == "title" else lvl(s.element.pPr))
        s, n = s.base_style, n + 1
    return v if v is not None and v < 9 else None


def _ppr_flag(p, tag) -> bool:
    for pPr in (p._p.pPr, p.style.element.pPr if p.style is not None else None):
        if pPr is not None and pPr.find(qn(tag)) is not None:
            return True
    return False


def _table_grid(t) -> list[list[str]]:
    rows = []
    for r in t.rows:
        cells, last = [], None
        for c in r.cells:
            if last is not None and c._tc is last:
                continue
            last = c._tc
            cells.append(c.text.strip())
        rows.append(cells)
    return rows


def read_items(path: str | Path) -> list[dict]:
    """Paragraphs (with formatting cues) and tables, in body order; empty and table-of-contents paragraphs skipped."""
    d = docx.Document(path)
    sizes = Counter(r.font.size.pt for p in d.paragraphs for r in p.runs if r.font.size and r.text.strip())
    body = sizes.most_common(1)[0][0] if sizes else 0.0
    bigger = sorted({s for s in sizes if body and s > body + 0.5}, reverse=True)
    items = []
    for el in d.element.body.iterchildren():
        tag = el.tag.split("}")[1]
        if tag == "tbl":
            items.append({"kind": "table", "grid": _table_grid(docx.table.Table(el, d))})
            continue
        if tag != "p":
            continue
        p = docx.text.paragraph.Paragraph(el, d)
        text = p.text.strip()
        sname = (p.style.name or "").lower() if p.style is not None else ""
        if not text or sname.startswith("toc") or sname.startswith("table of contents"):
            continue
        runs = [r for r in p.runs if r.text.strip()]
        sty = p.style
        def style_has(attr):
            return bool(sty is not None and getattr(sty.font, attr))
        bold = bool(runs) and all(bool(r.bold) or bool(r.style is not None and r.style.font.bold) or style_has("bold")
                                  for r in runs)
        italic = bool(runs) and all(bool(r.italic) or style_has("italic") for r in runs)
        under = bool(runs) and all(bool(r.underline) or style_has("underline") for r in runs)
        rs = [r.font.size.pt for r in runs if r.font.size]
        if not rs and sty is not None and sty.font.size:
            rs = [sty.font.size.pt]
        size = max(rs) if rs else body
        ilvl = None
        pPr = p._p.pPr
        if pPr is not None and pPr.find(qn("w:numPr")) is not None:
            il = pPr.find(qn("w:numPr")).find(qn("w:ilvl"))
            ilvl = int(il.get(qn("w:val"))) if il is not None else 0
        m = NUM_TEXT.match(text)
        alpha = sum(c.isalpha() for c in text)
        pf = p.paragraph_format
        items.append({
            "kind": "para", "text": text, "style": sname, "outline": _outline(p), "bold": bold, "italic": italic,
            "underline": under, "size": size, "size_rel": (size - body) if body else 0.0,
            "size_rank": (bigger.index(size) + 1) if size in bigger else 0,
            "caps": alpha > 3 and sum(c.isupper() for c in text) > 0.7 * alpha,
            "centered": pf.alignment is not None and int(pf.alignment) == 1,
            "keep_next": _ppr_flag(p, "w:keepNext"), "page_break": _ppr_flag(p, "w:pageBreakBefore"),
            "space_before": (pf.space_before.pt if pf.space_before else 0.0),
            "ilvl": ilvl, "num_depth": (m.group(1).count(".") + 1) if m else 0,
            "n_chars": len(text), "n_words": len(text.split()),
            "ends_punct": text.endswith((".", ":", ";", ",")), "starts_lower": text[:1].islower(),
        })
    return items


# ------------------------------------------------------------------------------------------------ features
def _own(it: dict, visual: bool) -> list[float]:
    if it["kind"] != "para":
        return [0.0] * 23 + [1.0]
    return [float(it["outline"] is not None), float(it["outline"] if it["outline"] is not None else -1),
            float("heading" in it["style"] or it["style"] == "title"), float("list" in it["style"]),
            float(it["bold"]), float(it["italic"]), float(it["underline"]), it["size_rel"], float(it["size_rank"]),
            float(it["caps"]), float(it["centered"]), float(it["keep_next"]), float(it["page_break"]),
            min(it["space_before"], 48.0) / 12, float(it["ilvl"] is not None),
            float(it["ilvl"] if it["ilvl"] is not None else -1),
            float(it["num_depth"]), min(it["n_chars"], 400) / 100, min(it["n_words"], 60) / 10, float(it["ends_punct"]),
            float(it["starts_lower"]), float(it["n_chars"] < 120 and not it["ends_punct"]), float(visual), 0.0]


def cued(items: list[dict], cue_keys) -> list[bool]:
    """Paragraphs whose text matches one of the page route's heading keys."""
    keys = [k for k in (cue_keys or ()) if k]
    out = []
    for it in items:
        k = G.heading_key(it["text"]) if it["kind"] == "para" else ""
        out.append(bool(k and keys and process.extractOne(k, keys, scorer=fuzz.ratio, score_cutoff=CUE_MATCH)))
    return out


def features(items: list[dict], visual_keys=None) -> np.ndarray:
    """visual_keys: the page route's heading keys for this document (a model trained with the cue needs them)."""
    vis = cued(items, visual_keys) if visual_keys is not None else [False] * len(items)
    own = [_own(it, v) for it, v in zip(items, vis)]
    pad = [0.0] * len(own[0]) if own else []
    n = len(items)
    rows = []
    for i in range(n):
        rows.append(own[i] + (own[i - 1] if i else pad) + (own[i + 1] if i + 1 < n else pad) + [i / max(n - 1, 1)])
    return np.asarray(rows, dtype=np.float32)


def labels(items: list[dict], gt_path) -> tuple[list[int], list[int]]:
    """Heading flag and ground-truth depth per item (headings matched in document order)."""
    heads = gt_tree(gt_path)["headings"]
    keys = [h["key"] for h in heads]
    is_h, depth, last = [], [], -1
    for it in items:
        if it["kind"] != "para" or not keys or TOC_LINE.search(it["text"]):   # a contents line is not the heading
            is_h.append(0)
            depth.append(0)
            continue
        hk = G.heading_key(it["text"])
        idx = None
        if hk and len(hk) < 200:
            lo, hi = max(0, last - 2), min(len(keys), last + 40)
            m = process.extractOne(hk, keys[lo:hi], scorer=fuzz.ratio, score_cutoff=HEADING_MATCH)
            idx = (m[2] + lo) if m else None
        if idx is None:
            is_h.append(0)
            depth.append(0)
            continue
        last = idx
        is_h.append(1)
        depth.append(min(heads[idx]["depth"], MAX_DEPTH - 1))
    return is_h, depth


# ------------------------------------------------------------------------------------------------ tree
def assemble(items: list[dict], is_head: list[int], depth: list[int]) -> dict:
    root = {"section_id": "root", "heading": "", "content": [], "tables": [], "children": []}
    stack = [(-1, root)]
    n = 0
    for it, h, dp in zip(items, is_head, depth):
        if it["kind"] == "table":
            rows = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in it["grid"])
            html = "<table>" + rows + "</table>"
            stack[-1][1]["tables"].append({"html_content": html})
        elif h:
            while len(stack) > 1 and stack[-1][0] >= dp:
                stack.pop()
            n += 1
            sec = {"section_id": f"s{n}", "heading": strip_numbering(it["text"]), "content": [], "tables": [],
                   "children": []}
            stack[-1][1]["children"].append(sec)
            stack.append((dp, sec))
        else:
            stack[-1][1]["content"].append(it["text"])

    def fin(s):
        return {"section_id": s["section_id"], "heading": s["heading"], "content": "\n".join(s["content"]),
                "tables": s["tables"], "children": [fin(c) for c in s["children"]]}
    r = fin(root)
    return {"section_objects": ([r] if (r["content"] or r["tables"]) else []) + r["children"]}


def signature(it: dict) -> tuple:
    """What a heading looks like: headings that look alike sit at the same level."""
    return (bool(it["bold"]), bool(it["italic"]), bool(it["underline"]), round(it["size_rel"]), bool(it["caps"]),
            bool(it["centered"]), it["style"] if ("heading" in it["style"] or it["style"] == "title") else "")


def rule_depths(items: list[dict], is_head: list[int]) -> list[int]:
    """Depth of each heading from typed numbering ("1.2.3"), then the automatic numbering level, then Word's outline
    level, then font-size rank. A heading with none of these takes the depth of the first earlier heading that looks
    the same (signature), or else goes one level below the current section. Numbering comes before the outline
    level because excerpted documents often style every heading "Heading 1" while their numbering keeps the levels."""
    out, current, seen = [], -1, {}
    for it, h in zip(items, is_head):
        if not h:
            out.append(0)
            continue
        sig = signature(it)
        if it["num_depth"]:
            d = it["num_depth"] - 1
        elif it["ilvl"] is not None:
            d = it["ilvl"]
        elif it["outline"] is not None:
            d = it["outline"]
        elif it["size_rank"]:
            d = it["size_rank"] - 1
        else:
            d = seen.get(sig, current + 1)
        d = max(0, min(d, MAX_DEPTH - 1))
        seen.setdefault(sig, d)
        out.append(d)
        current = d
    return out


# ------------------------------------------------------------------------------------------------ model
class DocxModel:
    def __init__(self):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.head = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                   l2_regularization=1.0, random_state=20261215)
        self.depth = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                    l2_regularization=1.0, random_state=20261215)
        self.threshold = 0.5
        self.uses_visual = False

    def fit(self, docs: list[tuple[np.ndarray, list[int], list[int]]], weights: list[float] | None = None):
        X = np.concatenate([d[0] for d in docs])
        y = np.concatenate([d[1] for d in docs])
        w = np.concatenate([np.full(len(d[1]), wt) for d, wt in zip(docs, weights or [1.0] * len(docs))])
        self.head.fit(X, y, sample_weight=w)
        hm = y == 1
        self.depth.fit(X[hm], np.concatenate([d[2] for d in docs])[hm], sample_weight=w[hm])
        return self

    def save(self, path) -> None:
        """A plain dict of the scikit-learn estimators, so loading does not depend on how this module was run."""
        state = {"format": "docx_reader/1", "head": self.head, "depth": self.depth, "threshold": self.threshold,
                 "uses_visual": self.uses_visual, "depth_mode": getattr(self, "depth_mode", "rules")}
        with open(path, "wb") as fh:
            pickle.dump(state, fh)

    @classmethod
    def load(cls, path) -> "DocxModel":
        with open(path, "rb") as fh:
            state = pickle.load(fh)   # only load model files you trust: pickle runs code
        if not isinstance(state, dict):
            return state
        m = cls.__new__(cls)
        m.head, m.depth, m.threshold = state["head"], state["depth"], state["threshold"]
        m.uses_visual, m.depth_mode = state["uses_visual"], state.get("depth_mode", "rules")
        return m

    def predict(self, X: np.ndarray, items: list[dict]) -> tuple[list[int], list[int]]:
        if len(X) == 0:
            return [], []
        ph = self.head.predict_proba(X)[:, 1]
        is_h = [int(p >= self.threshold and it["kind"] == "para") for p, it in zip(ph, items)]
        if getattr(self, "depth_mode", "rules") == "learned":
            return is_h, self.depth.predict(X).astype(int).tolist()
        return is_h, rule_depths(items, is_h)


def _visual(path: str | None, pred: str | None = None) -> dict:
    """The page route's heading keys per document: blocks predicted as headings (pred), else heading classes."""
    out = {}
    if path:
        roles = None
        if pred:
            with open(pred) as fh:
                roles = {r["doc_id"]: r["role"] for r in map(json.loads, fh)}
        for line in open(path):
            r = json.loads(line)
            if roles is not None:
                if r["doc_id"] not in roles:
                    continue
                keep = [role == "heading" for role in roles[r["doc_id"]]]
            else:
                keep = [b["cls"] in ("Title", "Section-header") for b in r["blocks"]]
            out[r["doc_id"]] = {G.heading_key(b["text"]) for b, k in zip(r["blocks"], keep) if k}
    return out


def _manifest(dataset: Path) -> dict:
    return {doc_id(m): m for m in csv.DictReader(open(dataset / "manifest.csv", newline=""))}


def _read_list(path):
    return [line.strip() for line in open(path) if line.strip() and not line.startswith("#")]


def train(args) -> None:
    ds = Path(args.dataset)
    man, vis = _manifest(ds), _visual(args.visual, args.visual_pred)
    preferred = set(_read_list(args.prefer)) if args.prefer else set()
    docs, weights = [], []
    for did in _read_list(args.docs):
        m = man.get(did)
        if not m or m["source_ext"] != ".docx":
            continue
        items = read_items(ds / m["file_source"])
        h, dp = labels(items, ds / m["file_ground_truth"])
        docs.append((features(items, vis.get(did, set()) if args.visual else None), h, dp))
        weights.append(args.prefer_weight if did in preferred else 1.0)
    model = DocxModel().fit(docs, weights)
    model.uses_visual = bool(args.visual)
    model.save(args.out)
    print(f"trained on {len(docs)} DOCX documents, {sum(sum(d[1]) for d in docs)} headings -> {args.out}")


def score(args) -> None:
    from .evaluate import from_sections, score as score_doc
    ds = Path(args.dataset)
    man, vis = _manifest(ds), _visual(args.visual, args.visual_pred)
    model = DocxModel.load(args.model)
    rows = []
    for did in _read_list(args.docs):
        m = man.get(did)
        if not m or m["source_ext"] != ".docx":
            continue
        items = read_items(ds / m["file_source"])
        h, dp = model.predict(features(items, vis.get(did, set()) if model.uses_visual else None), items)
        tree = assemble(items, h, dp)
        gt_doc = json.load(open(ds / m["file_ground_truth"]))
        gt = from_sections(gt_doc)
        srcs = {"docx_model": tree}
        ref = [c for c in m if c.startswith("file_") and c.endswith("_output") and m[c]]
        if ref:
            srcs["reference"] = json.load(open(ds / m[ref[0]]))
        for n, doc in srcs.items():
            rows.append({"doc_id": did, "source": n, **score_doc(gt, from_sections(doc)),
                         **hierarchy_scores(gt_doc, doc)})
        if args.out_dir:
            Path(args.out_dir).mkdir(parents=True, exist_ok=True)
            json.dump(tree, open(Path(args.out_dir) / f"{did}.json", "w"), ensure_ascii=False)
    if args.rows:
        json.dump(rows, open(args.rows, "w"))
    M = ("text_sim", "word_f1", "heading_f1", "table_cell_f1", "tree_f1")
    print(f"{len({r['doc_id'] for r in rows})} DOCX documents")
    for n in ("docx_model", "reference"):
        means = [st.mean([r[k] for r in rows if r["source"] == n and k in r and r[k] == r[k]] or [float("nan")])
                 for k in M]
        print(n.ljust(12) + "".join(f"{v:10.4f}" for v in means))


def read(args) -> None:
    model = DocxModel.load(args.model)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in args.docx:
        items = read_items(f)
        h, dp = model.predict(features(items, None), items)
        json.dump(assemble(items, h, dp), open(out / (Path(f).stem + ".json"), "w"), ensure_ascii=False, indent=1)
    print(f"{len(args.docx)} section trees -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dataset", required=True)
    t.add_argument("--docs", required=True)
    t.add_argument("--visual", help="page-route blocks of the rendered files (docstruct blocks output)")
    t.add_argument("--visual-pred", help="structure model predictions for those blocks: cue = predicted headings")
    t.add_argument("--prefer", help="documents whose labels follow the target convention (e.g. the independently "
                                    "labelled ones); their paragraphs get --prefer-weight")
    t.add_argument("--prefer-weight", type=float, default=3.0)
    t.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--dataset", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--docs", required=True)
    s.add_argument("--visual")
    s.add_argument("--visual-pred")
    s.add_argument("--rows")
    s.add_argument("--out-dir")
    r = sub.add_parser("read")
    r.add_argument("--model", required=True)
    r.add_argument("--docx", nargs="+", required=True)
    r.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    {"train": train, "score": score, "read": read}[args.cmd](args)


if __name__ == "__main__":
    main()
