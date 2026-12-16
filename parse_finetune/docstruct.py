"""Document structure on top of a page-level parser: block extraction, labels from section-tree ground truth,
assembly of predictions into a section tree, and a hierarchy metric.

Nemotron Parse reads one page at a time, so a paragraph or table that crosses a page break comes back as two blocks,
running headers and footers sit between them, and headings carry no level. A document-level model
(docstruct_model.py) reads every block of a document at once and predicts, per block:
  role    drop (running header/footer, page number, noise) | heading | body | table
  merge   whether a body or table block continues the previous kept block of the same role
  parent  for a heading, which earlier heading it belongs under (or the document root)
This module produces its inputs and training labels and turns its predictions back into a section tree in the
ground-truth format, which evaluate.py scores like any other reader.

Labels come from aligning blocks to the ground truth: headings by fuzzy match of their numbering-free text, body
blocks to the paragraph that contains them (two consecutive blocks inside one paragraph means a split), tables by
shared cells (two consecutive table blocks matching one table means a split).

Usage (training data, with ground truth):
  python -m parse_finetune.docstruct blocks --dataset DATASET --work WORK --model-dir MODEL \
      --preds WORK/preds/base_35.jsonl --out WORK/docstruct/blocks.jsonl
Usage (new documents: page predictions in, one section tree per document out):
  python -m parse_finetune.docstruct blocks --model-dir MODEL --preds preds.jsonl --out blocks.jsonl
  python -m parse_finetune.docstruct_model embed --blocks blocks.jsonl --encoder ENCODER --out emb.npz
  python -m parse_finetune.docstruct_model predict --blocks blocks.jsonl --emb emb.npz --model docstruct.pt --out pred.jsonl
  python -m parse_finetune.docstruct assemble --blocks blocks.jsonl --pred pred.jsonl --out-dir trees/
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz import fuzz, process

from . import groundtruth as G
from . import tablefmt as T
from .blocks import parse, plain_text
from .nvidia import postprocessing
from .pages import doc_id

ROLES = ("drop", "heading", "body", "table")
HEADING_MATCH = 90       # fuzz.ratio on numbering-free heading text (evaluate.py uses the same cut-off)
PARA_MATCH = 90          # fuzz.partial_ratio of a body block inside a paragraph
MIN_PARA_CHARS = 12      # shorter blocks are too ambiguous to place in a paragraph
TABLE_MATCH = 0.5        # share of a table block's cells found in a ground-truth table
NUMBER_RE = re.compile(r"^\s*((?:\d+\.)*\d+|[A-Z]\.(?:\d+\.?)*|[ivxlcdm]+\.|[a-z]\))[\s.)]")
TABLE_DIV = re.compile(r"^<div data-asset-type=")
HEAD_NUMBER = re.compile(r"^\s*(?:(?:\d{1,3}\.)*\d{1,3}\.?|[A-Z]\.(?:\d+\.?)*|[IVXLC]+\.)\s+(?=\S)")
CHART_KEEP = re.compile(r"^\s*(title|note|caption)\s*:\s*(.*)$")
CHART_LABEL = re.compile(r"^\s*annotation\s*:.*?\blabel=(.*)$")


def strip_numbering(heading: str) -> str:
    """'8.3.1 Physical Examinations' -> 'Physical Examinations': section trees keep the number apart from the
    heading text (the ground truth's section_number), so a number in the heading would count as extra words."""
    out = heading.strip()
    while (m := HEAD_NUMBER.match(out)) and m.end() < len(out):
        out = out[m.end():]
    return out


def chart_text(raw: str) -> str:
    """A chart block's readable text: its title, notes and callout labels, not the plotted data series."""
    keep = []
    for line in (raw or "").split("\n"):
        m = CHART_KEEP.match(line) or CHART_LABEL.match(line)
        if m:
            keep.append(m.group(m.lastindex).replace("\\;", ";").strip())
    return "\n".join(t for t in keep if t)


# ------------------------------------------------------------------------------------------------ ground truth
def gt_tree(path: str | Path) -> dict:
    """Headings with depth and parent (index into headings, -1 = root), paragraphs and tables with their section."""
    doc = json.load(open(path))
    headings, paragraphs, tables = [], [], []
    seen = set()

    def visit(sections, depth, parent):
        for s in sections or []:
            if not isinstance(s, dict):
                continue
            sid = s.get("section_id")
            if sid and sid in seen:
                continue
            if sid:
                seen.add(sid)
            h = (s.get("heading") or "").strip()
            me = parent
            if h:
                headings.append({"text": h, "key": G.heading_key(h), "depth": depth, "parent": parent})
                me = len(headings) - 1
            for line in (s.get("content") or "").split("\n"):
                if line.strip() and not TABLE_DIV.match(line.strip()):
                    paragraphs.append({"text": line.strip(), "key": G.key(line), "section": me})
            for t in G._tables(s.get("tables")):
                html = t.get("html_content") or ""
                if html:
                    cells = Counter(k for row in T.html_to_grid(html) for c in row if (k := G.key(c["text"])))
                    tables.append({"cells": cells, "section": me})
            visit(s.get("children") if (s.get("children") and isinstance(s["children"][0], dict)) else [],
                  depth + (1 if h else 0), me)

    visit(doc.get("section_objects"), 0, -1)
    return {"headings": headings, "paragraphs": paragraphs, "tables": tables}


# ------------------------------------------------------------------------------------------------ blocks
def page_blocks(raw: str, page: int, model_dir: str) -> list[dict]:
    pp = postprocessing(model_dir)
    out = []
    for b in parse(raw or "", model_dir):
        rec = {"page": page, "cls": b.cls, "box": [round(v, 4) for v in (b.x0, b.y0, b.x1, b.y1)],
               "raw": b.text}
        if b.cls == "Table":
            grid = T.html_to_grid(pp.postprocess_text(b.text, cls="Table", table_format="HTML"))
            rec["grid"] = [[c["text"] for c in row] for row in grid]
            rec["text"] = " | ".join(" ".join(r) for r in rec["grid"])[:2000]
        else:
            rec["text"] = plain_text(b, model_dir)
        out.append(rec)
    return out


def features_text(b: dict) -> dict:
    """Cheap per-block cues the model gets besides the text embedding."""
    t = b.get("text") or ""
    m = NUMBER_RE.match(t)
    num = m.group(1) if m else ""
    return {
        "numbering_depth": (num.count(".") + 1) if num and num[0].isdigit() else (1 if num else 0),
        "numbering_kind": ("arabic" if num[:1].isdigit() else "letter" if num[:1].isalpha() else "") if num else "",
        "starts_lower": bool(t[:1].islower()),
        "ends_punct": t.rstrip()[-1:] in ".:;!?" if t.strip() else False,
        "bold": (b.get("raw") or "").lstrip().startswith("**"),
        "upper_ratio": round(sum(ch.isupper() for ch in t) / max(1, sum(ch.isalpha() for ch in t)), 3),
        "n_chars": len(t),
        "n_cols": max((len(r) for r in b.get("grid") or []), default=0),
    }


# ------------------------------------------------------------------------------------------------ alignment
def align(blocks: list[dict], gt: dict) -> None:
    """Add role / merge / gt_heading / gt_para / gt_table labels to each block, in place."""
    heads = gt["headings"]
    head_keys = [h["key"] for h in heads]
    paras = gt["paragraphs"]
    para_keys = [p["key"] for p in paras]
    used_heads = set()
    last_para = 0
    last_head = -1
    gt_words = Counter(w for p in paras for w in p["key"].split())
    gt_words.update(w for h in heads for w in h["key"].split())
    for t in gt["tables"]:
        gt_words.update(w for c in t["cells"] for w in c.split())
    for b in blocks:
        b.update(role="drop", merge=0, gt_heading=-1, gt_para=-1, gt_table=-1)
        key = G.key(b["text"])
        if b["cls"] in ("Page-header", "Page-footer") or not key:
            continue
        if b["cls"] == "Table":
            cells = Counter(k for row in b.get("grid") or [] for c in row if (k := G.key(c)))
            if cells:
                best = max(range(len(gt["tables"])), default=-1,
                           key=lambda i: sum((cells & gt["tables"][i]["cells"]).values()))
                if best >= 0 and sum((cells & gt["tables"][best]["cells"]).values()) / sum(cells.values()) >= TABLE_MATCH:
                    b.update(role="table", gt_table=best)
            if b["role"] == "drop":
                # no matching ground-truth table: drop it when its words are mostly absent from the ground truth
                # (form layouts and decorations the ground truth leaves out), else keep it a table, never merged
                words = [w for c in cells for w in c.split()]
                found = sum(1 for w in words if w in gt_words) / len(words) if words else 0.0
                b["role"] = "table" if found >= 0.5 else "drop"
            continue
        hk = G.heading_key(b["text"])
        if b["cls"] != "TOC" and hk and len(hk) < 200 and head_keys:
            # headings come in document order: look a little behind and well ahead of the last match first; a
            # jump elsewhere needs a closer match and an unused heading (a table of contents repeats every heading)
            lo, hi = max(0, last_head - 2), min(len(head_keys), last_head + 40)
            m = process.extractOne(hk, head_keys[lo:hi], scorer=fuzz.ratio, score_cutoff=HEADING_MATCH)
            idx = (m[2] + lo) if m else None
            if idx is None:
                m = process.extractOne(hk, head_keys, scorer=fuzz.ratio, score_cutoff=95)
                idx = m[2] if m and m[2] not in used_heads else None
            if idx is not None and (idx not in used_heads or b["cls"] in ("Title", "Section-header")):
                b.update(role="heading", gt_heading=idx)
                used_heads.add(idx)
                last_head = idx
                continue
        if len(key) >= MIN_PARA_CHARS and para_keys:
            lo, hi = max(0, last_para - 3), min(len(para_keys), last_para + 80)
            m = process.extractOne(key, para_keys[lo:hi], scorer=fuzz.partial_ratio, score_cutoff=PARA_MATCH)
            idx = (m[2] + lo) if m else None
            if idx is None:
                m = process.extractOne(key, para_keys, scorer=fuzz.partial_ratio, score_cutoff=PARA_MATCH)
                idx = m[2] if m else None
            if idx is not None:
                b.update(role="body", gt_para=idx)
                last_para = idx
                continue
        # unmatched text: a table of contents the ground truth leaves out, a running header/footer the parser
        # called Text, or noise at the page edge, is dropped; anything else stays body
        y0, y1 = b["box"][1], b["box"][3]
        b["role"] = "drop" if (b["cls"] == "TOC" or y1 <= 0.1 or y0 >= 0.9) else "body"
    # merges: a kept block continues the previous kept block of the same role and the same ground-truth item
    prev = None
    for b in blocks:
        if b["role"] == "drop":
            continue
        if prev is not None and b["role"] == prev["role"]:
            if b["role"] == "body" and b["gt_para"] >= 0 and b["gt_para"] == prev["gt_para"]:
                b["merge"] = 1
            elif b["role"] == "table" and b["gt_table"] >= 0 and b["gt_table"] == prev["gt_table"]:
                b["merge"] = 1
        prev = b
    # parent labels: the block that matched the ground-truth parent heading (first such block), else root (-1)
    first_block_of = {}
    for i, b in enumerate(blocks):
        if b["role"] == "heading" and b["gt_heading"] not in first_block_of:
            first_block_of[b["gt_heading"]] = i
    for i, b in enumerate(blocks):
        b["parent"] = -2  # not a heading
        if b["role"] == "heading":
            gp = heads[b["gt_heading"]]["parent"]
            b["parent"] = first_block_of.get(gp, -1) if gp >= 0 else -1
            if b["parent"] >= i:
                b["parent"] = -1
            b["depth"] = heads[b["gt_heading"]]["depth"]


# ------------------------------------------------------------------------------------------------ assembly
def assemble(blocks: list[dict], role, merge, parent, clean: bool = True) -> dict:
    """Section tree in the ground-truth format from per-block predictions (lists aligned with blocks). With clean,
    heading numbers are moved out of the heading text and charts keep only their title, notes and labels."""
    sections = {-1: {"section_id": "root", "heading": "", "content": [], "tables": [], "children": []}}
    level = {-1: -1}
    stack = [-1]              # open sections, root first: a heading may only attach to one of them, which keeps
    current = -1              # the tree's depth-first order equal to the page order
    last_kept = None          # (role, index) of the previous kept block, for merges
    for i, b in enumerate(blocks):
        r = role[i]
        if r == "drop":
            continue
        if r == "heading":
            p = parent[i] if parent[i] in sections else -1
            if p in stack:
                while stack[-1] != p:
                    stack.pop()
            else:             # parent not open: attach at the parent's level among the open sections
                while len(stack) > 1 and level[stack[-1]] >= level.get(p, -1) + 1:
                    stack.pop()
            top = stack[-1]
            head = strip_numbering(b["text"]) if clean else b["text"].strip()
            sec = {"section_id": f"s{i}", "heading": head, "content": [], "tables": [], "children": []}
            sections[i] = sec
            level[i] = level[top] + 1
            sections[top]["children"].append(sec)
            stack.append(i)
            current = i
            last_kept = ("heading", i)
            continue
        sec = sections[current]
        if r == "table":
            grid = b.get("grid") or [[b["text"]]]
            if merge[i] and last_kept and last_kept[0] == "table" and sec["tables"]:
                prev = sec["tables"][-1]
                rows = grid[1:] if grid and prev and grid[0] == prev[0] else grid   # repeated header row
                prev.extend(rows)
            else:
                sec["tables"].append([list(r) for r in grid])
            last_kept = ("table", i)
        else:
            text = chart_text(b.get("raw")) if (clean and b["cls"] == "Chart") else b["text"].strip()
            if not text:
                continue
            if merge[i] and last_kept and last_kept[0] == "body" and sec["content"]:
                sec["content"][-1] = sec["content"][-1].rstrip() + " " + text
            else:
                sec["content"].append(text)
            last_kept = ("body", i)

    def finish(sec):
        html = lambda g: "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in g) + "</table>"
        return {"section_id": sec["section_id"], "heading": sec["heading"], "content": "\n".join(sec["content"]),
                "tables": [{"html_content": html(g)} for g in sec["tables"]],
                "children": [finish(c) for c in sec["children"]]}

    root = finish(sections[-1])
    top = [root] if (root["content"] or root["tables"]) else []
    return {"section_objects": top + root["children"]}


# ------------------------------------------------------------------------------------------------ hierarchy metric
def heading_parents(doc: dict) -> list[tuple[str, str]]:
    """(heading key, parent heading key or '') for every heading of a section tree."""
    out, seen = [], set()

    def visit(sections, parent_key):
        for s in sections or []:
            if not isinstance(s, dict):
                continue
            sid = s.get("section_id")
            if sid and sid in seen:
                continue
            if sid:
                seen.add(sid)
            h = G.heading_key(s.get("heading") or "")
            if h:
                out.append((h, parent_key))
            kids = s.get("children") if (s.get("children") and isinstance(s["children"][0], dict)) else []
            visit(kids, h if h else parent_key)

    visit(doc.get("section_objects"), "")
    return out


def hierarchy_scores(gt_doc: dict, src_doc: dict) -> dict:
    """Heading F1 that also requires the right parent heading (fuzzy match on both)."""
    g, s = heading_parents(gt_doc), heading_parents(src_doc)
    if not g:
        return {}
    s_keys = [h for h, _ in s]

    def same(a, b):
        return (not a and not b) or (a and b and fuzz.ratio(a, b) >= HEADING_MATCH)

    hit = 0
    for h, p in g:
        m = process.extractOne(h, s_keys, scorer=fuzz.ratio, score_cutoff=HEADING_MATCH) if s_keys else None
        if m and same(p, s[m[2]][1]):
            hit += 1
    prec = hit / len(s) if s else 0.0
    rec = hit / len(g)
    return {"tree_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "tree_precision": prec,
            "tree_recall": rec}


# ------------------------------------------------------------------------------------------------ CLI
def build_blocks(args) -> None:
    raws = defaultdict(dict)
    for line in open(args.preds):
        r = json.loads(line)
        raws[r["doc_id"]][r["page"]] = r.get("raw") or ""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not args.dataset:   # new documents: blocks and cues only, no labels
        with open(out, "w") as fh:
            for did in raws:
                blocks = [b for page in sorted(raws[did]) for b in page_blocks(raws[did][page], page, args.model_dir)]
                for b in blocks:
                    b.update(features_text(b))
                fh.write(json.dumps({"doc_id": did, "split": "", "blocks": blocks}, ensure_ascii=False) + "\n")
        print(f"{len(raws)} documents -> {out}")
        return
    dataset = Path(args.dataset)
    manifest = list(csv.DictReader(open(dataset / "manifest.csv", newline="")))
    stats = Counter()
    with open(out, "w") as fh:
        for m in manifest:
            did = doc_id(m)
            if did not in raws:
                continue
            blocks = []
            for page in sorted(raws[did]):
                blocks.extend(page_blocks(raws[did][page], page, args.model_dir))
            gt = gt_tree(dataset / m["file_ground_truth"])
            align(blocks, gt)
            prev = None
            for b in blocks:
                b.update(features_text(b))
                stats[f"role_{b['role']}"] += 1
                if b["role"] != "drop":
                    if b["merge"]:
                        stats[f"merge_{b['role']}"] += 1
                        if prev is not None and prev["page"] != b["page"]:
                            stats[f"merge_{b['role']}_cross_page"] += 1
                    prev = b
            stats["gt_headings"] += len(gt["headings"])
            stats["gt_headings_matched"] += len({b["gt_heading"] for b in blocks if b["gt_heading"] >= 0})
            stats["gt_headings_nested"] += sum(1 for h in gt["headings"] if h["parent"] >= 0)
            stats["docs"] += 1
            fh.write(json.dumps({"doc_id": did, "split": m["split"], "client_group": m.get("client_group", ""),
                                 "blocks": blocks}, ensure_ascii=False) + "\n")
    print(json.dumps(dict(sorted(stats.items())), indent=1))


def flat(blocks: list[dict]) -> dict:
    """The page parser's output as one flat section list (what evaluate.from_raw scores), for comparison."""
    role = ["drop" if b["cls"] in ("Page-header", "Page-footer") else
            "heading" if b["cls"] in ("Title", "Section-header") else
            "table" if b["cls"] == "Table" else "body" for b in blocks]
    return assemble(blocks, role, [0] * len(blocks), [-1] * len(blocks), clean=False)


def score_docs(args) -> None:
    """Score assembled documents (oracle labels or model predictions) next to the flat parser output and v3.6."""
    from .evaluate import from_sections, score
    import statistics as st
    dataset = Path(args.dataset)
    manifest = {doc_id(m): m for m in csv.DictReader(open(dataset / "manifest.csv", newline=""))}
    preds = {}
    if args.pred:
        for line in open(args.pred):
            r = json.loads(line)
            preds[r["doc_id"]] = r
    splits = set(args.splits.split(","))
    docs_filter = None
    if args.docs_file:
        docs_filter = {l.strip() for l in open(args.docs_file) if l.strip() and not l.startswith("#")}
    rows = []
    for line in open(args.blocks):
        d = json.loads(line)
        if d["split"] not in splits or (docs_filter and d["doc_id"] not in docs_filter):
            continue
        if args.pred and d["doc_id"] not in preds:
            continue
        m = manifest[d["doc_id"]]
        gt_doc = json.load(open(dataset / m["file_ground_truth"]))
        gt = from_sections(gt_doc)
        blocks = d["blocks"]
        if args.pred:
            p = preds[d["doc_id"]]
            assembled = assemble(blocks, p["role"], p["merge"], p["parent"])
        else:
            assembled = assemble(blocks, [b["role"] for b in blocks], [b["merge"] for b in blocks],
                                 [b["parent"] if b["parent"] >= -1 else -1 for b in blocks])
        sources = {"parser_flat": flat(blocks), args.name: assembled}
        ref_cols = [c for c in m if c.startswith("file_") and c.endswith("_output") and m[c]]
        if ref_cols:   # the incumbent reader's section trees, when the manifest has them
            sources[args.reference_name] = json.load(open(dataset / m[ref_cols[0]]))
        for name, doc in sources.items():
            r = {"doc_id": d["doc_id"], "split": d["split"], "source": name, **score(gt, from_sections(doc)),
                 **hierarchy_scores(gt_doc, doc)}
            rows.append(r)
    metrics = ("text_sim", "word_f1", "heading_f1", "table_cell_f1", "tree_f1")
    names = list(dict.fromkeys(r["source"] for r in rows))
    summary = {}
    print(f"{len({r['doc_id'] for r in rows})} documents ({args.splits})")
    print(f"{'source':14s}" + "".join(f"{m:>15s}" for m in metrics))
    for n in names:
        line = f"{n:14s}"
        for m in metrics:
            v = [r[m] for r in rows if r["source"] == n and m in r]
            summary.setdefault(n, {})[m] = round(st.mean(v), 4) if v else None
            line += f"{(st.mean(v) if v else float('nan')):15.4f}"
        print(line)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"summary": summary, "rows": rows}, open(args.out, "w"), indent=1)


def assemble_docs(args) -> None:
    preds = {json.loads(l)["doc_id"]: json.loads(l) for l in open(args.pred)}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for line in open(args.blocks):
        d = json.loads(line)
        p = preds.get(d["doc_id"])
        if p is None:
            continue
        tree = assemble(d["blocks"], p["role"], p["merge"], p["parent"])
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", d["doc_id"]) + ".json"
        json.dump(tree, open(out / name, "w"), ensure_ascii=False, indent=1)
        n += 1
    print(f"{n} section trees -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("assemble", help="write one section tree per document from model predictions")
    a.add_argument("--blocks", required=True)
    a.add_argument("--pred", required=True)
    a.add_argument("--out-dir", required=True)
    b = sub.add_parser("blocks", help="document block sequences (with alignment labels when --dataset is given)")
    b.add_argument("--dataset", help="dataset folder with manifest.csv and ground truth; omit for new documents")
    b.add_argument("--work")
    b.add_argument("--model-dir", required=True)
    b.add_argument("--preds", required=True)
    b.add_argument("--out", required=True)
    s = sub.add_parser("score", help="score assembled documents (oracle labels, or --pred model predictions)")
    s.add_argument("--dataset", required=True)
    s.add_argument("--blocks", required=True)
    s.add_argument("--pred", help="jsonl {doc_id, role, merge, parent}; omit to assemble from the alignment labels")
    s.add_argument("--name", default="oracle")
    s.add_argument("--reference-name", default="reference", help="label for the manifest's file_*_output column")
    s.add_argument("--splits", default="train,validation")
    s.add_argument("--docs-file")
    s.add_argument("--out")
    args = ap.parse_args()
    {"blocks": build_blocks, "score": score_docs, "assemble": assemble_docs}[args.cmd](args)


if __name__ == "__main__":
    main()
