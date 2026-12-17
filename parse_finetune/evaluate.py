"""Score parsers against section-tree ground truth, document by document.

Every reader is reduced to the same three things before scoring: body words, headings and table cells.
  - Raw Nemotron output: Page-header/Page-footer blocks are dropped (what header/footer removal keys on);
    Title and Section-header blocks are headings; Table blocks give table cells; the rest is body text.
  - Section trees (the ground truth, or another pipeline's output): headings and content are the body;
    each table's cells are scored separately.
Metrics: text similarity (1 - normalized edit distance over word sequences), word precision/recall/F1 (multiset
overlap), heading F1 (fuzzy ratio >= 85 after leading numbering is removed), table-cell precision/recall/F1
(multiset of non-empty cell texts). Each score is left out for a document whose ground truth has nothing to score:
body-text scores for one without body text, heading F1 for one without headings, table F1 for one without tables.

Usage:
  python -m parse_finetune.evaluate --dataset DATASET --work WORK --model-dir MODEL_SNAPSHOT \
      --preds base=WORK/preds/base_35.jsonl [--preds sft=...] --splits validation,test --out WORK/eval/E0
Writes per_doc.csv and summary.json in --out.
"""
import argparse
import csv
import json
import random
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from bs4 import BeautifulSoup
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from .blocks import parse
from .groundtruth import heading_key, key, toks, walk
from .nvidia import postprocessing
from .pages import doc_id

HEADING_MATCH = 85
METRICS = ["text_sim", "word_precision", "word_recall", "word_f1", "word_f1_full", "heading_precision",
           "heading_recall", "heading_f1", "heading_text_found", "table_cell_precision", "table_cell_recall",
           "table_cell_f1"]
HEADLINE = ["text_sim", "word_f1", "heading_f1", "table_cell_f1"]


def from_sections(doc: dict) -> dict:
    headings, body, tables = [], [], []
    for s in walk(doc.get("section_objects") or []):
        h = (s.get("heading") or "").strip()
        if h:
            headings.append(h)
            body.append(h)
        if s.get("content"):
            body.append(s["content"])
        tabs = s.get("tables") or []
        if isinstance(tabs, str):
            import ast
            tabs = ast.literal_eval(tabs) if tabs.strip() else []
        for t in tabs:
            soup = BeautifulSoup((t or {}).get("html_content") or "", "html.parser")
            tables.append([c.get_text(" ", strip=True) for c in soup.find_all(["td", "th"])])
    full = body + [" ".join(c) for c in tables]
    return {"text": "\n".join(body), "full": "\n".join(full), "headings": headings, "tables": tables, "hf": None}


def from_raw(raws: list[str], model_dir: str) -> dict:
    pp = postprocessing(model_dir)
    body, headings, tables, hf = [], [], [], 0
    for raw in raws:
        for b in parse(raw, model_dir):
            if b.cls in ("Page-header", "Page-footer"):
                hf += 1
                continue
            if b.cls == "Table":
                soup = BeautifulSoup(pp.postprocess_text(b.text, cls="Table", table_format="HTML"), "html.parser")
                tables.append([c.get_text(" ", strip=True) for c in soup.find_all(["td", "th"])])
                continue
            text = pp.postprocess_text(b.text, cls=b.cls, text_format="plain")
            if b.cls in ("Title", "Section-header"):
                headings.append(text)
            body.append(text)
    full = body + [" ".join(c) for c in tables]
    return {"text": "\n".join(body), "full": "\n".join(full), "headings": headings, "tables": tables, "hf": hf}


def prf(inter: int, n_src: int, n_gt: int) -> tuple[float, float, float]:
    p = inter / n_src if n_src else 0.0
    r = inter / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score(gt: dict, src: dict) -> dict:
    g, s = toks(gt["text"]), toks(src["text"])
    gf, sf = toks(gt["full"]), toks(src["full"])
    out = {"gt_words": len(g), "src_words": len(s)}
    # Like headings and tables, body text is scored only where the ground truth has some: on a document that is all
    # table, text_sim would give 1.0 to empty output and 0 to a single word, and word_f1 0 whatever the output.
    if g:
        wp, wr, wf = prf(sum((Counter(g) & Counter(s)).values()), len(s), len(g))
        out.update({"text_sim": Levenshtein.normalized_similarity(g, s), "word_precision": wp, "word_recall": wr,
                    "word_f1": wf})
    if gf:
        out["word_f1_full"] = prf(sum((Counter(gf) & Counter(sf)).values()), len(sf), len(gf))[2]
    gh = [k for k in map(heading_key, gt["headings"]) if k]
    sh = [k for k in map(heading_key, src["headings"]) if k]
    if gh:
        hit_r = sum(1 for a in gh if sh and process.extractOne(a, sh, scorer=fuzz.ratio, score_cutoff=HEADING_MATCH))
        hit_p = sum(1 for b in sh if process.extractOne(b, gh, scorer=fuzz.ratio, score_cutoff=HEADING_MATCH))
        p, r = (hit_p / len(sh) if sh else 0.0), hit_r / len(gh)
        flat = " " + " ".join(sf) + " "
        out.update({"heading_precision": p, "heading_recall": r, "heading_f1": 2 * p * r / (p + r) if p + r else 0.0,
                    "heading_text_found": sum(1 for a in gh if f" {a} " in flat) / len(gh),
                    "gt_headings": len(gh), "src_headings": len(sh)})
    gc = Counter(k for t in gt["tables"] for c in t if (k := key(c)))
    sc = Counter(k for t in src["tables"] for c in t if (k := key(c)))
    if gc:
        tp, tr, tf = prf(sum((gc & sc).values()), sum(sc.values()), sum(gc.values()))
        out.update({"table_cell_precision": tp, "table_cell_recall": tr, "table_cell_f1": tf})
    out.update({"gt_tables": len(gt["tables"]), "src_tables": len(src["tables"])})
    if src["hf"] is not None:
        out["header_footer_blocks"] = src["hf"]
    return out


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 20261215) -> tuple[float, float]:
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(st.mean(rng.choices(values, k=len(values))) for _ in range(n))
    return round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)


def summarize(rows: list[dict], sources: list[str], baseline: str) -> dict:
    by = defaultdict(dict)  # (split, doc) -> source -> row
    for r in rows:
        by[(r["split"], r["doc_id"])][r["source"]] = r
    summary: dict = {}
    for split in sorted({k[0] for k in by}):
        docs = [v for k, v in by.items() if k[0] == split]
        block: dict = {}
        for src in sources:
            res = {}
            for m in METRICS:
                vals = [d[src][m] for d in docs if src in d and d[src].get(m) not in (None, "")]
                if vals:
                    res[m] = {"mean": round(st.mean(vals), 4), "n": len(vals), "ci95": bootstrap_ci(vals)}
            if src != baseline:
                paired = {}
                for m in HEADLINE:
                    diffs = [d[src][m] - d[baseline][m] for d in docs if src in d and baseline in d
                             and d[src].get(m) not in (None, "") and d[baseline].get(m) not in (None, "")]
                    if diffs:
                        paired[m] = {"mean_diff": round(st.mean(diffs), 4), "ci95": bootstrap_ci(diffs),
                                     "better": sum(x > 0.01 for x in diffs), "tie": sum(abs(x) <= 0.01 for x in diffs),
                                     "worse": sum(x < -0.01 for x in diffs)}
                res[f"vs_{baseline}"] = paired
            block[src] = res
        summary[split] = block
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model-dir", required=True, help="model snapshot holding NVIDIA's post-processing code")
    ap.add_argument("--preds", action="append", required=True, help="NAME=PATH of a predict.py output (repeatable)")
    ap.add_argument("--splits", default="validation,test")
    ap.add_argument("--docs-file", help="only these document ids (one per line)")
    ap.add_argument("--reference-name", default="reference", help="label for the manifest's *_output column")
    ap.add_argument("--baseline", default="reference", help="source the others are compared with")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dataset, work, out = Path(args.dataset), Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = list(csv.DictReader(open(dataset / "manifest.csv", newline="")))
    ref_cols = [c for c in manifest[0] if c.startswith("file_") and c.endswith("_output")]
    splits = set(args.splits.split(","))
    pages = defaultdict(list)
    for line in open(work / "data" / "pages.jsonl"):
        p = json.loads(line)
        pages[p["doc_id"]].append(p["page"])
    split_of = {doc_id(m): m["split"] for m in manifest}
    preds = {}
    health = {}
    for spec in args.preds:
        name, path = spec.split("=", 1)
        recs = {}
        for line in open(path):
            r = json.loads(line)
            if not r.get("error"):
                recs[(r["doc_id"], r["page"])] = r
        preds[name] = recs
        sel = [r for (d, _), r in recs.items() if split_of.get(d) in splits]
        health[name] = {"pages": len(sel), "finish_reasons": dict(Counter(r.get("finish_reason") for r in sel)),
                        "mean_completion_tokens": round(st.mean([r.get("completion_tokens") or 0 for r in sel]), 1)
                        if sel else None}

    from .predict import read_doc_list
    only = read_doc_list(args.docs_file)
    rows, skipped = [], []
    for m in manifest:
        if m["split"] not in splits:
            continue
        did = doc_id(m)
        if only is not None and did not in only:
            continue
        gt = from_sections(json.load(open(dataset / m["file_ground_truth"])))
        if ref_cols and m.get(ref_cols[0]):
            rows.append({"split": m["split"], "doc_id": did, "source": args.reference_name,
                         **score(gt, from_sections(json.load(open(dataset / m[ref_cols[0]]))))})
        for name, recs in preds.items():
            missing = [p for p in pages[did] if (did, p) not in recs]
            if missing:
                skipped.append((name, did, len(missing)))
                continue
            raws = [recs[(did, p)]["raw"] for p in sorted(pages[did])]
            rows.append({"split": m["split"], "doc_id": did, "source": name,
                         **score(gt, from_raw(raws, args.model_dir))})

    fields = ["split", "doc_id", "source"] + sorted({k for r in rows for k in r} - {"split", "doc_id", "source"})
    with open(out / "per_doc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    sources = ([args.reference_name] if ref_cols else []) + list(preds)
    summary = {"splits": summarize(rows, sources, args.baseline), "prediction_health": health,
               "skipped_incomplete_documents": skipped}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    for split, block in summary["splits"].items():
        print(f"\n== {split}")
        print(f"{'source':<14}" + "".join(f"{m:>16}" for m in HEADLINE))
        for src, res in block.items():
            print(f"{src:<14}" + "".join(f"{res[m]['mean']:>10.3f} (n={res[m]['n']:>2})" if m in res else f"{'-':>16}"
                                         for m in HEADLINE))
    if skipped:
        print(f"\nskipped {len(skipped)} documents with missing page predictions")


if __name__ == "__main__":
    main()
