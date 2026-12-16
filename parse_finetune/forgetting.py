"""Forgetting check: score models on held-out pages from NVIDIA's own Parse training data (gate G3).

The pages come from `parse_finetune.replay fetch` run on shards that no training mix uses, so they are general
documents the base model was trained to read and the fine-tuned model never saw. A fine-tuned model passes when no
metric's mean falls more than --tolerance (default 0.01, one point) below the base model's and it does not run into
the token limit more often.

Per page, against the NVIDIA annotation:
  text_sim       normalized Indel similarity of the plain text of all non-table blocks, in reading order
  word_f1        bag-of-words F1 over all text, table cells included
  table_cell_f1  F1 of normalized cell texts (pages whose annotation has a table)
  layout_f1      class-aware box F1 at IoU >= 0.5, greedy one-to-one matching
  length         1 when the output hit the token limit (output health), else 0

Usage:
  python -m parse_finetune.forgetting pages --replay WORK/data/replay_heldout --work WORK \
      --out WORK/data/replay_heldout/pages.jsonl
  (predict with: python -m parse_finetune.predict --pages that file --splits nvidia_heldout ...)
  python -m parse_finetune.forgetting score --replay WORK/data/replay_heldout --model-dir BASE_MODEL \
      --preds base=WORK/preds/heldout_base.jsonl --preds E3a_s88=... --baseline base --out WORK/eval/forgetting_E3a_s88
"""
import argparse
import csv
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Indel

from . import groundtruth as G
from . import tablefmt as T
from .blocks import Block, parse, plain_text
from .evaluate import bootstrap_ci
from .nvidia import postprocessing

SPLIT = "nvidia_heldout"
METRICS = ("text_sim", "word_f1", "table_cell_f1", "layout_f1", "length")


def pages(args) -> None:
    rep, work = Path(args.replay).resolve(), Path(args.work).resolve()
    rel = rep.relative_to(work / "data")  # predict resolves images against WORK/data
    with open(args.out, "w") as out:
        for line in open(rep / "rows.jsonl"):
            r = json.loads(line)
            out.write(json.dumps({"split": SPLIT, "doc_id": r["id"], "page": 1, "image": str(rel / r["image"])}) + "\n")
    print(f"wrote {args.out}")


def f1(a: Counter, b: Counter) -> float:
    if not a and not b:
        return 1.0
    hit = sum((a & b).values())
    if not hit:
        return 0.0
    p, r = hit / sum(b.values()), hit / sum(a.values())
    return 2 * p * r / (p + r)


def iou(a: Block, b: Block) -> float:
    ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def layout_f1(ref: list[Block], hyp: list[Block]) -> float:
    if not ref and not hyp:
        return 1.0
    pairs = sorted(((iou(r, h), i, j) for i, r in enumerate(ref) for j, h in enumerate(hyp) if r.cls == h.cls),
                   reverse=True)
    used_r, used_h, hit = set(), set(), 0
    for v, i, j in pairs:
        if v < 0.5:
            break
        if i not in used_r and j not in used_h:
            used_r.add(i)
            used_h.add(j)
            hit += 1
    if not hit:
        return 0.0
    p, r = hit / len(hyp), hit / len(ref)
    return 2 * p * r / (p + r)


def cells(blocks: list[Block], model_dir: str) -> Counter:
    pp = postprocessing(model_dir)
    out = Counter()
    for b in blocks:
        if b.cls == "Table":
            grid = T.html_to_grid(pp.postprocess_text(b.text, cls="Table", table_format="HTML"))
            out.update(k for row in grid for c in row if (k := G.key(c["text"])))
    return out


def page_scores(target: str, pred: dict, model_dir: str) -> dict:
    ref = parse(target, model_dir)
    hyp = parse(pred.get("raw") or "", model_dir)
    text = lambda bs: "\n".join(plain_text(b, model_dir) for b in bs if b.cls not in ("Table", "Picture"))
    words = lambda bs: Counter(w for b in bs if b.cls != "Picture" for w in G.toks(plain_text(b, model_dir)))
    ref_cells = cells(ref, model_dir)
    return {
        "text_sim": Indel.normalized_similarity(text(ref), text(hyp)),
        "word_f1": f1(words(ref), words(hyp)),
        "table_cell_f1": f1(ref_cells, cells(hyp, model_dir)) if ref_cells else float("nan"),
        "layout_f1": layout_f1(ref, hyp),
        "length": float(pred.get("finish_reason") == "length"),
    }


def score(args) -> None:
    rep = Path(args.replay)
    rows = {json.loads(line)["id"]: json.loads(line) for line in open(rep / "rows.jsonl")}
    names, preds = [], {}
    for spec in args.preds:
        name, path = spec.split("=", 1)
        names.append(name)
        preds[name] = {json.loads(line)["doc_id"]: json.loads(line) for line in open(path)}
    common = [i for i in rows if all(i in preds[n] and not preds[n][i].get("error") for n in names)]
    missing = len(rows) - len(common)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per = []
    for i in common:
        src = rows[i]["source"].split("/")[-1]
        for n in names:
            per.append({"id": i, "source": src, "model": n, **page_scores(rows[i]["target"], preds[n][i], args.model_dir),
                        "completion_tokens": preds[n][i].get("completion_tokens")})
    with open(out / "per_page.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)

    def agg(model: str, source: str | None) -> dict:
        sel = [r for r in per if r["model"] == model and (source is None or r["source"] == source)]
        res = {}
        for m in METRICS:
            vals = [r[m] for r in sel if not math.isnan(r[m])]
            res[m] = {"mean": round(st.mean(vals), 4) if vals else None, "n": len(vals)}
        return res

    def paired(model: str, metric: str) -> dict:
        by = {(r["id"], r["model"]): r[metric] for r in per}
        d = [by[(i, model)] - by[(i, args.baseline)] for i in common
             if not math.isnan(by[(i, model)]) and not math.isnan(by[(i, args.baseline)])]
        return {"mean_diff": round(st.mean(d), 4) if d else None, "ci95": bootstrap_ci(d), "n": len(d)}

    sources = sorted({r["source"] for r in per})
    summary = {"pages": len(common), "missing_or_failed": missing, "tolerance": args.tolerance, "models": {}}
    for n in names:
        entry = {"all": agg(n, None), "by_source": {s: agg(n, s) for s in sources}}
        if n != args.baseline:
            diffs = {m: paired(n, m) for m in METRICS}
            fails = [m for m in METRICS if m != "length" and diffs[m]["mean_diff"] is not None
                     and diffs[m]["mean_diff"] < -args.tolerance]
            if diffs["length"]["mean_diff"] and diffs["length"]["mean_diff"] > 0:
                fails.append("length")
            entry.update(vs_baseline=diffs, g3_pass=not fails, g3_failures=fails)
        summary["models"][n] = entry
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    for n in names:
        a = summary["models"][n]["all"]
        line = "  ".join(f"{m} {a[m]['mean']}" for m in METRICS)
        verdict = "" if n == args.baseline else f"  G3 {'PASS' if summary['models'][n]['g3_pass'] else 'FAIL ' + ','.join(summary['models'][n]['g3_failures'])}"
        print(f"{n:16s} {line}{verdict}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pages", help="write a predict page list for the held-out pages")
    p.add_argument("--replay", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    s = sub.add_parser("score", help="score predictions on the held-out pages")
    s.add_argument("--replay", required=True)
    s.add_argument("--model-dir", required=True)
    s.add_argument("--preds", action="append", required=True, metavar="NAME=PATH")
    s.add_argument("--baseline", default="base")
    s.add_argument("--tolerance", type=float, default=0.01)
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    pages(args) if args.cmd == "pages" else score(args)


if __name__ == "__main__":
    main()
