"""Write a dataset folder in the Nemotron Parse recipe's format from label targets.

The recipe reads train.jsonl, monitor.jsonl and test.jsonl with rows {id, image, prompt, target, context_id}.
Image paths are relative to the folder and must stay inside it, so images are hard-linked (copied when the
filesystem refuses). context_id is the document, so a document's pages never straddle two manifests.

Usage:
  python -m parse_finetune.splits --dataset DATASET --work WORK --labels WORK/data/labels_v0/targets.jsonl \
      --out WORK/data/recipe/v0 --train train --monitor validation:60 --test test [--exclude-docs ID,...]
`--monitor SPLIT:N` samples N pages from SPLIT, spread over its client groups (fixed seed).
`--changed-only` keeps only train pages whose label differs from the base model's output: an unchanged page is the base
model's own greedy output, and training on many of those sharpens the model toward its own modes (repetition loops).
Then publish the folder with the recipe (see scripts/publish_dataset.sh).
"""
import argparse
import csv
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

from .pages import doc_id

SEED = 20261215


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sample_monitor(rows: list[dict], groups: dict[str, str], n: int) -> list[dict]:
    """N pages spread round-robin over client groups (shuffled with a fixed seed)."""
    rng = random.Random(SEED)
    by_group = defaultdict(list)
    for r in rows:
        by_group[groups.get(r["doc_id"], "")].append(r)
    for g in by_group.values():
        rng.shuffle(g)
    order = sorted(by_group)
    picked = []
    while len(picked) < n and any(by_group.values()):
        for g in order:
            if by_group[g] and len(picked) < n:
                picked.append(by_group[g].pop())
    return sorted(picked, key=lambda r: (r["doc_id"], r["page"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="train", help="comma-separated splits for train.jsonl")
    ap.add_argument("--monitor", default="validation:60", help="SPLIT:N")
    ap.add_argument("--test", default="test", help="comma-separated splits for test.jsonl")
    ap.add_argument("--exclude-docs", default="", help="comma-separated doc ids to leave out of train.jsonl")
    ap.add_argument("--changed-only", action="store_true", help="train.jsonl keeps only pages with label corrections")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; the recipe expects a completed dataset folder to stay unchanged")
    work = Path(args.work)
    manifest = list(csv.DictReader(open(Path(args.dataset) / "manifest.csv", newline="")))
    groups = {doc_id(m): m.get("client_group", "") for m in manifest}
    labels = [json.loads(line) for line in open(args.labels)]
    usable = [r for r in labels if not r["exclude"]]
    excluded_docs = {d for d in args.exclude_docs.split(",") if d}
    train_splits, test_splits = set(args.train.split(",")), set(args.test.split(","))
    mon_split, mon_n = args.monitor.split(":")
    mon_n = int(mon_n)

    prompt = "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"

    def to_row(r: dict) -> dict:
        rel = Path("images") / Path(r["image"]).relative_to("pages")
        link(work / "data" / r["image"], out / rel)
        return {"id": f"{r['doc_id']}__p{r['page']:04d}", "image": str(rel), "prompt": prompt,
                "target": r["target"], "context_id": r["doc_id"]}

    train = [r for r in usable if r["split"] in train_splits and r["doc_id"] not in excluded_docs]
    if args.changed_only:
        train = [r for r in train if r["changes"]]
    train_docs = {r["doc_id"] for r in train}
    monitor_pool = [r for r in usable if r["split"] == mon_split and r["doc_id"] not in train_docs]
    monitor = sample_monitor(monitor_pool, groups, mon_n)
    monitor_docs = {r["doc_id"] for r in monitor}
    test = [r for r in usable if r["split"] in test_splits and r["doc_id"] not in train_docs | monitor_docs]

    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, rows in (("train", train), ("monitor", monitor), ("test", test)):
        with open(out / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(to_row(r), ensure_ascii=False) + "\n")
        counts[name] = {"pages": len(rows), "documents": len({r["doc_id"] for r in rows}),
                        "pages_with_corrections": sum(1 for r in rows if r["changes"])}
    counts["excluded_pages"] = len(labels) - len(usable)
    counts["excluded_docs"] = sorted(excluded_docs)
    json.dump(counts, open(out / "split_counts.json", "w"), indent=1)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
