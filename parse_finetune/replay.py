"""Replay pages from NVIDIA's open Parse training data, mixed into a recipe dataset to limit forgetting.

Sources (public, CC-BY-4.0, no login needed), both used to train Nemotron 3.5 Parse:
  nvidia/Synthetic-Tables-V1            HTML-rendered tables; Table blocks carry LaTeX-style tabular targets
  nvidia/OCR-Synthetic-Multilingual-v2  synthetic pages in 28 scripts

Each WebDataset shard holds <key>.json + <key>.png|jpg pairs whose block_boxes (image pixels), block_classes and
block_text arrays align. `fetch` streams a shard over HTTPS and stops after the records it needs, so a 900 MB shard
costs only the bytes read. Boxes become content-normalized coordinates (x / width, y / height, the model's frame)
snapped to the tokenizer's coordinate grid. Text is kept verbatim, except that Picture blocks lose their text to match
the production prompt's <predict_no_text_in_pic>. Records are skipped, with the reason counted, when their arrays
disagree, a class is unknown or a Chart (whose target format under this prompt is not documented), a box is
degenerate, or the page would exceed --max-length tokens.

`mix` writes a new recipe folder: the base folder's train rows repeated --real-repeat times plus replay rows, so one
pass of a max_steps run sees each replay page once instead of the same few pages every epoch; monitor and test rows
are the base folder's, unchanged. `--max-char-run N` leaves out replay rows whose target repeats one character more than
N times in a row (some synthetic OCR pages hold runs of 100+), since such targets teach repetition loops.
Publish the result with scripts/publish_dataset.sh.

Usage:
  python -m parse_finetune.replay fetch --model MODEL_DIR --out WORK/data/replay \
      --take nvidia/Synthetic-Tables-V1:data/tables/tables-tables-00000.tar:50 [--take ...]
  python -m parse_finetune.replay mix --base WORK/data/recipe/v0 --replay WORK/data/replay \
      --out WORK/data/recipe/e3a --real-repeat 3 --replay-fraction 0.15
"""
import argparse
import io
import json
import os
import random
import re
import shutil
import tarfile
from collections import Counter
from pathlib import Path

import httpx
from PIL import Image
from tokenizers import Tokenizer

from .blocks import CLASSES
from .nvidia import coordinate_grid

PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
TARGET_W, TARGET_H = 1664, 2048  # the processor's LongestMaxSizeHW limits; it never enlarges an image
SEED = 20261215
SKIP_CLASSES = {"Chart"}


class _Stream(io.RawIOBase):
    """A readable file over an httpx streaming response, for tarfile's stream mode."""

    def __init__(self, response: httpx.Response):
        self._chunks = response.iter_bytes(1 << 20)
        self._buf = b""

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while not self._buf:
            try:
                self._buf = next(self._chunks)
            except StopIteration:
                return 0
        n = min(len(b), len(self._buf))
        b[:n], self._buf = self._buf[:n], self._buf[n:]
        return n


def iter_records(fileobj):
    """Yield (key, {"json": dict, "png"|"jpg"|"jpeg": bytes}) from a WebDataset tar stream."""
    current, parts = None, {}
    with tarfile.open(fileobj=fileobj, mode="r|") as archive:
        for member in archive:
            if not member.isfile() or "." not in member.name:
                continue
            key, ext = member.name.rsplit(".", 1)
            if ext not in ("json", "png", "jpg", "jpeg"):
                continue
            if current is not None and key != current:
                yield current, parts
                parts = {}
            current = key
            data = archive.extractfile(member).read()
            parts[ext] = json.loads(data) if ext == "json" else data
        if current is not None:
            yield current, parts


def fitted_size(width: int, height: int) -> tuple[int, int]:
    """The size the processor resizes an image to (an exact copy of its rule)."""
    aspect = width / height
    w, h = width, height
    if h > TARGET_H:
        h, w = TARGET_H, int(TARGET_H * aspect)
    if w > TARGET_W:
        w, h = TARGET_W, int(TARGET_W / aspect)
    return w, h


def visual_tokens(width: int, height: int) -> int:
    w, h = fitted_size(width, height)
    return (((h + 15) // 16 * 16) // 16) * (((w + 63) // 64 * 64) // 64) + 1


def to_target(ann: dict, width: int, height: int, model_dir: str) -> tuple[str | None, str]:
    """The serialized target for one record, or (None, reason) when the record is not usable."""
    boxes, classes, texts = ann.get("block_boxes"), ann.get("block_classes"), ann.get("block_text")
    if not boxes or not (len(boxes) == len(classes) == len(texts)):
        return None, "arrays_mismatch_or_empty"
    grid = coordinate_grid(model_dir)
    out = []
    for box, cls, text in zip(boxes, classes, texts):
        if cls not in CLASSES:
            return None, f"unknown_class:{cls}"
        if cls in SKIP_CLASSES:
            return None, f"skipped_class:{cls}"
        x0, y0, x1, y1 = (float(v) for v in box)
        x0, x1 = sorted((min(max(x0, 0.0), width), min(max(x1, 0.0), width)))
        y0, y1 = sorted((min(max(y0, 0.0), height), min(max(y1, 0.0), height)))
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None, "degenerate_box"
        if cls == "Picture":
            text = ""
        elif not isinstance(text, str) or not text.strip():
            return None, "empty_text"
        out.append(f"{grid.point(x0 / width, y0 / height)}{text}{grid.point(x1 / width, y1 / height)}<class_{cls}>")
    return "\n\n".join(out), "ok"


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "x"


def fetch(args) -> None:
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    prompt_len = len(tok.encode(PROMPT, add_special_tokens=False).ids)
    rows_path = out / "rows.jsonl"
    done = {json.loads(line)["id"] for line in open(rows_path)} if rows_path.exists() else set()
    skipped = Counter()
    commits = {}
    with open(rows_path, "a") as rows_out, httpx.Client(follow_redirects=True, timeout=120) as client:
        for spec in args.take:
            repo, shard, n = spec.rsplit(":", 2)
            n = int(n)
            prefix = f"{safe(repo.split('/')[-1])}__{safe(Path(shard).stem)}"
            if sum(1 for d in done if d.startswith(prefix + "__")) >= n:
                print(f"{spec}: already fetched")
                continue
            if repo not in commits:  # pin the branch to a commit so every shard of a repo comes from one snapshot
                info = client.get(f"https://huggingface.co/api/datasets/{repo}/revision/{args.revision}")
                info.raise_for_status()
                commits[repo] = info.json()["sha"]
            commit = commits[repo]
            url = f"https://huggingface.co/datasets/{repo}/resolve/{commit}/{shard}"
            taken = 0
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                stream = io.BufferedReader(_Stream(resp), buffer_size=1 << 20)
                for key, parts in iter_records(stream):
                    rid = f"{prefix}__{safe(key)}"
                    if rid in done:
                        taken += 1
                    ext = next((e for e in ("png", "jpg", "jpeg") if e in parts), None)
                    if rid in done or ext is None or "json" not in parts:
                        if taken >= n:
                            break
                        continue
                    with Image.open(io.BytesIO(parts[ext])) as im:
                        width, height = im.size
                    target, why = to_target(parts["json"], width, height, args.model)
                    if target is not None:
                        total = visual_tokens(width, height) + prompt_len + len(tok.encode(target, add_special_tokens=False).ids) + 1
                        if total > args.max_length:
                            target, why = None, "over_max_length"
                    if target is None:
                        skipped[why.split(":")[0] if why.startswith("unknown") else why] += 1
                        continue
                    rel = Path("images") / prefix / f"{safe(key)}.{ext}"
                    (out / rel).parent.mkdir(parents=True, exist_ok=True)
                    (out / rel).write_bytes(parts[ext])
                    row = {"id": rid, "image": str(rel), "target": target, "source": repo, "shard": shard, "key": key,
                           "revision": commit, "width": width, "height": height, "tokens": total,
                           "classes": dict(Counter(parts["json"]["block_classes"]))}
                    rows_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows_out.flush()
                    done.add(rid)
                    taken += 1
                    if taken >= n:
                        break
            print(f"{spec}: {taken} rows (commit {commit[:8]})")
    print("skipped:", dict(skipped))


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def mix(args) -> None:
    base, rep, out = Path(args.base), Path(args.replay), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; the recipe expects a completed dataset folder to stay unchanged")
    real = [json.loads(line) for line in open(base / "train.jsonl")]
    pool = [json.loads(line) for line in open(rep / "rows.jsonl")]
    if args.max_char_run:
        run = re.compile(r"(.)\1{%d,}" % args.max_char_run)
        kept = [r for r in pool if not run.search(r["target"])]
        print(f"--max-char-run {args.max_char_run}: dropped {len(pool) - len(kept)} of {len(pool)} replay rows")
        pool = kept
    n_real = len(real) * args.real_repeat
    want = round(n_real * args.replay_fraction / (1 - args.replay_fraction))
    if want > len(pool):
        raise SystemExit(f"need {want} replay rows for {args.replay_fraction:.0%}, have {len(pool)}; fetch more")
    rng = random.Random(SEED)
    by_source = {}
    for r in pool:
        by_source.setdefault(r["source"], []).append(r)
    picked = []  # keep each source's share of the pool
    for src, rows in sorted(by_source.items()):
        rng.shuffle(rows)
        picked += rows[:round(want * len(rows) / len(pool))]
    picked = picked[:want]

    out.mkdir(parents=True)
    train = []
    for k in range(args.real_repeat):
        for r in real:
            link(base / r["image"], out / r["image"])
            train.append(dict(r, id=r["id"] if k == 0 else f"{r['id']}__rep{k}"))
    for r in picked:
        rel = Path("images") / "replay" / Path(r["image"]).relative_to("images")
        link(rep / r["image"], out / rel)
        train.append({"id": f"replay__{r['id']}", "image": str(rel), "prompt": PROMPT, "target": r["target"],
                      "context_id": f"replay__{r['source']}__{r['shard']}"})
    rng.shuffle(train)
    with open(out / "train.jsonl", "w") as fh:
        for r in train:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    for name in ("monitor", "test"):
        with open(base / f"{name}.jsonl") as src, open(out / f"{name}.jsonl", "w") as dst:
            for line in src:
                r = json.loads(line)
                link(base / r["image"], out / r["image"])
                dst.write(line)
    counts = {"base": str(base), "real_rows": n_real, "real_repeat": args.real_repeat, "replay_rows": len(picked),
              "replay_fraction": round(len(picked) / len(train), 4),
              "replay_by_source": dict(Counter(r["source"] for r in picked)), "max_char_run": args.max_char_run,
              "replay_revisions": sorted({f"{r['source']}@{r['revision']}" for r in picked})}
    json.dump(counts, open(out / "split_counts.json", "w"), indent=1)
    print(json.dumps(counts, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="stream records from NVIDIA shards into recipe-style rows")
    f.add_argument("--model", required=True, help="Nemotron 3.5 Parse snapshot (tokenizer and coordinate grid)")
    f.add_argument("--out", required=True)
    f.add_argument("--take", action="append", required=True, metavar="REPO:SHARD:N")
    f.add_argument("--revision", default="main")
    f.add_argument("--max-length", type=int, default=6144)
    m = sub.add_parser("mix", help="write a recipe folder: base train rows (repeated) plus replay rows")
    m.add_argument("--base", required=True)
    m.add_argument("--replay", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--real-repeat", type=int, default=1)
    m.add_argument("--replay-fraction", type=float, default=0.15)
    m.add_argument("--max-char-run", type=int, default=0, help="drop replay rows with a longer single-character run")
    args = ap.parse_args()
    fetch(args) if args.cmd == "fetch" else mix(args)


if __name__ == "__main__":
    main()
