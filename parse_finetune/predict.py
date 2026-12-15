"""Run a served Nemotron Parse model over rendered pages and keep its raw output.

Each request matches the serving endpoint's: the default task prompt (no text inside pictures), greedy decoding,
repetition penalty 1.1, and special tokens kept so the coordinate and class tokens survive. The output file is
appended to as pages finish, and pages already in it are skipped, so an interrupted run resumes.

Usage:
  python -m parse_finetune.predict --work WORK --url http://127.0.0.1:8201 --out WORK/preds/base.jsonl \
      [--splits train,validation,test] [--concurrency 8] [--pages PAGES.jsonl]
--pages reads another page list in the same format (default WORK/data/pages.jsonl; image paths relative to
WORK/data), e.g. the held-out NVIDIA pages that parse_finetune.forgetting writes.
Output rows: {"doc_id", "page", "raw", "finish_reason", "completion_tokens", "latency_s", "error"}
"""
import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

import httpx

PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
MAX_TOKENS = 9000  # the endpoint's limit (generation_config.json max_new_tokens)


def load_pages(work: Path, splits: set[str], docs: set[str] | None = None, pages: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in open(pages or work / "data" / "pages.jsonl")]
    return [r for r in rows if r["split"] in splits and (docs is None or r["doc_id"] in docs)]


def read_doc_list(path: str | None) -> set[str] | None:
    """Document ids, one per line, from a --docs-file (None when not given)."""
    if not path:
        return None
    return {line.strip() for line in open(path) if line.strip() and not line.startswith("#")}


def done_keys(out: Path) -> set[tuple[str, int]]:
    if not out.exists():
        return set()
    keys = set()
    for line in open(out):
        r = json.loads(line)
        if not r.get("error"):
            keys.add((r["doc_id"], r["page"]))
    return keys


async def predict_page(client: httpx.AsyncClient, url: str, model: str, image_path: Path, prompt: str,
                       repetition_penalty: float = 1.1) -> dict:
    image_b64 = base64.b64encode(image_path.read_bytes()).decode()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64}},
        ]}],
        "max_tokens": MAX_TOKENS, "temperature": 0.0, "top_k": 1, "repetition_penalty": repetition_penalty,
        "skip_special_tokens": False,
    }
    r = await client.post(f"{url}/v1/chat/completions", json=body, timeout=900)
    r.raise_for_status()
    data = r.json()
    choice = data["choices"][0]
    return {"raw": choice["message"]["content"] or "", "finish_reason": choice.get("finish_reason"),
            "completion_tokens": (data.get("usage") or {}).get("completion_tokens")}


async def run(args) -> None:
    work, out = Path(args.work), Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pages = load_pages(work, set(args.splits.split(",")), read_doc_list(args.docs_file), args.pages)
    skip = done_keys(out)
    todo = [p for p in pages if (p["doc_id"], p["page"]) not in skip]
    print(f"{len(pages)} pages selected, {len(skip)} already done, {len(todo)} to run", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    counts = {"ok": 0, "failed": 0, "length": 0}
    started = time.time()

    async with httpx.AsyncClient() as client:
        async def one(p: dict) -> None:
            async with sem:
                t0 = time.time()
                rec = {"doc_id": p["doc_id"], "page": p["page"]}
                for attempt in range(3):
                    try:
                        rec.update(await predict_page(client, args.url, args.model, work / "data" / p["image"],
                                                      args.prompt, args.repetition_penalty))
                        rec["error"] = None
                        break
                    except Exception as exc:  # retry transient server errors, then record the failure
                        rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
                        await asyncio.sleep(2 * (attempt + 1))
                rec["latency_s"] = round(time.time() - t0, 2)
                async with lock:
                    with open(out, "a") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    counts["failed" if rec["error"] else "ok"] += 1
                    counts["length"] += rec.get("finish_reason") == "length"
                    n = counts["ok"] + counts["failed"]
                    if n % 50 == 0 or n == len(todo):
                        rate = n / max(time.time() - started, 1e-6)
                        print(f"{n}/{len(todo)} done ({counts}), {rate:.2f} pages/s", flush=True)

        await asyncio.gather(*(one(p) for p in todo))
    if counts["failed"]:
        raise SystemExit(f"{counts['failed']} pages failed; rerun to retry them")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="parse", help="served model name")
    ap.add_argument("--splits", default="train,validation,test")
    ap.add_argument("--docs-file", help="only these document ids (one per line)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--pages", help="page list to read instead of WORK/data/pages.jsonl")
    ap.add_argument("--repetition-penalty", type=float, default=1.1, help="the endpoint uses 1.1")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
