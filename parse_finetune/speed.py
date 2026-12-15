"""Serving efficiency of one prediction run: DFlash2 draft acceptance and page throughput (gate G4 inputs).

A fine-tuned decoder can slow serving even when it is more accurate: the DFlash2 drafter reads the target's hidden
states (layers 1, 4, 8) and shares its embeddings and output head, so it was fitted to the base model and accepts fewer
tokens after the decoder changes. Compare runs on the same pages, same node and same concurrency.

Inputs: a vLLM log slice (`docker logs` of the server, cut to the requests of this run) and the predict output file.
vLLM prints "SpecDecoding metrics: ... Accepted: A tokens, Drafted: D tokens" every 10 s; acceptance is sum A / sum D,
and accepted tokens per draft step is sum A / (sum D / draft length).

Usage:
  python -m parse_finetune.speed --log server.log --preds WORK/preds/NAME.jsonl [--draft-tokens 32] \
      [--concurrency 8] [--out speed.json]
"""
import argparse
import json
import re
import statistics as st

SPEC = re.compile(r"SpecDecoding metrics:.*?Accepted: (\d+) tokens, Drafted: (\d+) tokens")


def spec_stats(lines, draft_tokens: int) -> dict:
    acc = drafted = 0
    for line in lines:
        m = SPEC.search(line)
        if m:
            acc += int(m.group(1))
            drafted += int(m.group(2))
    return {"accepted_tokens": acc, "drafted_tokens": drafted,
            "acceptance_rate": round(acc / drafted, 4) if drafted else None,
            "accepted_per_draft_step": round(acc / (drafted / draft_tokens), 2) if drafted else None}


def pred_stats(path: str, concurrency: int) -> dict:
    rows = [json.loads(line) for line in open(path)]
    ok = [r for r in rows if not r.get("error")]
    lat = [r["latency_s"] for r in ok if r.get("latency_s")]
    toks = [r["completion_tokens"] for r in ok if r.get("completion_tokens")]
    return {"pages": len(ok), "length_pages": sum(r.get("finish_reason") == "length" for r in ok),
            "mean_completion_tokens": round(st.mean(toks), 1) if toks else None,
            "median_latency_s": round(st.median(lat), 2) if lat else None,
            # with a full queue, throughput ~= concurrency / mean latency
            "pages_per_s_est": round(concurrency / st.mean(lat), 3) if lat else None,
            "tokens_per_s_est": round(concurrency * sum(toks) / sum(lat), 1) if lat and toks else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--draft-tokens", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out")
    args = ap.parse_args()
    res = {**spec_stats(open(args.log, errors="replace"), args.draft_tokens), **pred_stats(args.preds, args.concurrency)}
    print(json.dumps(res))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
