"""Turn a recipe SFT checkpoint into a model folder that vLLM serves exactly like the base snapshot.

The folder holds every file of the base snapshot (tokenizer, processor, NVIDIA post-processing code, the DFlash2
drafter) except its weights, which come from the checkpoint's consolidated safetensors. config.json stays the
base one: the checkpoint's own config points at the recipe's training wrapper, not at the served architecture.
Files are hard-linked when the filesystem allows, so a serving folder costs almost no disk.
Refuses to write the folder if tensor names, shapes or dtypes differ from the base weights.

Usage:
  python -m parse_finetune.export --base BASE_SNAPSHOT --checkpoint RUN/checkpoints/epoch_X_step_Y --out DIR
"""
import argparse
import json
import os
import shutil
import struct
from pathlib import Path

SKIP_DIRS = {"reference", "assets", "server", "tests", "docs", ".eval_results", "model-cards"}


def tensor_meta(files: list[Path]) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Name -> (dtype, shape) from safetensors headers, without loading any tensor."""
    meta = {}
    for path in files:
        with open(path, "rb") as fh:
            size = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(size))
        header.pop("__metadata__", None)
        meta.update({k: (v["dtype"], tuple(v["shape"])) for k, v in header.items()})
    return meta


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = Path(os.path.realpath(src))  # snapshots hold symlinks into the cache's blob store
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export(base: Path, checkpoint: Path, out: Path) -> dict:
    consolidated = checkpoint / "model" / "consolidated"
    shards = sorted(consolidated.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no consolidated safetensors under {consolidated}")
    base_weights = sorted(Path(base).glob("*.safetensors"))
    b, f = tensor_meta(base_weights), tensor_meta(shards)
    problems = ([f"missing {k}" for k in b if k not in f] + [f"extra {k}" for k in f if k not in b]
                + [f"{k}: {b[k]} != {f[k]}" for k in b if k in f and b[k] != f[k]])
    if problems:
        raise SystemExit("checkpoint does not match the base weights:\n  " + "\n  ".join(problems[:20]))
    if out.exists():
        raise SystemExit(f"{out} exists; write each serving folder once")
    for path in sorted(Path(base).rglob("*")):
        rel = path.relative_to(base)
        if rel.parts[0] in SKIP_DIRS or path.is_dir():
            continue
        if path.suffix == ".safetensors" and len(rel.parts) == 1:
            continue  # base weights are replaced; dflash2/model.safetensors is kept
        if rel.name == "model.safetensors.index.json":
            continue
        link(path, out / rel)
    for shard in shards:
        link(shard, out / shard.name)
    index = consolidated / "model.safetensors.index.json"
    if index.exists():
        link(index, out / index.name)
    source = {"base": str(Path(base).resolve()), "checkpoint": str(checkpoint.resolve()),
              "tensors": len(f), "weights": [s.name for s in shards]}
    (out / "serving_source.json").write_text(json.dumps(source, indent=1) + "\n")
    return source


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base model snapshot folder")
    ap.add_argument("--checkpoint", required=True, help="RUN/checkpoints/epoch_X_step_Y")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print(json.dumps(export(Path(args.base), Path(args.checkpoint), Path(args.out)), indent=1))


if __name__ == "__main__":
    main()
