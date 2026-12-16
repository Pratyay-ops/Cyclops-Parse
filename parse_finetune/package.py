"""One weights file for the whole model: the page parser, the document structure models, their sentence encoder
and the DOCX heading classifier, in a single model.safetensors.

  python -m parse_finetune.package pack --parser PARSER_DIR --docstruct a.pt b.pt c.pt --encoder ENCODER_DIR \
      --docx docx_reader.pkl [--docx-cue docx_reader_cue.pkl] --out RELEASE_DIR [--drafter DFLASH2_DIR]
  python -m parse_finetune.package check RELEASE_DIR --parser PARSER_DIR --docstruct a.pt b.pt c.pt \
      --encoder ENCODER_DIR --docx docx_reader.pkl [--docx-cue ...]   # reload every part, compare with its source
  python -m parse_finetune.package serving RELEASE_DIR --out PARSER_DIR   # parser-only folder for stock vLLM

Layout of RELEASE_DIR/model.safetensors:
  <parser tensor names>               the parser under its own names, so RELEASE_DIR is also a parser snapshot
  docstruct.seed<i>.<name>            the document structure models (an ensemble of seeds)
  docstruct.encoder.<name>            their frozen sentence encoder
  docx.head.<array>, docx.depth.<array>   the DOCX classifier's gradient-boosted trees as flat arrays (no pickle)
  docxcue.head.<array>, ...           optional: the DOCX classifier trained with the page route's heading cue, used
                                      when a DOCX file can also be rendered and read by the parser
The file's metadata records the structure models' input sizes and the classifier's threshold and depth mode. The
parser's config, tokenizer, NVIDIA code and licence files are copied next to it (NVIDIA's model card as
BASE_MODEL_CARD.md); the encoder's config and tokenizer go to RELEASE_DIR/encoder/. The optional DFlash2 drafter is
NVIDIA's own speed add-on, kept as its own folder.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

WEIGHTS = "model.safetensors"
FORMAT = "parse-release/1"
OUR_PREFIXES = ("docstruct.", "docx.", "docxcue.")
DOCX_PARTS = {False: "docx", True: "docxcue"}   # keyed by: trained with the page route's heading cue
ENCODER = "docstruct.encoder."
# besides the weights (model.safetensors or an exported fine-tune's shards): the shard index would send vLLM to files
# the release does not have, and serving_source.json (export.py) records local paths
PARSER_SKIP = {"model.safetensors.index.json", "serving_source.json", "dflash2", "tests", "docs", "model-cards",
               "Dockerfile", "docker-compose.yaml", ".cache"}


# ------------------------------------------------------------------------------------------------ trees
def trees_to_arrays(est) -> dict[str, np.ndarray]:
    """A fitted HistGradientBoostingClassifier as flat arrays: every tree's nodes concatenated, children absolute."""
    trees = [(k, t.nodes) for it in est._predictors for k, t in enumerate(it)]
    if any(n["is_categorical"].any() for _, n in trees):
        raise ValueError("categorical splits are not supported")
    roots, offset = [], 0
    for _, n in trees:
        roots.append(offset)
        offset += len(n)
    shift = np.repeat(np.asarray(roots, np.int64), [len(n) for _, n in trees])
    def cat(field):
        return np.concatenate([n[field] for _, n in trees])
    return {
        "feature": cat("feature_idx").astype(np.int32),
        "threshold": cat("num_threshold").astype(np.float64),
        "missing_left": cat("missing_go_to_left").astype(np.uint8),
        "left": (cat("left").astype(np.int64) + shift).astype(np.int32),
        "right": (cat("right").astype(np.int64) + shift).astype(np.int32),
        "leaf": cat("is_leaf").astype(np.uint8),
        "value": cat("value").astype(np.float64),
        "root": np.asarray(roots, np.int32),
        "tree_class": np.asarray([k for k, _ in trees], np.int32),
        "baseline": np.asarray(est._baseline_prediction, np.float64).ravel(),
        "classes": np.asarray(est.classes_, np.int64),
    }


class TreeEnsemble:
    """Prediction from trees_to_arrays output, as scikit-learn computes it: a sample goes left when its value is
    <= the threshold (missing values follow missing_left); raw scores are the baseline plus the leaf values;
    probabilities are the sigmoid (two classes) or the softmax."""

    def __init__(self, arrays: dict):
        self.a = {k: np.asarray(v) for k, v in arrays.items()}

    def raw(self, X) -> np.ndarray:
        a, X = self.a, np.asarray(X, np.float64)
        out = np.tile(a["baseline"], (len(X), 1))
        rows = np.arange(len(X))
        for root, k in zip(a["root"], a["tree_class"]):
            node = np.full(len(X), root, np.int64)
            active = a["leaf"][node] == 0
            while active.any():
                nd = node[active]
                x = X[rows[active], a["feature"][nd]]
                left = np.where(np.isnan(x), a["missing_left"][nd] == 1, x <= a["threshold"][nd])
                node[active] = np.where(left, a["left"][nd], a["right"][nd])
                active = a["leaf"][node] == 0
            out[:, k] += a["value"][node]
        return out

    def predict_proba(self, X) -> np.ndarray:
        raw = self.raw(X)
        if raw.shape[1] == 1:
            p = 1.0 / (1.0 + np.exp(-raw[:, 0]))
            return np.stack([1.0 - p, p], axis=1)
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.a["classes"][self.predict_proba(X).argmax(axis=1)]


class PackedDocxModel:
    """The DOCX heading classifier read from a release file, with docx_reader.DocxModel's predict()."""

    def __init__(self, head: TreeEnsemble, depth: TreeEnsemble, threshold: float, depth_mode: str):
        self.head, self.depth, self.threshold, self.depth_mode = head, depth, threshold, depth_mode
        self.uses_visual = False   # set by load_docx for the classifier trained with the page route's cue

    def predict(self, X, items: list[dict]) -> tuple[list[int], list[int]]:
        from .docx_reader import rule_depths
        if len(X) == 0:
            return [], []
        ph = self.head.predict_proba(X)[:, 1]
        is_h = [int(p >= self.threshold and it["kind"] == "para") for p, it in zip(ph, items)]
        if self.depth_mode == "learned":
            return is_h, self.depth.predict(X).astype(int).tolist()
        return is_h, rule_depths(items, is_h)


# ------------------------------------------------------------------------------------------------ pack
def parser_tensors(parser: Path) -> dict:
    """All of the parser's tensors: a snapshot's model.safetensors, or the shards of an exported fine-tune."""
    from safetensors.torch import load_file
    files = sorted(parser.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {parser}")
    tensors = {}
    for f in files:
        part = load_file(str(f))
        if tensors.keys() & part.keys():
            raise ValueError(f"{f.name} repeats tensors of another shard")
        tensors.update(part)
    return tensors


def pack(parser: Path, docstruct: list[Path], encoder: Path, docx: Path, out: Path, drafter: Path | None = None,
         docx_cue: Path | None = None):
    import torch
    from safetensors.torch import load_file, save_file

    from .docx_reader import DocxModel
    if (out / WEIGHTS).exists():
        raise FileExistsError(f"{out / WEIGHTS} exists; pack into a new folder")
    out.mkdir(parents=True, exist_ok=True)
    tensors = parser_tensors(parser)
    clash = [k for k in tensors if k.startswith(OUR_PREFIXES)]
    if clash:
        raise ValueError(f"parser tensor names collide with the release prefixes: {clash[:3]}")
    meta = {"format": FORMAT, "parser.tensors": str(len(tensors)), "docstruct.seeds": str(len(docstruct))}
    for i, path in enumerate(docstruct, start=1):
        ck = torch.load(path, map_location="cpu")
        for k, v in ck["state"].items():
            tensors[f"docstruct.seed{i}.{k}"] = v.contiguous()
        meta[f"docstruct.seed{i}.n_num"], meta[f"docstruct.seed{i}.d_emb"] = str(ck["n_num"]), str(ck["d_emb"])
    for k, v in load_file(str(encoder / WEIGHTS)).items():
        tensors[ENCODER + k] = v
    for prefix, path in (("docx", docx), ("docxcue", docx_cue)):
        if path is None:
            continue
        model = DocxModel.load(path)
        if model.uses_visual != (prefix == "docxcue"):
            raise ValueError(f"{path}: {'needs' if prefix == 'docxcue' else 'must not use'} the page route's cue")
        for name in ("head", "depth"):
            for k, v in trees_to_arrays(getattr(model, name)).items():
                tensors[f"{prefix}.{name}.{k}"] = torch.from_numpy(np.ascontiguousarray(v))
        meta.update({f"{prefix}.threshold": repr(float(model.threshold)),
                     f"{prefix}.depth_mode": getattr(model, "depth_mode", "rules"),
                     f"{prefix}.n_features": str(model.head.n_features_in_)})
    save_file(tensors, str(out / WEIGHTS), metadata=meta)
    for p in parser.iterdir():
        if p.name in PARSER_SKIP or p.suffix == ".safetensors":
            continue
        dest = out / ("BASE_MODEL_CARD.md" if p.name == "README.md" else p.name)
        shutil.copytree(p, dest) if p.is_dir() else shutil.copy2(p, dest)
    (out / "encoder").mkdir(exist_ok=True)
    for p in encoder.iterdir():
        if p.name != WEIGHTS and p.is_file():
            shutil.copy2(p, out / "encoder" / p.name)
    if drafter:
        shutil.copytree(drafter, out / "dflash2")
    return meta


# ------------------------------------------------------------------------------------------------ read
def is_release(folder: Path) -> bool:
    if not (folder / WEIGHTS).exists():
        return False
    from safetensors import safe_open
    with safe_open(str(folder / WEIGHTS), "np") as f:
        return (f.metadata() or {}).get("format") == FORMAT


def has_docx_cue(release: Path) -> bool:
    from safetensors import safe_open
    with safe_open(str(release / WEIGHTS), "np") as f:
        return "docxcue.threshold" in (f.metadata() or {})


def load_docx(release: Path, cue: bool = False) -> PackedDocxModel:
    """The DOCX classifier; cue=True: the one trained with the page route's heading cue (see has_docx_cue)."""
    from safetensors import safe_open
    prefix = DOCX_PARTS[cue]
    with safe_open(str(release / WEIGHTS), "np") as f:
        meta, keys = f.metadata(), list(f.keys())
        if f"{prefix}.threshold" not in meta:
            raise KeyError(f"{release / WEIGHTS} has no {prefix} classifier")
        parts = {name: TreeEnsemble({k.split(".", 2)[2]: f.get_tensor(k) for k in keys
                                     if k.startswith(f"{prefix}.{name}.")}) for name in ("head", "depth")}
    model = PackedDocxModel(parts["head"], parts["depth"], float(meta[f"{prefix}.threshold"]), meta[f"{prefix}.depth_mode"])
    model.uses_visual = cue
    return model


def unpack_structure(release: Path, cache: Path) -> tuple[Path, list[Path]]:
    """The structure models as checkpoints and their encoder as a model folder, written once into `cache`, in the
    form docstruct_model.embed / predict read."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    enc_dir, done = cache / "encoder", cache / ".complete"
    with safe_open(str(release / WEIGHTS), "pt") as f:
        meta, keys = f.metadata(), list(f.keys())
        seeds = [cache / f"docstruct_seed{i}.pt" for i in range(1, int(meta["docstruct.seeds"]) + 1)]
        if done.exists():
            return enc_dir, seeds
        cache.mkdir(parents=True, exist_ok=True)
        enc_dir.mkdir(exist_ok=True)
        for p in (release / "encoder").iterdir():
            shutil.copy2(p, enc_dir / p.name)
        save_file({k[len(ENCODER):]: f.get_tensor(k) for k in keys if k.startswith(ENCODER)},
                  str(enc_dir / WEIGHTS), metadata={"format": "pt"})
        for i, path in enumerate(seeds, start=1):
            pre = f"docstruct.seed{i}."
            state = {k[len(pre):]: f.get_tensor(k) for k in keys if k.startswith(pre)}
            torch.save({"state": state, "n_num": int(meta[pre + "n_num"]), "d_emb": int(meta[pre + "d_emb"])}, path)
    done.write_text(FORMAT + "\n")
    return enc_dir, seeds


def serving_folder(release: Path, out: Path) -> Path:
    """A parser-only folder that stock vLLM serves: vLLM's Nemotron Parse loader rejects tensors it does not know,
    so the parser's tensors are written to their own model.safetensors next to copies of its config and code files
    (copies, not links: serve_vllm.sh mounts only this folder into the container)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    if (out / WEIGHTS).exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    for p in release.iterdir():
        if p.name in (WEIGHTS, "encoder"):
            continue
        dest = out / p.name
        shutil.copytree(p, dest, dirs_exist_ok=True) if p.is_dir() else shutil.copy2(p, dest)
    with safe_open(str(release / WEIGHTS), "pt") as f:
        keys = list(f.keys())
        parser = {k: f.get_tensor(k) for k in keys if not k.startswith(OUR_PREFIXES)}
    tmp = out / (WEIGHTS + ".partial")
    save_file(parser, str(tmp), metadata={"format": "pt"})
    tmp.rename(out / WEIGHTS)   # the folder only counts as ready once the weights are complete
    return out


# ------------------------------------------------------------------------------------------------ check
def check(release: Path, parser: Path, docstruct: list[Path], encoder: Path, docx: Path,
          docx_cue: Path | None = None) -> list[str]:
    """Every part read back from the release equals its source; the trees give scikit-learn's probabilities."""
    import tempfile

    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    from .docx_reader import DocxModel
    problems = []
    src = parser_tensors(parser)
    with safe_open(str(release / WEIGHTS), "pt") as f:
        names = set(f.keys())
        ours = {k for k in names if k.startswith(OUR_PREFIXES)}
        if names - ours != set(src):
            problems.append("parser tensor names differ")
        problems += [f"parser tensor {k} differs" for k in src if k in names and not torch.equal(src[k], f.get_tensor(k))]
    with tempfile.TemporaryDirectory() as tmp:
        enc_dir, seeds = unpack_structure(release, Path(tmp))
        for k, v in load_file(str(encoder / WEIGHTS)).items():
            if not torch.equal(v, load_file(str(enc_dir / WEIGHTS))[k]):
                problems.append(f"encoder tensor {k} differs")
        for path, back in zip(docstruct, seeds):
            a, b = torch.load(path, map_location="cpu"), torch.load(back, map_location="cpu")
            if (a["n_num"], a["d_emb"]) != (b["n_num"], b["d_emb"]) or any(
                    not torch.equal(v, b["state"][k]) for k, v in a["state"].items()):
                problems.append(f"structure model {path.name} differs")
    if docx_cue is None and has_docx_cue(release):
        problems.append("the release holds a cue DOCX classifier that was not checked (give --docx-cue)")
    for cue, path in ((False, docx), (True, docx_cue)):
        if path is None:
            continue
        original, packed = DocxModel.load(path), load_docx(release, cue)
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, original.head.n_features_in_))
        X[rng.random(X.shape) < 0.05] = np.nan
        for name in ("head", "depth"):
            diff = np.abs(getattr(original, name).predict_proba(X) - getattr(packed, name).predict_proba(X)).max()
            if diff > 1e-9:
                problems.append(f"{DOCX_PARTS[cue]} {name} probabilities differ by {diff:.2e}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pack", "check"):
        p = sub.add_parser(name)
        if name == "check":
            p.add_argument("release")
        p.add_argument("--parser", required=True, help="parser folder (base snapshot or exported fine-tune)")
        p.add_argument("--docstruct", required=True, nargs="+", help="structure model checkpoints (seeds)")
        p.add_argument("--encoder", required=True, help="the structure models' sentence encoder folder")
        p.add_argument("--docx", required=True, help="DOCX classifier (docx_reader.py train output)")
        p.add_argument("--docx-cue", help="optional DOCX classifier trained with the page route's heading cue")
        if name == "pack":
            p.add_argument("--out", required=True)
            p.add_argument("--drafter", help="optional DFlash2 drafter folder, copied as dflash2/")
    s = sub.add_parser("serving", help="write the parser-only folder that stock vLLM serves")
    s.add_argument("release")
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "serving":
        print(serving_folder(Path(args.release), Path(args.out)))
        return
    common = (Path(args.parser), [Path(p) for p in args.docstruct], Path(args.encoder), Path(args.docx))
    cue = Path(args.docx_cue) if args.docx_cue else None
    if args.cmd == "pack":
        meta = pack(*common, Path(args.out), Path(args.drafter) if args.drafter else None, cue)
        print(f"packed {meta['parser.tensors']} parser tensors, {meta['docstruct.seeds']} structure models, the "
              f"encoder and the DOCX classifier -> {Path(args.out) / WEIGHTS}")
    else:
        problems = check(Path(args.release), *common, cue)
        print("\n".join(problems) if problems else "every part matches its source")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
