"""Document launcher: a PDF or DOCX in, a section tree (JSON) out, using Nemotron 3.5 Parse and the trained layers.

  python -m parse_finetune.document FILE [FILE ...] --out-dir DIR [--url http://127.0.0.1:8201]

PDF: every page is sent to a running parser server (vLLM, OpenAI-compatible chat API, see scripts/serve_vllm.sh).
     The document structure model (a 3-seed ensemble) then reads all the page blocks at once and rebuilds the tree:
     running headers and footers dropped, paragraphs and tables split across pages joined, headings nested.
DOCX: the native reader takes the text and tables from the file, and the DOCX heading classifier with its depth
     rules builds the tree. When the release holds the classifier trained with the page route's heading cue and
     LibreOffice (soffice) is installed, the file is also rendered to PDF and read like a PDF, and the headings that
     route finds are a cue for the classifier (--docx-cue auto, the default; "off" reads DOCX with no GPU at all).

Weights (--weights, or the PARSE_WEIGHTS environment variable): the release, as a local folder or a Hugging Face model
repo id to download it from. A single-file release (parse_finetune.package: one model.safetensors holding the
parser, the structure models, their encoder and the DOCX classifier) is read directly; the structure models are
unpacked once into a cache (PARSE_CACHE, default ~/.cache/parse-document). The older layout (docstruct/ and docx/
folders) still works. The parser's post-processing code comes from a single-file release itself, else from the NVIDIA
snapshot (--nvidia-dir; downloaded on first use, pinned). The parser server for PDFs serves the folder written by
`python -m parse_finetune.package serving RELEASE --out DIR`.
Each output is <out-dir>/<file stem>.json, in the same format as the ground-truth section trees.
"""
import argparse
import asyncio
import glob
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from parse_finetune import package

NVIDIA_REPO = "nvidia/Nemotron-3.5-Parse"                       # post-processing code and tokenizer of the parser
NVIDIA_REVISION = "b2df0e5fcedd292f502e92255d5d3db5b8070685"    # the revision the structure models were trained on
DEFAULT_URL = "http://127.0.0.1:8201"
RELEASE_FILES = [package.WEIGHTS, "encoder/*", "nemotron_parse/*", "*.py", "*.json", "*.jinja",   # single file
                 "docstruct/*", "docstruct/encoder/*", "docx/*"]                                  # older layout


def resolve_weights(arg: str | None) -> Path:
    """A local release folder as given, or a Hub repo id downloaded (without the optional drafter)."""
    arg = arg or os.environ.get("PARSE_WEIGHTS")
    if not arg:
        raise SystemExit("give --weights (a release folder or Hugging Face repo id) or set PARSE_WEIGHTS")
    if Path(arg).exists():
        return Path(arg)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(arg, allow_patterns=RELEASE_FILES))


def resolve_nvidia(arg: str | None, weights: Path) -> Path:
    if arg:
        return Path(arg)
    if package.is_release(weights) and (weights / "nemotron_parse").is_dir():
        return weights   # a single-file release carries the parser's own code
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(NVIDIA_REPO, revision=NVIDIA_REVISION,
                                  allow_patterns=["nemotron_parse/*", "*.py", "*.json", "*.jinja"]))


def cache_dir(release: Path) -> Path:
    """Per-release cache folder, keyed by the weights file's path, size and modification time."""
    st = (release / package.WEIGHTS).stat()
    key = hashlib.sha256(f"{(release / package.WEIGHTS).resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()
    return Path(os.environ.get("PARSE_CACHE", Path.home() / ".cache" / "parse-document")) / key[:16]


def structure_files(weights: Path) -> tuple[Path, list[str]]:
    """The structure models' encoder folder and checkpoints, from either release layout."""
    if package.is_release(weights):
        enc, seeds = package.unpack_structure(weights, cache_dir(weights))
        return enc, [str(s) for s in seeds]
    checkpoints = sorted(glob.glob(str(weights / "docstruct" / "docstruct*.pt")))
    if not checkpoints:
        raise FileNotFoundError(f"no structure checkpoints in {weights / 'docstruct'}")
    return weights / "docstruct" / "encoder", checkpoints


def render_pages(pdf: Path, out_dir: Path) -> list[Path]:
    """Each page as a PNG fitted to the model's canvas, exactly as pages.py renders them for training."""
    import pypdfium2 as pdfium

    from parse_finetune.pages import fit_scale
    paths = []
    doc = pdfium.PdfDocument(str(pdf))
    try:
        for n in range(len(doc)):
            page = doc[n]
            w_pt, h_pt = page.get_size()
            image = page.render(scale=fit_scale(w_pt, h_pt)).to_pil().convert("RGB")
            path = out_dir / f"p{n + 1:04d}.png"
            image.save(path, compress_level=3)
            paths.append(path)
            page.close()
    finally:
        doc.close()
    return paths


async def read_pages(url: str, model: str, images: list[Path], concurrency: int) -> list[str]:
    """Raw parser output for each page, in page order (the same request as predict.py)."""
    import httpx

    from parse_finetune.predict import PROMPT, predict_page
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:
        async def one(path: Path) -> str:
            async with sem:
                return (await predict_page(client, url, model, path, PROMPT))["raw"]
        return list(await asyncio.gather(*(one(p) for p in images)))


def structure(raws: list[str], doc_id: str, nvidia_dir: Path, weights: Path, work: Path) -> tuple[list, dict | None]:
    """The parser's raw page outputs as blocks, and the structure ensemble's role, merge and parent for each."""
    from parse_finetune import docstruct
    from parse_finetune import docstruct_model as dm
    blocks = []
    for page, raw in enumerate(raws, start=1):
        page_list = docstruct.page_blocks(raw, page, str(nvidia_dir))
        for b in page_list:
            b.update(docstruct.features_text(b))
        blocks.extend(page_list)
    if not blocks:
        return [], None
    blocks_path, emb_path, pred_path = work / "blocks.jsonl", work / "emb.npz", work / "pred.jsonl"
    with open(blocks_path, "w") as fh:
        fh.write(json.dumps({"doc_id": doc_id, "split": "", "blocks": blocks}, ensure_ascii=False) + "\n")
    encoder, checkpoints = structure_files(weights)
    dm.embed(SimpleNamespace(blocks=str(blocks_path), encoder=str(encoder), out=str(emb_path)))
    dm.predict(SimpleNamespace(blocks=str(blocks_path), emb=str(emb_path), model=checkpoints, docs=None,
                               out=str(pred_path), append=False, no_post=False))
    return blocks, json.loads(pred_path.read_text().splitlines()[0])


def pdf_tree(raws: list[str], doc_id: str, nvidia_dir: Path, weights: Path, work: Path) -> dict:
    """Section tree from the parser's raw page outputs: blocks, embeddings, the structure ensemble, assembly."""
    from parse_finetune import docstruct
    blocks, pred = structure(raws, doc_id, nvidia_dir, weights, work)
    if pred is None:
        return docstruct.assemble([], [], [], [])
    return docstruct.assemble(blocks, pred["role"], pred["merge"], pred["parent"])


def wants_docx_cue(mode: str, weights: Path) -> bool:
    if mode == "off" or not (package.is_release(weights) and package.has_docx_cue(weights)):
        if mode == "on":
            raise SystemExit("--docx-cue on: the release has no DOCX classifier trained with the cue")
        return False
    if shutil.which("soffice") is None:
        if mode == "on":
            raise SystemExit("--docx-cue on needs LibreOffice (soffice) to render DOCX files")
        return False
    return True


def docx_cue_keys(path: Path, args, weights: Path, nvidia_dir: Path) -> set[str]:
    """Render the DOCX to PDF, read it like a PDF and return the heading keys the page route finds."""
    from parse_finetune.groundtruth import heading_key
    from parse_finetune.pages import convert_docx
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        pdf = work / f"{path.stem}.pdf"
        convert_docx(path, pdf, work / "lo_profile")
        raws = asyncio.run(read_pages(args.url, args.model, render_pages(pdf, work), args.concurrency))
        blocks, pred = structure(raws, path.stem, nvidia_dir, weights, work)
    if pred is None:
        return set()
    return {k for b, role in zip(blocks, pred["role"]) if role == "heading" and (k := heading_key(b["text"]))}


def docx_tree(path: Path, weights: Path, cue_keys: set[str] | None = None) -> dict:
    """Section tree from a DOCX file; cue_keys (the page route's heading keys) select the cue-trained classifier."""
    from parse_finetune import docx_reader as dr
    items = dr.read_items(path)
    if not items:
        return dr.assemble([], [], [])
    if package.is_release(weights):
        model = package.load_docx(weights, cue=cue_keys is not None)   # trees read as arrays: no pickle
    else:
        model = dr.DocxModel.load(str(weights / "docx" / "docx_reader.pkl"))
        cue_keys = cue_keys if getattr(model, "uses_visual", False) else None
    is_head, depth = model.predict(dr.features(items, cue_keys), items)
    return dr.assemble(items, is_head, depth)


def convert(path: Path, out_dir: Path, args, weights: Path, nvidia_dir: Path | None) -> Path:
    out = out_dir / f"{path.stem}.json"
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            images = render_pages(path, work)
            raws = asyncio.run(read_pages(args.url, args.model, images, args.concurrency))
            tree = pdf_tree(raws, path.stem, nvidia_dir, weights, work)
    elif suffix == ".docx":
        keys = None
        if getattr(args, "use_docx_cue", False):
            try:
                keys = docx_cue_keys(path, args, weights, nvidia_dir)
            except Exception as exc:  # the cue is optional in auto mode: any failure falls back
                if args.docx_cue == "on":
                    raise
                print(f"{path}: page route unavailable ({exc}); reading without the heading cue", file=sys.stderr)
        tree = docx_tree(path, weights, keys)
    else:
        raise ValueError(f"{path}: only .pdf and .docx are supported")
    out.write_text(json.dumps(tree, ensure_ascii=False, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="PDF or DOCX files")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--url", default=DEFAULT_URL, help="parser server for PDFs (vLLM, scripts/serve_vllm.sh)")
    ap.add_argument("--model", default="parse", help="served model name on that server")
    ap.add_argument("--concurrency", type=int, default=8, help="pages sent to the parser at once")
    ap.add_argument("--weights", help="release folder or Hugging Face repo id (default: $PARSE_WEIGHTS)")
    ap.add_argument("--nvidia-dir", help="NVIDIA Nemotron 3.5 Parse snapshot for the post-processing code "
                                         "(default: the single-file release itself, else download it)")
    ap.add_argument("--docx-cue", choices=("auto", "on", "off"), default="auto",
                    help="DOCX: also read the rendered file with the parser for a heading cue (auto: when the release "
                         "has the cue classifier and LibreOffice is installed)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = resolve_weights(args.weights)
    has_docx = any(Path(f).suffix.lower() == ".docx" for f in args.files)
    args.use_docx_cue = has_docx and wants_docx_cue(args.docx_cue, weights)
    needs_parser = args.use_docx_cue or any(Path(f).suffix.lower() == ".pdf" for f in args.files)
    nvidia_dir = resolve_nvidia(args.nvidia_dir, weights) if needs_parser else None
    failed = 0
    for f in args.files:
        try:
            out = convert(Path(f), out_dir, args, weights, nvidia_dir)
            print(f"{f} -> {out}")
        except Exception as exc:  # noqa: BLE001 -- one bad file does not stop the rest
            failed += 1
            print(f"{f}: FAILED: {exc}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
