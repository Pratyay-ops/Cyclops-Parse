"""Render source documents to page images the way the serving endpoint does, and read each page's text layer.

DOCX sources are converted to PDF with LibreOffice first. Every PDF page is rendered with pdfium at the scale that
fits it inside the model canvas (1664 x 2048) while keeping its aspect ratio. That is the endpoint's rule, so
training images match served images.

Reads a dataset folder with a manifest.csv (columns: split, doc_name, folder, source_ext, file_source).
Writes under <work>/data:
  pdf/<doc_id>.pdf            DOCX sources converted to PDF (PDF sources are read in place)
  pages/<doc_id>/p0001.png    rendered pages
  words/<doc_id>.jsonl        per page: {"page": n, "words": [[x0, y0, x1, y1, text], ...]}, coordinates as
                              fractions of the page with the origin at the top left
  pages.jsonl                 one row per page

Usage: python -m parse_finetune.pages --dataset DATASET_DIR --work WORK_DIR [--workers 8]
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

CANVAS_W, CANVAS_H = 1664, 2048


def doc_id(row: dict) -> str:
    return row["folder"].strip("/").replace("/", "__")


def fit_scale(w_pt: float, h_pt: float) -> float:
    """Scale that fits a page inside the model canvas, keeping its aspect ratio (the endpoint's rule)."""
    return min(CANVAS_W / w_pt, CANVAS_H / h_pt)


def convert_docx(src: Path, out_pdf: Path, profile_dir: Path, timeout: int = 600) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["soffice", f"-env:UserInstallation=file://{profile_dir}", "--headless", "--norestore",
               "--convert-to", "pdf", "--outdir", tmp, str(src)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        produced = Path(tmp) / (src.stem + ".pdf")
        if not produced.exists():
            raise RuntimeError(f"LibreOffice could not convert {src}: {result.stderr.strip()[-400:]}")
        shutil.move(str(produced), out_pdf)


def page_words(page, textpage) -> list[list]:
    """Text-layer words with boxes as fractions of the page, origin top left, in content-stream order."""
    left, bottom, right, top = page.get_cropbox()
    width, height = right - left, top - bottom
    words: list[list] = []
    chars: list[str] = []
    box: list[float] | None = None

    def flush():
        nonlocal chars, box
        if chars and box:
            x0 = min(max((box[0] - left) / width, 0.0), 1.0)
            x1 = min(max((box[2] - left) / width, 0.0), 1.0)
            y0 = min(max((top - box[3]) / height, 0.0), 1.0)
            y1 = min(max((top - box[1]) / height, 0.0), 1.0)
            words.append([round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4), "".join(chars)])
        chars, box = [], None

    count = textpage.count_chars()
    i = -1
    while i + 1 < count:
        i += 1
        code = pdfium_c.FPDFText_GetUnicode(textpage.raw, i)
        if 0xD800 <= code <= 0xDBFF and i + 1 < count:  # UTF-16 surrogate pair: one character, two indices
            low = pdfium_c.FPDFText_GetUnicode(textpage.raw, i + 1)
            if 0xDC00 <= low <= 0xDFFF:
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                i += 1
        if 0xD800 <= code <= 0xDFFF:  # a lone surrogate is not a character
            continue
        ch = chr(code) if code else " "
        if ch.isspace() or code in (0xFFFE, 0xFEFF):
            flush()
            continue
        l, b, r, t = textpage.get_charbox(i)
        if r <= l or t <= b:  # zero-size glyphs carry no position
            continue
        if box is not None:
            line_h = max(box[3] - box[1], t - b, 1e-6)
            new_line = abs((b + t) / 2 - (box[1] + box[3]) / 2) > 0.6 * line_h
            gap = l - box[2] > 0.35 * line_h
            if new_line or gap:
                flush()
        chars.append(ch)
        box = [l, b, r, t] if box is None else [min(box[0], l), min(box[1], b), max(box[2], r), max(box[3], t)]
    flush()
    return words


def process_doc(row: dict, dataset: str, work: str) -> list[dict]:
    dataset_dir, data = Path(dataset), Path(work) / "data"
    did = doc_id(row)
    src = dataset_dir / row["file_source"]
    pdf_source = "source"
    if row["source_ext"].lower() == ".pdf":
        pdf_path = src
    else:
        pdf_path = data / "pdf" / f"{did}.pdf"
        fallback = data / "pdf" / f"{did}.rendered_copy"
        if fallback.exists():
            pdf_source = "rendered_copy"
        elif not pdf_path.exists():
            error = None
            for attempt in range(2):  # LibreOffice occasionally crashes; retry once with a fresh profile
                profile = Path(work) / "lo_profiles" / f"{os.getpid()}_{attempt}"
                try:
                    convert_docx(src, pdf_path, profile)
                    error = None
                    break
                except Exception as exc:
                    error = exc
            if error is not None:
                copy = row.get("file_rendered_pdf") or ""
                if not copy or not (dataset_dir / copy).exists():
                    raise error
                # Fall back to the dataset's own PDF copy of this DOCX, and record that we did.
                shutil.copyfile(dataset_dir / copy, pdf_path)
                fallback.write_text(f"LibreOffice failed: {str(error)[:300]}\n")
                pdf_source = "rendered_copy"
    out_dir = data / "pages" / did
    words_path = data / "words" / f"{did}.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    words_path.parent.mkdir(parents=True, exist_ok=True)
    rows, word_rows = [], []
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        for n in range(len(pdf)):
            page = pdf[n]
            w_pt, h_pt = page.get_size()
            scale = fit_scale(w_pt, h_pt)
            image_path = out_dir / f"p{n + 1:04d}.png"
            if image_path.exists():
                with Image.open(image_path) as im:
                    size = im.size
            else:
                image = page.render(scale=scale).to_pil().convert("RGB")
                image.save(image_path, compress_level=3)
                size = image.size
            rotation = page.get_rotation()
            textpage = page.get_textpage()
            words = page_words(page, textpage) if rotation == 0 else []
            textpage.close()
            page.close()
            word_rows.append({"page": n + 1, "words": words})
            rows.append({"doc_id": did, "split": row["split"], "doc_name": row["doc_name"], "page": n + 1,
                         "image": str(image_path.relative_to(data)), "width": size[0], "height": size[1],
                         "w_pt": round(w_pt, 2), "h_pt": round(h_pt, 2), "scale": round(scale, 5),
                         "rotation": rotation, "n_words": len(words), "source_ext": row["source_ext"].lower(),
                         "pdf_source": pdf_source})
    finally:
        pdf.close()
    with open(words_path, "w") as fh:
        for wr in word_rows:
            fh.write(json.dumps(wr, ensure_ascii=False) + "\n")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    manifest = list(csv.DictReader(open(Path(args.dataset) / "manifest.csv", newline="")))
    all_rows, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_doc, r, args.dataset, args.work): doc_id(r) for r in manifest}
        for i, fut in enumerate(as_completed(futures), 1):
            did = futures[fut]
            try:
                rows = fut.result()
                all_rows.extend(rows)
                print(f"[{i}/{len(futures)}] {did}: {len(rows)} pages", flush=True)
            except Exception as exc:  # keep going; report at the end
                failures.append((did, str(exc)))
                print(f"[{i}/{len(futures)}] {did}: FAILED {exc}", flush=True)
    all_rows.sort(key=lambda r: (r["split"], r["doc_id"], r["page"]))
    out = Path(args.work) / "data" / "pages.jsonl"
    with open(out, "w") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_split: dict[str, list[int]] = {}
    for r in all_rows:
        by_split.setdefault(r["split"], [0, 0])
        by_split[r["split"]][0] += 1
        by_split[r["split"]][1] += r["n_words"] < 5
    print("pages (no text layer):", {k: f"{v[0]} ({v[1]})" for k, v in sorted(by_split.items())})
    if failures:
        print("FAILED documents:", failures)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
