"""Font cues for parser blocks from the PDF text layer: relative font size, size rank, bold and italic share.

The page parser sees pixels, so its blocks carry no font information, yet in a born-digital PDF the text layer
says exactly how large and how heavy every character is: the same cues that make headings easy to find in a DOCX
file. For each block this module collects the text-layer characters whose centre falls inside the block's box and
adds a "font" record:
  size_rel    median character height divided by the document's body-text height (1.0 = body text)
  size_rank   0 for body-size text or smaller, 1 for the largest size in the document, 2 for the next, ...
  bold        share of the block's characters in a bold font (font name, weight or the ForceBold flag)
  italic      share in an italic font
  chars       number of text-layer characters found (0 for scanned pages and pictures)
Character height is the loose glyph box (ascent to descent with the text matrix applied), which, unlike the
nominal font size, does not depend on how the PDF producer scaled its fonts.

Usage:
  python -m parse_finetune.fontcues --blocks blocks.jsonl --pdf-dir DIR --out blocks_font.jsonl
      where DIR holds <doc_id>.pdf, or with --dataset DATASET --work WORK the manifest's PDF sources and the
      converted DOCX copies under WORK/data/pdf are used.
"""
import argparse
import csv
import ctypes
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

BOLD_NAME = re.compile(r"bold|black|heavy|semibold|demibold|demi\b|[-,]bd\b", re.I)
ITALIC_NAME = re.compile(r"italic|oblique|[-,]it\b", re.I)
FORCE_BOLD, ITALIC_FLAG = 1 << 18, 1 << 6
MAX_RANK = 4


def page_chars(page, textpage) -> np.ndarray:
    """Rows of [centre x, centre y (fractions of the page, origin top left), height (pt), bold, italic]."""
    left, bottom, right, top = page.get_cropbox()
    width, height = right - left, top - bottom
    buf, flags = ctypes.create_string_buffer(256), ctypes.c_int()
    rows, font_cache = [], {}
    for i in range(textpage.count_chars()):
        code = pdfium_c.FPDFText_GetUnicode(textpage.raw, i)
        if code <= 32 or 0xD800 <= code <= 0xDFFF or code in (0xFFFE, 0xFEFF):
            continue
        x0, y0, x1, y1 = textpage.get_charbox(i, loose=True)
        if x1 <= x0 or y1 <= y0:
            continue
        pdfium_c.FPDFText_GetFontInfo(textpage.raw, i, buf, 256, ctypes.byref(flags))
        key = (buf.value, flags.value, pdfium_c.FPDFText_GetFontWeight(textpage.raw, i))
        if key not in font_cache:
            name = key[0].decode("latin-1", "ignore")
            font_cache[key] = (float(bool(BOLD_NAME.search(name)) or key[2] >= 600 or bool(key[1] & FORCE_BOLD)),
                               float(bool(ITALIC_NAME.search(name)) or bool(key[1] & ITALIC_FLAG)))
        b, it = font_cache[key]
        rows.append([((x0 + x1) / 2 - left) / width, (top - (y0 + y1) / 2) / height, y1 - y0, b, it])
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)


def doc_chars(pdf_path: str | Path) -> dict[int, np.ndarray]:
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        out = {}
        for n in range(len(pdf)):
            page = pdf[n]
            tp = page.get_textpage()
            out[n + 1] = page_chars(page, tp)
            tp.close()
            page.close()
        return out
    finally:
        pdf.close()


def add_font_cues(blocks: list[dict], chars: dict[int, np.ndarray]) -> None:
    """Set block["font"] for every block (in place)."""
    inside = []
    for b in blocks:
        c = chars.get(b["page"])
        x0, y0, x1, y1 = b["box"]
        if c is None or not len(c):
            inside.append(np.zeros((0, 5), dtype=np.float32))
            continue
        m = (c[:, 0] >= x0 - 0.003) & (c[:, 0] <= x1 + 0.003) & (c[:, 1] >= y0 - 0.003) & (c[:, 1] <= y1 + 0.003)
        inside.append(c[m])
    heights = Counter()
    for c in inside:
        for h in np.round(c[:, 2] * 2) / 2:
            heights[float(h)] += 1
    body = heights.most_common(1)[0][0] if heights else 0.0
    larger = sorted({h for h, n in heights.items() if body and h > body * 1.08 and n >= 3}, reverse=True)
    for b, c in zip(blocks, inside):
        if not len(c) or not body:
            b["font"] = {"size_rel": 1.0, "size_rank": 0, "bold": 0.0, "italic": 0.0, "chars": int(len(c))}
            continue
        med = float(np.median(c[:, 2]))
        rank = next((k + 1 for k, h in enumerate(larger) if abs(med - h) <= 0.26 or med >= h), 0)
        b["font"] = {"size_rel": round(med / body, 3), "size_rank": min(rank, MAX_RANK),
                     "bold": round(float(c[:, 3].mean()), 3), "italic": round(float(c[:, 4].mean()), 3),
                     "chars": int(len(c))}


def pdf_paths(dataset: str, work: str) -> dict[str, Path]:
    from .pages import doc_id
    ds, data = Path(dataset), Path(work) / "data" / "pdf"
    out = {}
    for m in csv.DictReader(open(ds / "manifest.csv", newline="")):
        did = doc_id(m)
        if m["source_ext"].lower() == ".pdf":
            out[did] = ds / m["file_source"]
        elif (data / f"{did}.pdf").exists():
            out[did] = data / f"{did}.pdf"
        elif (data / f"{did}.rendered_copy").exists():
            out[did] = data / f"{did}.rendered_copy"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pdf-dir")
    ap.add_argument("--dataset")
    ap.add_argument("--work")
    args = ap.parse_args()
    paths = pdf_paths(args.dataset, args.work) if args.dataset else {}
    n = found = 0
    with open(args.out, "w") as fh:
        for line in open(args.blocks):
            d = json.loads(line)
            p = paths.get(d["doc_id"]) or (Path(args.pdf_dir) / f"{d['doc_id']}.pdf" if args.pdf_dir else None)
            chars = doc_chars(p) if p and Path(p).exists() else {}
            add_font_cues(d["blocks"], chars)
            found += bool(chars)
            n += 1
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{n} documents, {found} with a PDF text layer source -> {args.out}")


if __name__ == "__main__":
    main()
