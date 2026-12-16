"""Build page-level training targets (label v0) by correcting the base model's own output with the ground truth.

Principle: change only what is wrong. Blocks that need no change keep the base model's text, boxes and order.
Corrections, in order:
  1. Running headers and footers: a block in the top or bottom zone of the page whose text (digits masked)
     repeats on enough of the document's pages, and that the ground truth does not hold as body text, becomes
     Page-header / Page-footer. "Page x of y"-style lines in those zones are tagged on any document.
  2. Headings: a short block that matches a ground-truth heading (fuzzy ratio >= 90 after numbering is removed)
     becomes Section-header; a Section-header the ground truth holds only as body text becomes Text.
  3. Tables: a Table block's content is replaced by the ground-truth rows printed on that page (written in the
     model's LaTeX style) when it matches a ground-truth table well enough; a run of text blocks made of one
     table's cells becomes a single Table block. "Printed on that page" is judged by the page's PDF text layer:
     rows are placed only when their words are on the page (each page word used once), and a replacement must be
     at least as grounded as the base table. Without that check, rows of multi-page tables full of 'X' cells were
     packed into one page's target and the model learned to write table text that is not in the image.
     A Table block whose cells the ground truth holds as body text (not as table cells) becomes Text, one block per
     row in the words the model read: the ground truth's convention for what is a table, which the base model and
     reference readers both over-apply (300 tables against 169 on the 50 independently labelled documents).
Pages are flagged for review instead of changed when a match is uncertain, and pages whose base output hit the
token limit are excluded.

Usage:
  python -m parse_finetune.labels --dataset DATASET --work WORK --model-dir MODEL --preds WORK/preds/base.jsonl \
      --out WORK/data/labels_v0 [--max-length 6144]
Writes targets.jsonl (one row per page) and stats.json in --out.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz import fuzz, process
from tokenizers import Tokenizer

from . import groundtruth as G
from . import tablefmt as T
from .blocks import Block, parse, plain_text, serialize
from .nvidia import postprocessing
from .pages import doc_id

PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
TOP, BOTTOM = 0.12, 0.88                 # header / footer zones, as fractions of the page height
HEADING_MATCH = 90
ROW_GROUND = 0.8                         # share of a ground-truth row's words that must be on the page to place it
TABLE_GROUND = 0.9                       # a replacement table must have at least this share of its words on the page
GROUND_SLACK = 0.02                      # ... and be no less grounded than the base table it replaces, within this
GENERIC = {"x", "yes", "no", "na", "nd", "tbd", "ok", "n/a"}   # filler cells that cannot place a row on a page
TABLE_ACCEPT = 0.5                       # minimum cell F1 between the base table and the replacement
TABLE_AS_TEXT = 0.5                      # a Table block becomes text when this much larger a share of its cells
                                         # is ground-truth body text than ground-truth table cells
TEXT_AS_TABLE_COVER = 0.8                # share of a text block's words that must be one table's cell words
PAGE_NUMBER = re.compile(r"^(page\s*)?#+(\s*(of|/)\s*#+)?$")
LEADER = re.compile(r"(\.{4,}|…{2,}|_{4,}|(\s\.){3,})")
TEXT_CLASSES = {"Text", "List-item", "Section-header", "Title", "Caption", "Footnote", "Page-header", "Page-footer"}


def hf_key(text: str) -> str:
    """Text with digits masked, for spotting repeated headers and footers ('Page 3 of 18' ~ 'Page 4 of 18')."""
    return re.sub(r"\d+", "#", " ".join(G.toks(text)))


def visual_tokens(width: int, height: int) -> int:
    return (((height + 15) // 16 * 16) // 16) * (((width + 63) // 64 * 64) // 64) + 1


# ---------------------------------------------------------------- headers and footers
def relabel_headers_footers(doc_pages: list[list[Block]], plain: list[list[str]], gt_body_hf: str) -> None:
    n = len(doc_pages)
    seen = defaultdict(set)  # (zone, key) -> pages
    for i, blocks in enumerate(doc_pages):
        for j, b in enumerate(blocks):
            zone = "top" if b.y1 <= TOP else "bottom" if b.y0 >= BOTTOM else None
            k = hf_key(plain[i][j])
            if zone and k and len(k) <= 200:
                seen[(zone, k)].add(i)
    for i, blocks in enumerate(doc_pages):
        for j, b in enumerate(blocks):
            if b.cls not in TEXT_CLASSES:
                continue
            zone = "top" if b.y1 <= TOP else "bottom" if b.y0 >= BOTTOM else None
            if not zone:
                continue
            k = hf_key(plain[i][j])
            if not k:
                continue
            count = len(seen[(zone, k)])
            repeated = n >= 3 and count >= max(2, 0.3 * n)
            in_gt = len(k) >= 6 and gt_body_hf.count(k) >= max(2, count / 2)
            if (repeated and not in_gt) or PAGE_NUMBER.match(k):
                target = "Page-header" if zone == "top" else "Page-footer"
                if b.cls != target:
                    blocks[j] = b.with_changes(f"{b.cls}->{target}", cls=target)


# ---------------------------------------------------------------- headings
def relabel_headings(blocks: list[Block], plain: list[str], gt_heads: list[str], gt_body_key: str) -> None:
    for j, b in enumerate(blocks):
        if b.cls not in {"Text", "List-item", "Section-header", "Title", "Caption", "Footnote"}:
            continue
        text = plain[j]
        if LEADER.search(text) or len(G.toks(text)) > 25:
            continue  # table-of-contents lines and paragraphs are never headings
        hk = G.heading_key(text)
        if not hk:
            continue
        best = process.extractOne(hk, gt_heads, scorer=fuzz.ratio) if gt_heads else None
        if best and best[1] >= HEADING_MATCH:
            if b.cls not in ("Section-header", "Title"):
                blocks[j] = b.with_changes(f"{b.cls}->Section-header", cls="Section-header")
        elif b.cls == "Section-header" and (best is None or best[1] < 60) and len(hk) >= 8 and f" {hk} " in gt_body_key:
            blocks[j] = b.with_changes("Section-header->Text", cls="Text")


# ---------------------------------------------------------------- tables
def slice_rows(rows: list[list[dict]], keep: list[int]) -> list[list[dict]]:
    """The given rows of a grid, with merged cells clipped to the slice and cut-off spans filled with empties."""
    keep = sorted(set(keep))
    matrix = T.expand(rows)
    width = len(matrix[0]) if matrix else 0
    origin: dict[tuple[int, int], tuple[int, int, dict]] = {}  # position -> (row, col, cell) of its covering cell
    for r, row in enumerate(rows):
        c = 0
        for cell in row:
            while (r, c) in origin:
                c += 1
            for dr in range(cell["rowspan"]):
                for dc in range(cell["colspan"]):
                    origin[(r + dr, c + dc)] = (r, c, cell)
            c += cell["colspan"]
    empty = {"text": "", "rich": "", "colspan": 1, "rowspan": 1, "header": False, "bold": False}
    out = []
    for pos, r in enumerate(keep):
        new_row = []
        for c in range(width):
            r0, c0, cell = origin.get((r, c), (r, c, empty))
            if c0 != c:
                continue  # inside a colspan; the cell was emitted at its first column
            continues_from_above = pos > 0 and keep[pos - 1] == r - 1 and origin.get((r - 1, c), (None, None))[:2] == (r0, c0)
            if continues_from_above:
                continue  # covered by a rowspan that started in an earlier kept row
            span = 1
            while (pos + span < len(keep) and keep[pos + span] == r + span
                   and origin.get((r + span, c), (None, None))[:2] == (r0, c0)):
                span += 1
            # A span cut off by the slice keeps its text only where it starts.
            starts_here = r0 == r
            new_row.append({"text": cell["text"] if starts_here else "",
                            "rich": cell.get("rich", T._escape(cell["text"])) if starts_here else "",
                            "colspan": cell["colspan"], "rowspan": span, "header": cell.get("header", False),
                            "bold": cell.get("bold", False) and starts_here})
        out.append(new_row)
    return out


def row_tokens(row: list[dict]) -> Counter:
    return Counter(w for c in row for w in G.toks(c["text"]))


def distinctive(tokens: Counter) -> bool:
    """A row with at least one word that is not a common filler cell ('X', 'Yes', 'N/A', single characters)."""
    return any(len(w) > 1 and w not in GENERIC for w in tokens)


def share_on_page(tokens: Counter, pool: Counter) -> float:
    n = sum(tokens.values())
    return sum((tokens & pool).values()) / n if n else 1.0


def grid_grounding(grid: list[list[dict]], pool: Counter) -> float:
    """Share of a grid's words that are on the page (multiset: each page word counts once)."""
    return share_on_page(Counter(w for row in grid for w in row_tokens(row).elements()), pool)


def printed_rows(grid: list[list[dict]], pool: Counter) -> list[list[int]]:
    """Runs of consecutive ground-truth rows printed on this page, judged by the page's own words (`pool`).

    Rows with distinctive words are placed first, each consuming the page words it uses, so the same few cells
    ('X', '1', 'Yes') cannot place rows from other pages of a multi-page table. Filler-only rows are then accepted
    between placed rows when their words are still left on the page. A run starts and ends with a distinctive row.
    """
    remaining = pool.copy()
    state: list[str | None] = []   # "distinct" | "generic" (placed), None (empty row), "" (not on this page)
    for row in grid:
        tk = row_tokens(row)
        if not tk:
            state.append(None)
        elif distinctive(tk) and share_on_page(tk, remaining) >= ROW_GROUND:
            remaining -= tk
            state.append("distinct")
        else:
            state.append("" if distinctive(tk) else "generic?")
    for r, row in enumerate(grid):
        if state[r] == "generic?":
            tk = row_tokens(row)
            if share_on_page(tk, remaining) >= ROW_GROUND:
                remaining -= tk
                state[r] = "generic"
            else:
                state[r] = ""
    runs, cur = [], []
    for r, s in enumerate(state + [""]):
        if s == "":
            placed = [i for i in cur if state[i] == "distinct"]
            if placed:
                runs.append(list(range(placed[0], placed[-1] + 1)))
            cur = []
        else:
            cur.append(r)
    return runs


def cell_f1(a: Counter, b: Counter) -> float:
    inter = sum((a & b).values())
    return 2 * inter / (sum(a.values()) + sum(b.values())) if a and b else 0.0


def gt_rows_for(base_keys: Counter, gt_grids: list[list[list[dict]]], pool: Counter) -> tuple[int, list[int]] | None:
    """The ground-truth table and run of rows printed on this page that best explain the cells the model read."""
    best = None
    for t, grid in enumerate(gt_grids):
        for keep in printed_rows(grid, pool):
            if (grid and any(c.get("header") for c in grid[0]) and 0 not in keep
                    and share_on_page(row_tokens(grid[0]), pool) >= ROW_GROUND):
                keep = [0] + keep   # a repeated header row printed on this page
            covered = Counter(G.key(c["text"]) for r in keep for c in grid[r] if G.key(c["text"]))
            f1 = cell_f1(covered, base_keys)
            if best is None or f1 > best[0]:
                best = (f1, t, keep)
    if best is None or best[0] < TABLE_ACCEPT:
        return None
    return best[1], best[2]


def table_is_text(base_keys: Counter, gt_cell_keys: Counter, gt_body_key: str) -> bool:
    """The ground truth holds this 'table' as body text: its cells are far more often body text than table cells."""
    keys = list(base_keys.elements())
    if len(keys) < 2:
        return False
    in_table = sum(1 for k in keys if k in gt_cell_keys) / len(keys)
    in_body = sum(1 for k in keys if f" {k} " in gt_body_key) / len(keys)
    return in_body - in_table >= TABLE_AS_TEXT


def rows_as_text(b: Block, grid: list[list[dict]]) -> list[Block]:
    """One Text block in the table's box, one line per non-empty row, in the words the model read.

    A block per row would teach long runs of near-identical short blocks stacked down the page, a shape the
    fine-tuned model can fall into a loop on (repeating one block at the bottom of the page)."""
    lines = [" ".join(c["text"] for c in row if c["text"]) for row in grid]
    lines = [line for line in lines if line.strip()]
    if not lines:
        return [b]
    return [Block(b.x0, b.y0, b.x1, b.y1, "\n".join(lines), "Text", b.changes + ["Table->Text"])]


def correct_tables(blocks: list[Block], plain: list[str], gt_grids, gt_cell_tokens, gt_body_key, model_dir,
                   flags: list[str], pool: Counter) -> list[Block]:
    """`pool` holds the page's words from its PDF text layer:
    without one no table content is replaced, since a ground-truth row is only written into a page's target when
    its words are printed on that page. Turning a 'table' into text keeps the model's own words, so it needs none."""
    pp = postprocessing(model_dir)
    # (0) A Table block whose cells the ground truth holds as body text becomes one text block, a line per row.
    gt_cell_keys = Counter(G.key(c["text"]) for g in gt_grids for row in g for c in row if G.key(c["text"]))
    converted, conv_plain = [], []
    for b, txt in zip(blocks, plain):
        if b.cls == "Table":
            grid = T.html_to_grid(pp.postprocess_text(b.text, cls="Table", table_format="HTML"))
            keys = Counter(G.key(c["text"]) for row in grid for c in row if G.key(c["text"]))
            if table_is_text(keys, gt_cell_keys, gt_body_key):
                rows = rows_as_text(b, grid)
                converted.extend(rows)
                conv_plain.extend(r.text for r in rows)
                continue
        converted.append(b)
        conv_plain.append(txt)
    blocks, plain = converted, conv_plain
    if not gt_grids:
        return blocks
    if not pool:
        if any(b.cls == "Table" for b in blocks):
            flags.append("table_no_text_layer")
        return blocks
    # (a) Table blocks: replace their content with the ground-truth rows printed on this page.
    for j, b in enumerate(blocks):
        if b.cls != "Table":
            continue
        base_grid = T.html_to_grid(pp.postprocess_text(b.text, cls="Table", table_format="HTML"))
        base_keys = Counter(G.key(c["text"]) for row in base_grid for c in row if G.key(c["text"]))
        if not base_keys:
            continue
        found = gt_rows_for(base_keys, gt_grids, pool)
        if found is None:
            flags.append("table_unmatched")
            continue
        t, keep = found
        new_grid = slice_rows(gt_grids[t], keep)
        if T.same_grid(base_grid, new_grid):
            continue
        floor = max(TABLE_GROUND, grid_grounding(base_grid, pool) - GROUND_SLACK)
        if grid_grounding(new_grid, pool) < floor:
            flags.append("table_not_grounded")   # the replacement would add words that are not on the page
            continue
        blocks[j] = b.with_changes("table_content_gt", text=T.grid_to_latex(new_grid))
    # (b) Runs of text blocks made of one table's cells become one Table block.
    out, run = [], []

    def close_run():
        if not run:
            return
        words = [w for _, txt in run for w in G.toks(txt)]
        joined = " ".join(G.key(txt) for _, txt in run)
        cell_keys = Counter(k for grid in gt_grids for row in grid for c in row
                            if (k := G.key(c["text"])) and f" {k} " in f" {joined} ")
        found = gt_rows_for(cell_keys, gt_grids, pool) if len(words) >= 6 else None
        grid = slice_rows(gt_grids[found[0]], found[1]) if found else None
        if grid is None or grid_grounding(grid, pool) < TABLE_GROUND:
            out.extend(b for b, _ in run)
        else:
            bs = [b for b, _ in run]
            merged = Block(min(b.x0 for b in bs), min(b.y0 for b in bs), max(b.x1 for b in bs), max(b.y1 for b in bs),
                           T.grid_to_latex(grid), "Table", [f"text_as_table({len(bs)} blocks)"])
            out.append(merged)
        run.clear()

    for j, b in enumerate(blocks):
        is_cells = False
        if b.cls in {"Text", "List-item", "Caption"} and gt_grids and "Table->Text" not in b.changes:
            words = G.toks(plain[j])
            if len(words) >= 3:
                cover = max(sum((Counter(words) & tok).values()) / len(words) for tok in gt_cell_tokens)
                k = G.key(plain[j])
                is_cells = cover >= TEXT_AS_TABLE_COVER and not (len(k) >= 12 and f" {k} " in gt_body_key)
        if is_cells:
            run.append((b, plain[j]))
        else:
            close_run()
            out.append(b)
    close_run()
    return out


# ---------------------------------------------------------------- driver
def page_words(work: Path, did: str) -> dict[int, Counter]:
    """Words of each page's PDF text layer (pages.py writes them), as scoring tokens."""
    path = work / "data" / "words" / f"{did}.jsonl"
    if not path.exists():
        return {}
    out = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            out[r["page"]] = Counter(t for w in r["words"] for t in G.toks(w[4]))
    return out


def build_doc(pages: list[dict], preds: dict, gt: G.GroundTruth, model_dir: str, tok: Tokenizer,
              max_length: int, words: dict[int, Counter] | None = None) -> list[dict]:
    gt_heads = sorted({G.heading_key(h) for h in gt.headings if G.heading_key(h)})
    gt_body_key = " " + G.key(gt.body_text) + " "
    gt_body_hf = hf_key(gt.body_text)
    gt_grids = [g for g in (T.html_to_grid(h) for h in gt.tables) if g]
    gt_cell_tokens = [Counter(w for row in g for c in row for w in G.toks(c["text"])) for g in gt_grids]
    doc_blocks, doc_plain, metas = [], [], []
    for p in pages:
        rec = preds[(p["doc_id"], p["page"])]
        blocks = parse(rec["raw"], model_dir)
        doc_blocks.append(blocks)
        doc_plain.append([plain_text(b, model_dir) for b in blocks])
        metas.append((p, rec))
    relabel_headers_footers(doc_blocks, doc_plain, gt_body_hf)
    rows = []
    for i, (p, rec) in enumerate(metas):
        flags = []
        blocks = doc_blocks[i]
        plain = [plain_text(b, model_dir) for b in blocks]
        relabel_headings(blocks, plain, gt_heads, gt_body_key)
        blocks = correct_tables(blocks, plain, gt_grids, gt_cell_tokens, gt_body_key, model_dir, flags,
                                (words or {}).get(p["page"], Counter()))
        if rec.get("finish_reason") == "length":
            flags.append("base_hit_token_limit")
        if rec["raw"].strip() and not blocks:
            flags.append("unparsable_base_output")
        target = serialize(blocks, model_dir) if blocks else ""
        n_target = len(tok.encode(target, add_special_tokens=False).ids) + 1
        total = visual_tokens(p["width"], p["height"]) + len(tok.encode(PROMPT, add_special_tokens=False).ids) + n_target
        if total > max_length:
            flags.append("over_max_length")
        changes = Counter(c for b in blocks for c in b.changes)
        rows.append({"doc_id": p["doc_id"], "split": p["split"], "page": p["page"], "image": p["image"],
                     "target": target, "target_tokens": n_target, "total_tokens": total,
                     "changes": dict(changes), "flags": flags,
                     "exclude": any(f in flags for f in ("base_hit_token_limit", "unparsable_base_output",
                                                         "over_max_length")) or not target})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,validation,test")
    ap.add_argument("--max-length", type=int, default=6144)
    args = ap.parse_args()
    dataset, work, out = Path(args.dataset), Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    preds = {}
    for line in open(args.preds):
        r = json.loads(line)
        if not r.get("error"):
            preds[(r["doc_id"], r["page"])] = r
    pages = defaultdict(list)
    for line in open(work / "data" / "pages.jsonl"):
        p = json.loads(line)
        pages[p["doc_id"]].append(p)
    splits = set(args.splits.split(","))
    all_rows, missing = [], []
    for m in csv.DictReader(open(dataset / "manifest.csv", newline="")):
        did = doc_id(m)
        if m["split"] not in splits:
            continue
        doc_pages = sorted(pages[did], key=lambda p: p["page"])
        if not all((did, p["page"]) in preds for p in doc_pages):
            missing.append(did)
            continue
        rows = build_doc(doc_pages, preds, G.load(dataset / m["file_ground_truth"]), args.model_dir, tok,
                         args.max_length, page_words(work, did))
        all_rows.extend(rows)
    with open(out / "targets.jsonl", "w") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {}
    for split in sorted({r["split"] for r in all_rows}):
        rs = [r for r in all_rows if r["split"] == split]
        stats[split] = {
            "pages": len(rs), "excluded": sum(r["exclude"] for r in rs),
            "pages_changed": sum(1 for r in rs if r["changes"]), "pages_flagged": sum(1 for r in rs if r["flags"]),
            "changes": dict(sum((Counter(r["changes"]) for r in rs), Counter())),
            "flags": dict(Counter(f for r in rs for f in r["flags"])),
            "max_total_tokens": max(r["total_tokens"] for r in rs),
        }
    stats["documents_missing_predictions"] = missing
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
