"""Document structure model: reads every block of a document and predicts role, merge and parent (see docstruct.py).

Two levels, both small transformers, with explicit pairwise cues so a few hundred training documents suffice:
  block encoder    all blocks in reading order (windows of WINDOW blocks), from layout, class, numbering and text
                   cues plus a frozen multilingual sentence embedding; heads:
                     role   drop | heading | body | table
                     merge  from the block, the previous kept block (skipping running headers and footers) and their
                            relation: page break, bottom/top position, sentence end, lowercase start, indent, width,
                            for tables the column count and a repeated header row
  heading encoder  the document's headings only, so even a 4,000-block document fits one sequence; a pointer head
                   scores each earlier heading as parent (bilinear term plus pairwise cues: numbering prefix,
                   numbering depth, font size from the box height, indent, bold, distance) against the root
The relation-prediction formulation follows published hierarchical document structure work (HRDoc,
Detect-Order-Construct); this is an independent implementation.

`rules` predicts the same three outputs from the same cues with hand-written rules, as a baseline.

Needs torch and transformers (not in this package's base dependencies) for embed/train/predict.

Usage:
  python -m parse_finetune.docstruct_model embed --blocks WORK/docstruct/blocks.jsonl --encoder DIR --out emb.npz
  python -m parse_finetune.docstruct_model train --blocks ... --emb ... --train-docs A.txt [--val-docs B.txt] --out m.pt
  python -m parse_finetune.docstruct_model predict --blocks ... --emb ... --model m.pt --docs C.txt --out pred.jsonl
  python -m parse_finetune.docstruct_model rules --blocks ... --docs C.txt --out pred.jsonl
"""
import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np

ROLES = ("drop", "heading", "body", "table")
CLASSES = ("Title", "Section-header", "Text", "List-item", "Table", "Caption", "Footnote", "Page-header",
           "Page-footer", "Picture", "Chart", "Formula", "Code", "TOC", "Bibliography")
WINDOW, STRIDE = 1024, 768
SEED = 20261215
NUM_RE = re.compile(r"^\s*((?:\d+\.)*\d+|[A-Z](?:\.\d+)*)[\s.)]")
EDGE = 0.06            # blocks this close to the top or bottom edge are treated as running headers/footers


# ------------------------------------------------------------------------------------------------ cues
def number_of(text: str) -> str:
    m = NUM_RE.match(text or "")
    return m.group(1).rstrip(".") if m else ""


def is_edge(b: dict) -> bool:
    return b["cls"] in ("Page-header", "Page-footer") or b["box"][3] <= EDGE or b["box"][1] >= 1 - EDGE


def prev_kept(blocks: list[dict]) -> list[int]:
    """Index of the previous block that is not a running header/footer candidate (-1 if none)."""
    out, last = [], -1
    for i, b in enumerate(blocks):
        out.append(last)
        if not is_edge(b):
            last = i
    return out


def merge_pair_features(blocks: list[dict], prev: list[int]) -> np.ndarray:
    rows = []
    for i, b in enumerate(blocks):
        j = prev[i]
        if j < 0:
            rows.append([0.0] * 16)
            continue
        a = blocks[j]
        ga, gb = a.get("grid") or [], b.get("grid") or []
        rows.append([
            1.0, float(a["page"] != b["page"]), a["box"][3], b["box"][1],
            float(a.get("ends_punct", False)), float(b.get("starts_lower", False)),
            b["box"][0] - a["box"][0], (b["box"][2] - b["box"][0]) - (a["box"][2] - a["box"][0]),
            float(a["cls"] == b["cls"]), float(a["cls"] == "Table" and b["cls"] == "Table"),
            float(bool(ga) and bool(gb) and len(ga[0]) == len(gb[0])),
            float(bool(ga) and bool(gb) and ga[0] == gb[0]),
            float(bool(number_of(b.get("text", "")))), float(b.get("bold", False)),
            float(b["cls"] == "List-item"), math.log1p(a.get("n_chars", 0)) / 8,
        ])
    return np.asarray(rows, dtype=np.float32)


def heading_pair_features(blocks: list[dict], head_idx: list[int]) -> np.ndarray:
    """[H, H, P] cues for heading i (row) with candidate parent j (column)."""
    H = len(head_idx)
    nums = [number_of(blocks[i].get("text", "")) for i in head_idx]
    hts = [max(blocks[i]["box"][3] - blocks[i]["box"][1], 1e-3) for i in head_idx]
    out = np.zeros((H, H, 12), dtype=np.float32)
    for a in range(H):
        bi = blocks[head_idx[a]]
        for c in range(a):
            bj = blocks[head_idx[c]]
            ni, nj = nums[a], nums[c]
            out[a, c] = [
                float(bool(nj) and ni.startswith(nj + ".")),
                float(bool(nj) and bool(ni) and ni.count(".") == nj.count(".") + 1),
                float(bool(ni) and bool(nj) and ni.count(".") == nj.count(".")),
                float(not nj), float(not ni),
                math.log(hts[a] / hts[c]), bi["box"][0] - bj["box"][0],
                float(bi.get("bold", False)) - float(bj.get("bold", False)),
                bi.get("upper_ratio", 0.0) - bj.get("upper_ratio", 0.0),
                float(bi["cls"] == bj["cls"]), math.log1p(a - c) / 5, float(c == a - 1),
            ]
    return out


def numeric_features(blocks: list[dict]) -> np.ndarray:
    n_pages = max((b["page"] for b in blocks), default=1)
    per_page = {}
    for i, b in enumerate(blocks):
        per_page.setdefault(b["page"], []).append(i)
    rows = []
    for i, b in enumerate(blocks):
        x0, y0, x1, y1 = b["box"]
        idxs = per_page[b["page"]]
        rank = idxs.index(i)
        rows.append([
            x0, y0, x1, y1, x1 - x0, y1 - y0,
            b["page"] / n_pages, rank / max(len(idxs) - 1, 1), float(rank == 0), float(rank == len(idxs) - 1),
            float(is_edge(b)), b.get("numbering_depth", 0) / 4, float(b.get("numbering_kind") == "arabic"),
            float(b.get("numbering_kind") == "letter"), float(b.get("starts_lower", False)),
            float(b.get("ends_punct", False)), float(b.get("bold", False)), b.get("upper_ratio", 0.0),
            math.log1p(b.get("n_chars", 0)) / 8, b.get("n_cols", 0) / 10,
            *font_features(b.get("font")),
        ])
    return np.asarray(rows, dtype=np.float32)


N_BASE_FEATURES = 20   # checkpoints trained before font cues use only this prefix of numeric_features


def font_features(f: dict | None) -> list[float]:
    """PDF text-layer font cues (fontcues.py); zeros with a missing-flag for blocks without text-layer characters."""
    if not f or not f.get("chars"):
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    return [min(max(f["size_rel"] - 1.0, -0.5), 2.0), f["size_rank"] / 4, f["bold"], f["italic"], 1.0]


# ------------------------------------------------------------------------------------------------ data
def load_docs(path: str, docs: set[str] | None = None) -> list[dict]:
    out = []
    for line in open(path):
        d = json.loads(line)
        if docs is None or d["doc_id"] in docs:
            out.append(d)
    return out


def read_list(path: str | None) -> set[str] | None:
    if not path:
        return None
    return {l.strip() for l in open(path) if l.strip() and not l.startswith("#")}


# ------------------------------------------------------------------------------------------------ rules baseline
def rules_predict(blocks: list[dict]) -> tuple[list[str], list[int], list[int]]:
    from collections import Counter
    # running headers/footers: page-edge blocks, or text repeated on many pages
    n_pages = len({b["page"] for b in blocks})
    rep = Counter(re.sub(r"\d+", "#", b.get("text", "").strip().lower()) for b in blocks)
    role = []
    for b in blocks:
        t = b.get("text", "").strip()
        repeated = n_pages >= 3 and rep[re.sub(r"\d+", "#", t.lower())] >= max(3, 0.3 * n_pages)
        if is_edge(b) or b["cls"] == "TOC" or (repeated and (b["box"][1] < 0.15 or b["box"][3] > 0.85)) or not t:
            role.append("drop")
        elif b["cls"] in ("Title", "Section-header"):
            role.append("heading")
        elif b["cls"] == "Table":
            role.append("table")
        else:
            role.append("body")
    prev = prev_kept(blocks)
    merge = [0] * len(blocks)
    for i, b in enumerate(blocks):
        j = prev[i]
        if j < 0 or role[i] not in ("body", "table") or role[j] != role[i]:
            continue
        a = blocks[j]
        if role[i] == "table":
            ga, gb = a.get("grid") or [], b.get("grid") or []
            merge[i] = int(a["page"] != b["page"] and bool(ga) and bool(gb) and len(ga[0]) == len(gb[0]))
        else:
            cross = a["page"] != b["page"] and a["box"][3] > 0.75 and b["box"][1] < 0.25
            merge[i] = int((cross or b.get("starts_lower", False)) and not a.get("ends_punct", False)
                           and not number_of(b.get("text", "")) and b["cls"] == a["cls"])
    # parents: numbering prefix if available, else a stack by font size (box height)
    parent = [-1] * len(blocks)
    stack = []                       # (index, number, height)
    for i, b in enumerate(blocks):
        if role[i] != "heading":
            continue
        num = number_of(b.get("text", ""))
        h = b["box"][3] - b["box"][1]
        p = -1
        if num and "." in num:
            pre = num.rsplit(".", 1)[0]
            p = next((k for k, n, _ in reversed(stack) if n == pre), -1)
        elif not num:
            p = next((k for k, n, hh in reversed(stack) if hh > h * 1.15), -1)
        parent[i] = p
        while stack and stack[-1][0] != p:
            stack.pop() if p in [s[0] for s in stack] else stack.clear()
            if not stack:
                break
        stack.append((i, num, h))
    return role, merge, parent


def rules(args) -> None:
    with open(args.out, "w") as fh:
        for d in load_docs(args.blocks, read_list(args.docs)):
            r, m, p = rules_predict(d["blocks"])
            fh.write(json.dumps({"doc_id": d["doc_id"], "role": r, "merge": m, "parent": p}) + "\n")


# ------------------------------------------------------------------------------------------------ model
def build_model(n_num: int, d_emb: int, d: int = 128, layers: int = 2):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def sinusoid(n, dim):
        pos = torch.arange(n).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(n, dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return pe

    class DocStruct(nn.Module):
        def __init__(self):
            super().__init__()
            self.cls_emb = nn.Embedding(len(CLASSES) + 1, 16)
            self.inp = nn.Sequential(nn.Linear(n_num + 16 + d_emb, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, d))
            self.register_buffer("pos", sinusoid(WINDOW, d), persistent=False)
            self.register_buffer("hpos", sinusoid(4096, d), persistent=False)
            layer = lambda: nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.2, batch_first=True, norm_first=True)
            self.block_enc = nn.TransformerEncoder(layer(), layers)
            self.role = nn.Linear(d, len(ROLES))
            self.merge = nn.Sequential(nn.Linear(2 * d + 16, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, 1))
            self.head_enc = nn.TransformerEncoder(layer(), 1)
            self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
            self.pair = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 1))
            self.root = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 1))

        def encode(self, num, cls, emb):
            x = self.inp(torch.cat([num, self.cls_emb(cls), emb], dim=-1))
            n = x.shape[0]
            out = torch.zeros_like(x)
            best = torch.full((n,), -1.0, device=x.device)
            starts = list(range(0, max(n - WINDOW, 0) + 1, STRIDE))
            if starts[-1] + WINDOW < n:
                starts.append(n - WINDOW)
            for s in starts:
                e = min(s + WINDOW, n)
                h = self.block_enc((x[s:e] + self.pos[: e - s]).unsqueeze(0)).squeeze(0)
                idx = torch.arange(s, e, device=x.device)
                cen = torch.minimum(idx - s, e - 1 - idx).float()
                take = cen > best[s:e]
                out[s:e][take] = h[take]
                best[s:e] = torch.where(take, cen, best[s:e])
            return out

        def merge_logits(self, h, prev, pairf):
            hp = torch.where(prev.unsqueeze(1) >= 0, h[prev.clamp_min(0)], torch.zeros_like(h))
            return self.merge(torch.cat([h, hp, pairf], dim=-1)).squeeze(-1)

        def parent_logprobs(self, h, head_idx, pairf):
            if len(head_idx) == 0:
                return None
            hs = h[head_idx] + self.hpos[: len(head_idx)]
            hs = self.head_enc(hs.unsqueeze(0)).squeeze(0)
            scores = self.q(hs) @ self.k(hs).T / math.sqrt(d) + self.pair(pairf).squeeze(-1)
            allowed = torch.ones_like(scores, dtype=torch.bool).tril(-1)
            scores = scores.masked_fill(~allowed, float("-inf"))
            return F.log_softmax(torch.cat([self.root(hs), scores], dim=1), dim=1)   # column 0 = root

    return DocStruct()


def doc_tensors(d: dict, emb: np.ndarray, n_num: int | None = None):
    import torch
    blocks = d["blocks"]
    prev = prev_kept(blocks)
    num = numeric_features(blocks)
    return {"blocks": blocks, "num": torch.tensor(num[:, :n_num] if n_num else num),
            "cls": torch.tensor([CLASSES.index(b["cls"]) if b["cls"] in CLASSES else len(CLASSES) for b in blocks]),
            "emb": torch.tensor(emb.astype(np.float32)), "prev": torch.tensor(prev),
            "mpair": torch.tensor(merge_pair_features(blocks, prev)),
            "role": torch.tensor([ROLES.index(b["role"]) if b.get("role") in ROLES else -100 for b in blocks]),
            "merge": torch.tensor([float(b.get("merge", 0)) if b.get("role") in ("body", "table") else -1.0
                                   for b in blocks]),
            "parent": [b.get("parent", -2) for b in blocks]}


def to(t, device):
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in t.items()}


def losses(model, t):
    import torch
    import torch.nn.functional as F
    dev = t["num"].device
    h = model.encode(t["num"], t["cls"], t["emb"])
    rl = F.cross_entropy(model.role(h), t["role"], ignore_index=-100, weight=torch.tensor([1.0, 2.0, 1.0, 2.0], device=dev))
    m = t["merge"] >= 0
    ml = F.binary_cross_entropy_with_logits(model.merge_logits(h, t["prev"], t["mpair"])[m], t["merge"][m],
                                            pos_weight=torch.tensor(3.0, device=dev)) if m.any() else h.sum() * 0
    head_idx = [i for i, r in enumerate(t["role"].tolist()) if r == 1]
    pl = h.sum() * 0
    if head_idx:
        lp = model.parent_logprobs(h, head_idx, torch.tensor(heading_pair_features(t["blocks"], head_idx), device=dev))
        pos = {b: j for j, b in enumerate(head_idx)}
        y = torch.tensor([pos[t["parent"][b]] + 1 if t["parent"][b] in pos else 0 for b in head_idx], device=dev)
        pl = F.nll_loss(lp, y)
    return rl, ml, pl


def predict_doc(model, t, role_override=None):
    """Roles, merges and heading parents of one document. With lists of models and of their tensors (an
    ensemble), the role, merge and parent probabilities are averaged before each decision."""
    import torch
    models, ts = (model, t) if isinstance(model, (list, tuple)) else ([model], [t])
    with torch.no_grad():
        dev = ts[0]["num"].device
        hs = [m.encode(x["num"], x["cls"], x["emb"]) for m, x in zip(models, ts)]
        if role_override is None:
            roles = torch.stack([m.role(h).softmax(-1) for m, h in zip(models, hs)]).mean(0).argmax(-1).tolist()
        else:
            roles = role_override
        mp = torch.stack([torch.sigmoid(m.merge_logits(h, x["prev"], x["mpair"])) for m, h, x in zip(models, hs, ts)])
        merge = (mp.mean(0) > 0.5).long().tolist()
        head_idx = [i for i, r in enumerate(roles) if r == 1]
        parent = [-1] * len(roles)
        if head_idx:
            pair = torch.tensor(heading_pair_features(ts[0]["blocks"], head_idx), device=dev)
            pp = torch.stack([m.parent_logprobs(h, head_idx, pair).exp() for m, h in zip(models, hs)]).mean(0)
            for j, c in enumerate(pp.argmax(1).tolist()):
                parent[head_idx[j]] = -1 if c == 0 else head_idx[c - 1]
    return [ROLES[r] for r in roles], merge, parent


def block_metrics(pred_fn, data):
    """Role accuracy, merge F1 (gold body/table blocks) and parent accuracy (gold headings)."""
    ok = n = tp = fp = fn = pok = pn = 0
    for t in data:
        gold, gm = t["role"].tolist(), t["merge"].tolist()
        roles, merge, _ = pred_fn(t, None)
        for i, g in enumerate(gold):
            if g < 0:
                continue
            n += 1
            ok += ROLES.index(roles[i]) == g
            if gm[i] >= 0:
                y = gm[i] > 0.5
                tp += y and merge[i] == 1
                fp += (not y) and merge[i] == 1
                fn += y and merge[i] == 0
        _, _, parent = pred_fn(t, gold)
        for i, g in enumerate(gold):
            if g == 1:
                pn += 1
                pok += parent[i] == (t["parent"][i] if t["parent"][i] >= -1 else -1)
    p, r = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
    return {"role_acc": round(ok / max(n, 1), 4), "merge_f1": round(2 * p * r / (p + r) if p + r else 0.0, 4),
            "merge_p": round(p, 4), "merge_r": round(r, 4), "parent_acc": round(pok / max(pn, 1), 4)}


def load_emb(path: str) -> dict:
    z = np.load(path, allow_pickle=True)
    offsets = json.loads(str(z["offsets"]))
    return {k: z["emb"][a:b] for k, (a, b) in offsets.items()}


def train(args) -> None:
    import torch
    import torch.nn as nn
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    embs = load_emb(args.emb)
    n_num = None if args.font else N_BASE_FEATURES
    tr = [to(doc_tensors(d, embs[d["doc_id"]], n_num), dev) for d in load_docs(args.blocks, read_list(args.train_docs))]
    va = [to(doc_tensors(d, embs[d["doc_id"]], n_num), dev) for d in load_docs(args.blocks, read_list(args.val_docs))] \
        if args.val_docs else []
    model = build_model(tr[0]["num"].shape[1], tr[0]["emb"].shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tr), pct_start=0.1)
    print(f"{len(tr)} training docs, {len(va)} validation docs, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, {dev}", flush=True)

    def pred_fn(t, override):
        model.eval()
        return predict_doc(model, t, override)

    log = []
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(tr)
        tot = [0.0, 0.0, 0.0]
        for t in tr:
            rl, ml, pl = losses(model, t)
            opt.zero_grad()
            (rl + ml + pl).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot = [a + b.item() for a, b in zip(tot, (rl, ml, pl))]
        msg = {"epoch": epoch + 1, **{k: round(v / len(tr), 4) for k, v in zip(("role_loss", "merge_loss", "parent_loss"), tot)}}
        if va and ((epoch + 1) % 5 == 0 or epoch + 1 == args.epochs):
            msg.update(block_metrics(pred_fn, va))
        log.append(msg)
        print(json.dumps(msg), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "n_num": tr[0]["num"].shape[1], "d_emb": tr[0]["emb"].shape[1],
                "log": log}, args.out)


MARGIN = 0.12   # share of the page height at the top and at the bottom where running headers and footers sit


def postprocess_roles(blocks: list[dict], roles: list[str]) -> list[str]:
    """Drop non-table text in the top or bottom page margin that repeats there on at least 30% of pages (running
    headers and footers the model kept), and never make a table-of-contents line a heading. Text repeated in the
    body of the page (a form's recurring field, a repeated label) is content and stays."""
    n_pages = len({b["page"] for b in blocks})
    def norm(t):
        return re.sub(r"\d+", "#", (t or "").strip().lower())

    def in_margin(b):
        return bool(b.get("box")) and (b["box"][1] < MARGIN or b["box"][3] > 1 - MARGIN)

    pages = {}
    for b in blocks:
        if in_margin(b):
            pages.setdefault(norm(b.get("text")), set()).add(b["page"])
    out = []
    for b, r in zip(blocks, roles):
        t = norm(b.get("text"))
        if (r not in ("drop", "table") and n_pages >= 3 and t and in_margin(b)
                and len(pages.get(t, ())) >= max(3, 0.3 * n_pages)):
            r = "drop"
        if r == "heading" and b["cls"] == "TOC":
            r = "body"
        out.append(r)
    return out


def predict(args) -> None:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, widths = [], []
    for path in args.model:   # several checkpoints: an ensemble that averages their probabilities
        ck = torch.load(path, map_location=dev)
        model = build_model(ck["n_num"], ck["d_emb"]).to(dev)
        model.load_state_dict(ck["state"])
        models.append(model.eval())
        widths.append(ck["n_num"])
    embs = load_emb(args.emb)
    with open(args.out, "a" if args.append else "w") as fh:
        for d in load_docs(args.blocks, read_list(args.docs)):
            t = [to(doc_tensors(d, embs[d["doc_id"]], w), dev) for w in widths]
            model = models
            r, m, p = predict_doc(model, t)
            if not args.no_post:
                r2 = postprocess_roles(d["blocks"], r)
                if r2 != r:   # parents depend on which blocks are headings
                    r, m, p = predict_doc(model, t, [ROLES.index(x) for x in r2])
                    r = r2
            fh.write(json.dumps({"doc_id": d["doc_id"], "role": r, "merge": m, "parent": p}) + "\n")


def evaluate_blocks(args) -> None:
    """Block-level metrics of a prediction file (or the rules) against the alignment labels."""
    import torch
    preds = {json.loads(l)["doc_id"]: json.loads(l) for l in open(args.pred)}
    data = []
    for d in load_docs(args.blocks, read_list(args.docs)):
        blocks = d["blocks"]
        data.append({"blocks": blocks, "doc_id": d["doc_id"],
                     "role": torch.tensor([ROLES.index(b["role"]) for b in blocks]),
                     "merge": torch.tensor([float(b["merge"]) if b["role"] in ("body", "table") else -1.0 for b in blocks]),
                     "parent": [b.get("parent", -2) for b in blocks]})

    def pred_fn(t, override):
        p = preds[t["doc_id"]]
        if override is None:
            return p["role"], p["merge"], p["parent"]
        if args.rules:   # parents from the rules with gold roles
            return rules_predict([dict(b, cls=("Section-header" if g == 1 else b["cls"])) for b, g in zip(t["blocks"], override)])
        return p["role"], p["merge"], p["parent"]

    print(json.dumps(block_metrics(pred_fn, data)))


# ------------------------------------------------------------------------------------------------ embeddings
def embed(args) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.encoder)
    enc = AutoModel.from_pretrained(args.encoder).to(dev).eval()
    texts, offsets = [], {}
    for d in load_docs(args.blocks):
        a = len(texts)
        texts += [(b.get("text") or "")[:400] for b in d["blocks"]]
        offsets[d["doc_id"]] = (a, len(texts))
    out = np.zeros((len(texts), enc.config.hidden_size), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, len(texts), 256):
            batch = tok(texts[s:s + 256], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
            h = enc(**batch).last_hidden_state
            m = batch["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
            out[s:s + len(v)] = F.normalize(v, dim=-1).cpu().numpy().astype(np.float16)
    np.savez(args.out, emb=out, offsets=json.dumps(offsets))
    print(f"{len(texts)} blocks embedded ({out.shape[1]} dims) -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--blocks", required=True)
    e.add_argument("--encoder", required=True, help="local folder of a sentence-embedding model")
    e.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--blocks", required=True)
    t.add_argument("--emb", required=True)
    t.add_argument("--train-docs", required=True)
    t.add_argument("--val-docs")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--font", action="store_true", help="use the PDF font cues (blocks from fontcues.py)")
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--out", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--blocks", required=True)
    p.add_argument("--emb", required=True)
    p.add_argument("--model", required=True, nargs="+", help="one checkpoint, or several to ensemble")
    p.add_argument("--docs")
    p.add_argument("--out", required=True)
    p.add_argument("--append", action="store_true")
    p.add_argument("--no-post", action="store_true", help="skip the repeated-text / table-of-contents filter")
    r = sub.add_parser("rules")
    r.add_argument("--blocks", required=True)
    r.add_argument("--docs")
    r.add_argument("--out", required=True)
    v = sub.add_parser("eval-blocks")
    v.add_argument("--blocks", required=True)
    v.add_argument("--pred", required=True)
    v.add_argument("--docs")
    v.add_argument("--rules", action="store_true", help="the prediction file comes from `rules`")
    args = ap.parse_args()
    {"embed": embed, "train": train, "predict": predict, "rules": rules, "eval-blocks": evaluate_blocks}[args.cmd](args)


if __name__ == "__main__":
    main()
