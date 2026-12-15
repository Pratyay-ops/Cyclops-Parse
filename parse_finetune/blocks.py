"""Nemotron Parse page output as blocks: parse the raw string, and write blocks back as a training target.

One block is `<x_a><y_b>CONTENT<x_c><y_d><class_NAME>`; blocks are separated by a blank line and listed in
reading order. Coordinates are fractions of the image content.
"""
from dataclasses import dataclass, field, replace

from .nvidia import coordinate_grid, postprocessing

CLASSES = ("Title", "Section-header", "Text", "List-item", "Table", "Caption", "Footnote", "Page-header",
           "Page-footer", "Picture", "Chart", "Formula", "Code", "TOC", "Bibliography")


@dataclass
class Block:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    cls: str
    changes: list[str] = field(default_factory=list)  # corrections applied, for review and statistics

    def with_changes(self, change: str, **kw) -> "Block":
        return replace(self, changes=self.changes + [change], **kw)

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


def parse(raw: str, model_dir: str) -> list[Block]:
    """Blocks of one page, using NVIDIA's own extractor (which also drops runaway repeated blocks)."""
    pp = postprocessing(model_dir)
    classes, boxes, texts = pp.extract_classes_bboxes(raw)
    return [Block(float(b[0]), float(b[1]), float(b[2]), float(b[3]), t, c) for c, b, t in zip(classes, boxes, texts)]


def serialize(blocks: list[Block], model_dir: str) -> str:
    grid = coordinate_grid(model_dir)
    out = []
    for b in blocks:
        if b.cls not in CLASSES:
            raise ValueError(f"unknown class {b.cls!r}")
        out.append(f"{grid.point(b.x0, b.y0)}{b.text}{grid.point(b.x1, b.y1)}<class_{b.cls}>")
    return "\n\n".join(out)


def plain_text(block: Block, model_dir: str) -> str:
    """Block text without markdown or LaTeX markup (tables become their cell texts)."""
    pp = postprocessing(model_dir)
    if block.cls == "Table":
        from .tablefmt import html_to_grid
        rows = html_to_grid(pp.postprocess_text(block.text, cls="Table", table_format="HTML"))
        return "\n".join(" ".join(c["text"] for c in row) for row in rows)
    return pp.postprocess_text(block.text, cls=block.cls, text_format="plain")
