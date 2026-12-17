"""Tables as grids: read HTML, write the LaTeX that Nemotron 3.5 Parse emits, and compare grids.

The LaTeX matches the model's own style (counted over 1,303 tables it wrote): `\\begin{tabular}{ccc}`, cells
joined by `&`, rows ended by `\\\\`, header cells as `\\thead{...}`, bold cells as `**...**`, empty cells as
`\\mbox{}`, merged cells as `\\multicolumn{n}{c}{...}` and `\\multirow{n}{*}{...}`, footnote markers as
`<sup>...</sup>`, and `\\&`, `\\%`, `\\_`, `\\#`, `\\$`, `\\textless{}`, `\\textgreater{}` for special characters.
NVIDIA's latex_table_to_html reads all of these back to the same cell text.
"""
import re

from bs4 import BeautifulSoup, NavigableString

from .groundtruth import key

_SPACE = re.compile(r"\s+")


def _cell_text(cell) -> str:
    return _SPACE.sub(" ", cell.get_text(" ", strip=True)).strip()


def _cell_rich(cell) -> str:
    """The cell as the model writes it: escaped text with superscripts and subscripts kept as <sup>/<sub>. Pieces are
    joined with single spaces exactly like _cell_text, so both give the same words."""
    parts = []

    def walk(node):
        for child in node.children:
            if isinstance(child, NavigableString):
                if type(child) is NavigableString and child.strip():
                    parts.append(_escape(_SPACE.sub(" ", child.strip())))
            elif child.name in ("sup", "sub"):
                inner = _SPACE.sub(" ", child.get_text(" ", strip=True)).strip()
                if inner:
                    parts.append(f"<{child.name}>{_escape(inner)}</{child.name}>")
            else:
                walk(child)
    walk(cell)
    return " ".join(parts)


def _is_bold(cell) -> bool:
    texts = [s for s in cell.find_all(string=True) if s.strip()]
    if not texts:
        return False
    for s in texts:
        node, bold = s.parent, False
        while node is not None and node is not cell.parent:
            style = (node.get("style") or "") if hasattr(node, "get") else ""
            if node.name in ("b", "strong", "th") or re.search(r"font-weight:\s*(bold|[6-9]00)", style):
                bold = True
                break
            node = node.parent
        if not bold:
            return False
    return True


def html_to_grid(html: str) -> list[list[dict]]:
    """Rows of cells {text, colspan, rowspan, header} for the first table in `html` (nested tables ignored)."""
    soup = BeautifulSoup(html or "", "html.parser")
    table = soup.find("table")
    if table is None:
        return []
    rows = []
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue
        cells = []
        for td in tr.find_all(["td", "th"], recursive=False):
            cells.append({"text": _cell_text(td), "rich": _cell_rich(td),
                          "colspan": max(1, int(td.get("colspan", 1) or 1)),
                          "rowspan": max(1, int(td.get("rowspan", 1) or 1)), "header": td.name == "th",
                          "bold": _is_bold(td)})
        if cells:
            rows.append(cells)
    # A first row whose filled cells are all bold is a header row (ground truth rarely uses <th>).
    if rows and not any(c["header"] for c in rows[0]):
        filled = [c for c in rows[0] if c["text"]]
        if filled and all(c["bold"] for c in filled):
            for c in rows[0]:
                c["header"] = True
    return rows


def expand(rows: list[list[dict]]) -> list[list[str]]:
    """Full matrix of cell texts; a merged cell's text sits at its top-left position, '' elsewhere."""
    occupied: dict[tuple[int, int], bool] = {}
    matrix: list[list[str]] = []
    for r, row in enumerate(rows):
        line: list[str] = []
        c = 0
        for cell in row:
            while occupied.get((r, c)):
                line.append("")
                c += 1
            line.append(cell["text"])
            line.extend([""] * (cell["colspan"] - 1))
            for dr in range(cell["rowspan"]):
                for dc in range(cell["colspan"]):
                    occupied[(r + dr, c + dc)] = True
            c += cell["colspan"]
        while occupied.get((r, c)):
            line.append("")
            c += 1
        matrix.append(line)
    width = max((len(line) for line in matrix), default=0)
    return [line + [""] * (width - len(line)) for line in matrix]


def _escape(text: str) -> str:
    text = text.replace("\\", "\x00")   # placeholder, so the backslashes added below are not escaped again
    for ch in "&%$_#":
        text = text.replace(ch, "\\" + ch)
    # Literal angle brackets would be read as HTML tags (the cell comes back empty). The model writes these forms;
    # "\textless " with a space is not one of them and comes back with a stray space.
    text = text.replace("<", r"\textless{}").replace(">", r"\textgreater{}")
    return text.replace("\x00", r"\textbackslash{}")


def grid_to_latex(rows: list[list[dict]]) -> str:
    """LaTeX tabular for a grid, in the model's style. Positions covered by a rowspan get an empty cell."""
    occupied: dict[tuple[int, int], int] = {}  # (row, col) -> colspan of the covering cell, at its first column
    covered: set[tuple[int, int]] = set()
    width = len(expand(rows)[0]) if rows else 0
    lines = []
    for r, row in enumerate(rows):
        out, c, it = [], 0, iter(row)
        while c < width:
            if (r, c) in covered:
                span = occupied.get((r, c), 1)
                out.append(f"\\multicolumn{{{span}}}{{c}}{{}}" if span > 1 else "")
                c += span
                continue
            cell = next(it, None)
            if cell is None:
                out.append("")
                c += 1
                continue
            body = cell["rich"] if "rich" in cell else _escape(cell["text"])
            if not body:
                body = "\\mbox{}"
            elif cell.get("bold") and not cell["header"]:
                body = f"**{body}**"
            if cell["header"]:
                body = f"\\thead{{{body}}}"
            if cell["rowspan"] > 1:
                body = f"\\multirow{{{cell['rowspan']}}}{{*}}{{{body}}}"
                for dr in range(1, cell["rowspan"]):
                    occupied[(r + dr, c)] = cell["colspan"]
                    for dc in range(cell["colspan"]):
                        covered.add((r + dr, c + dc))
            if cell["colspan"] > 1:
                body = f"\\multicolumn{{{cell['colspan']}}}{{c}}{{{body}}}"
            out.append(body)
            c += cell["colspan"]
        lines.append(" & ".join(out) + r"\\")
    return "\\begin{tabular}{" + "c" * width + "}\n" + "\n".join(lines) + "\n\\end{tabular}"


def same_grid(a: list[list[dict]], b: list[list[dict]]) -> bool:
    """Same shape and same normalized text in every position."""
    ea, eb = expand(a), expand(b)
    if len(ea) != len(eb) or any(len(x) != len(y) for x, y in zip(ea, eb)):
        return False
    return all(key(x) == key(y) for ra, rb in zip(ea, eb) for x, y in zip(ra, rb))
