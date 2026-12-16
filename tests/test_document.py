"""The document launcher: format dispatch and the DOCX path (no parser server, no GPU, no downloaded weights)."""
from types import SimpleNamespace

import pytest

from parse_finetune.document import convert, docx_tree, pdf_tree

docx = pytest.importorskip("docx")


@pytest.fixture
def stub_classifier(monkeypatch):
    from parse_finetune import docx_reader as dr
    monkeypatch.setattr(dr.DocxModel, "load", classmethod(lambda cls, path: HeadingsByStyle()))


class HeadingsByStyle:
    """Stands in for the trained classifier: a paragraph in a Heading style is a heading, its level the depth."""

    def predict(self, X, items):
        is_head = [int(it["kind"] == "para" and it["style"].startswith("heading")) for it in items]
        depth = [int(it["style"].split()[-1]) - 1 if h else 0 for it, h in zip(items, is_head)]
        return is_head, depth


def make_docx(path):
    d = docx.Document()
    d.add_heading("1 Scope", level=1)
    d.add_paragraph("This procedure covers made-up widgets.")
    d.add_heading("1.1 Exclusions", level=2)
    d.add_paragraph("Sample text under the subsection.")
    table = d.add_table(rows=2, cols=2)
    for r, row in enumerate([["Field", "Value"], ["Colour", "Blue"]]):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    d.save(path)


def test_docx_tree_builds_nested_sections(tmp_path, stub_classifier):
    make_docx(tmp_path / "widgets.docx")
    tree = docx_tree(tmp_path / "widgets.docx", tmp_path)
    (scope,) = tree["section_objects"]
    assert scope["heading"] == "Scope"
    assert scope["content"] == "This procedure covers made-up widgets."
    (sub,) = scope["children"]
    assert sub["heading"] == "Exclusions"
    assert sub["content"] == "Sample text under the subsection."
    assert sub["tables"] == [{"html_content": "<table><tr><td>Field</td><td>Value</td></tr>"
                                              "<tr><td>Colour</td><td>Blue</td></tr></table>"}]


def test_convert_writes_one_json_per_file(tmp_path, stub_classifier):
    make_docx(tmp_path / "widgets.docx")
    out = convert(tmp_path / "widgets.docx", tmp_path, SimpleNamespace(), tmp_path, None)
    assert out == tmp_path / "widgets.json"
    assert '"heading": "Scope"' in out.read_text()


def test_convert_rejects_other_formats(tmp_path):
    with pytest.raises(ValueError, match="only .pdf and .docx"):
        convert(tmp_path / "notes.txt", tmp_path, SimpleNamespace(), tmp_path, None)


def test_pdf_without_pages_gives_empty_tree(tmp_path):
    assert pdf_tree([], "empty", tmp_path, tmp_path, tmp_path) == {"section_objects": []}
