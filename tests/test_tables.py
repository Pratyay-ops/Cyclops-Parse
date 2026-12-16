"""Tests for table grids, LaTeX output, row slicing and header/footer keys, on synthetic tables only.

Set PARSE_MODEL_DIR to a Nemotron 3.5 Parse snapshot to also round-trip through NVIDIA's LaTeX reader.
"""
import os
from collections import Counter

import pytest

from parse_finetune import groundtruth as G
from parse_finetune import tablefmt as T
from parse_finetune.blocks import Block
from parse_finetune.labels import (
    PAGE_NUMBER,
    correct_tables,
    gt_rows_for,
    hf_key,
    printed_rows,
    rows_as_text,
    slice_rows,
)

HTML = """<table>
<tr><th>Arm</th><th colspan="2">Visit</th></tr>
<tr><td rowspan="2">Drug &amp; placebo</td><td>Day 1</td><td>10%</td></tr>
<tr><td>Day 2</td><td>&lt;5</td></tr>
<tr><td>Control_A</td><td>Day 1</td><td>7</td></tr>
</table>"""


def grid():
    return T.html_to_grid(HTML)


def test_expand_places_merged_text_at_origin():
    assert T.expand(grid()) == [["Arm", "Visit", ""], ["Drug & placebo", "Day 1", "10%"],
                                ["", "Day 2", "<5"], ["Control_A", "Day 1", "7"]]


def test_header_row_detected_from_th_and_from_bold():
    assert all(c["header"] for c in grid()[0])
    bold = T.html_to_grid('<table><tr><td><span style="font-weight: bold">A</span></td><td><b>B</b></td></tr>'
                          "<tr><td>1</td><td>2</td></tr></table>")
    assert all(c["header"] for c in bold[0]) and not any(c["header"] for c in bold[1])


def test_latex_uses_model_style():
    latex = T.grid_to_latex(grid())
    assert latex.startswith("\\begin{tabular}{ccc}\n") and latex.endswith("\n\\end{tabular}")
    assert "\\thead{Arm}" in latex and "\\multicolumn{2}{c}{\\thead{Visit}}" in latex
    assert "\\multirow{2}{*}{Drug \\& placebo}" in latex and "10\\%" in latex and "Control\\_A" in latex
    assert "\\textless{}5" in latex and "\\textless " not in latex   # the form the model writes


def test_escape_uses_the_forms_the_model_writes():
    assert T._escape("a<b>c") == "a\\textless{}b\\textgreater{}c"
    assert T._escape("C:\\dir & 5%") == "C:\\textbackslash{}dir \\& 5\\%"


def test_rich_cell_keeps_superscripts_bold_and_empty_cells():
    g = T.html_to_grid("<table><tr><th>Test</th><th>Day 1</th></tr>"
                       "<tr><td>Pregnancy test<sup>a</sup></td><td></td></tr>"
                       "<tr><td><b>Totals</b></td><td>H<sub>2</sub>O</td></tr></table>")
    assert g[1][0]["rich"] == "Pregnancy test <sup>a</sup>" and g[1][0]["text"] == "Pregnancy test a"
    latex = T.grid_to_latex(g)
    assert "Pregnancy test <sup>a</sup> & \\mbox{}\\\\" in latex
    assert "**Totals** & H <sub>2</sub> O\\\\" in latex
    assert "\\thead{Test}" in latex


SCHEDULE = T.html_to_grid(
    "<table><tr><th>Assessment</th><th>Screening</th><th>Week 1</th></tr>"
    "<tr><td>Informed consent</td><td>X</td><td></td></tr>"
    "<tr><td>Medical history</td><td>X</td><td></td></tr>"
    "<tr><td>Vital signs</td><td>X</td><td>X</td></tr>"
    "<tr><td>ECG</td><td>X</td><td>X</td></tr>"
    "<tr><td>Hematology panel</td><td>X</td><td>X</td></tr></table>")


def words(text):
    return Counter(G.toks(text))


def test_printed_rows_are_judged_by_the_page_not_by_filler_cells():
    # The page shows the header and only the vital-signs and ECG rows (plenty of 'X' cells on it).
    page = words("Assessment Screening Week 1 Vital signs X X ECG X X X X X X X X")
    assert printed_rows(SCHEDULE, page) == [[0], [3, 4]]   # the header and the two rows; rows 1-2 are not there
    base = Counter(G.key(t) for t in ["Assessment", "Screening", "Week 1", "Vital signs", "X", "X", "ECG", "X", "X"])
    assert gt_rows_for(base, [SCHEDULE], page) == (0, [0, 3, 4])   # header printed on the page joins the run


def test_rows_from_other_pages_are_never_placed():
    page = words("Hematology panel X X")
    assert printed_rows(SCHEDULE, page) == [[5]]
    assert printed_rows(SCHEDULE, words("Blood pressure X X")) == []


@pytest.mark.skipif(not os.environ.get("PARSE_MODEL_DIR"), reason="needs PARSE_MODEL_DIR")
def test_no_text_layer_means_no_table_content_correction():
    table = Block(0.1, 0.1, 0.9, 0.5, "\\begin{tabular}{cc}Vital signs & X\\\\\n\\end{tabular}", "Table")
    flags = []
    out = correct_tables([table], ["x"], [SCHEDULE], [], " ", os.environ["PARSE_MODEL_DIR"], flags, Counter())
    assert out == [table] and flags == ["table_no_text_layer"]


def test_table_is_text_when_the_ground_truth_holds_its_cells_as_body_text():
    from parse_finetune.labels import table_is_text
    body = " " + " ".join(G.key(t) for t in ["Study title", "A made-up trial", "Sponsor", "Example Pharma"]) + " "
    form = Counter(G.key(t) for t in ["Study title", "A made-up trial", "Sponsor", "Example Pharma"])
    cells = Counter(G.key(c["text"]) for row in SCHEDULE for c in row if c["text"])
    assert table_is_text(form, cells, body)                      # a key-value form the ground truth keeps as text
    schedule = Counter(G.key(t) for t in ["Vital signs", "X", "X", "ECG", "X"])
    assert not table_is_text(schedule, cells, body + " vital signs ecg ")   # cells of a real table stay a table


def test_rows_as_text_keeps_the_words_and_splits_the_box():
    grid = T.html_to_grid("<table><tr><td>Sponsor</td><td>Example Pharma</td></tr><tr><td></td><td></td></tr>"
                          "<tr><td>Phase</td><td>2</td></tr></table>")
    rows = rows_as_text(Block(0.1, 0.2, 0.9, 0.4, "", "Table"), grid)
    assert [r.text for r in rows] == ["Sponsor Example Pharma", "Phase 2"] and {r.cls for r in rows} == {"Text"}
    assert rows[0].y0 == 0.2 and abs(rows[0].y1 - 0.3) < 1e-9 and abs(rows[1].y1 - 0.4) < 1e-9
    assert rows[0].changes == ["Table->Text"]


def test_slice_keeps_whole_table():
    assert T.same_grid(slice_rows(grid(), [0, 1, 2, 3]), grid())


def test_slice_cuts_rowspan_from_above():
    assert T.expand(slice_rows(grid(), [2, 3])) == [["", "Day 2", "<5"], ["Control_A", "Day 1", "7"]]


def test_slice_with_header_and_gap():
    assert T.expand(slice_rows(grid(), [0, 2, 3])) == [["Arm", "Visit", ""], ["", "Day 2", "<5"],
                                                       ["Control_A", "Day 1", "7"]]


def test_slice_clips_rowspan_below():
    sliced = slice_rows(grid(), [1])
    assert sliced[0][0]["rowspan"] == 1 and T.expand(sliced) == [["Drug & placebo", "Day 1", "10%"]]


def test_header_footer_keys():
    assert hf_key("Page 3 of 18") == hf_key("Page 12 of 18") == "page # of #"
    assert PAGE_NUMBER.match(hf_key("Page 3 of 18")) and PAGE_NUMBER.match(hf_key("17"))
    assert not PAGE_NUMBER.match(hf_key("Protocol XYZ-001 Version 3"))


@pytest.mark.skipif(not os.environ.get("PARSE_MODEL_DIR"), reason="needs PARSE_MODEL_DIR")
def test_round_trip_through_nvidia_reader():
    from parse_finetune.nvidia import postprocessing
    pp = postprocessing(os.environ["PARSE_MODEL_DIR"])
    for keep in ([0, 1, 2, 3], [2, 3], [0, 2, 3]):
        g = slice_rows(grid(), keep)
        back = T.html_to_grid(pp.postprocess_text(T.grid_to_latex(g), cls="Table", table_format="HTML"))
        assert T.same_grid(g, back), keep
    rich = T.html_to_grid("<table><tr><th>A &lt;5</th><th></th></tr><tr><td>test<sup>a</sup></td>"
                          "<td><b>C:\\x &amp; y_1</b></td></tr></table>")
    back = T.html_to_grid(pp.postprocess_text(T.grid_to_latex(rich), cls="Table", table_format="HTML"))
    assert T.same_grid(rich, back)
