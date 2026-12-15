"""Tests for table grids, LaTeX output, row slicing and header/footer keys, on synthetic tables only.

Set PARSE_MODEL_DIR to a Nemotron 3.5 Parse snapshot to also round-trip through NVIDIA's LaTeX reader.
"""
import os

import pytest

from parse_finetune import tablefmt as T
from parse_finetune.labels import PAGE_NUMBER, hf_key, slice_rows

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
    assert "\\textless 5" in latex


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
