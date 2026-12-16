"""Document structure: tree assembly, the hierarchy metric and the rule baseline (no model, no GPU)."""
import json

import numpy as np
import pytest

from parse_finetune.docstruct import assemble, chart_text, gt_tree, heading_parents, hierarchy_scores, strip_numbering
from parse_finetune.docstruct_model import number_of, postprocess_roles, prev_kept, rules_predict
from parse_finetune.fontcues import add_font_cues


def block(text, cls="Text", page=1, box=(0.1, 0.3, 0.9, 0.35), grid=None, **kw):
    b = {"text": text, "cls": cls, "page": page, "box": list(box), "raw": text}
    if grid is not None:
        b["grid"] = grid
    b.update(kw)
    return b


def test_assemble_merges_paragraph_and_table_across_pages():
    blocks = [
        block("1 Introduction", "Section-header"),
        block("The study starts", box=(0.1, 0.85, 0.9, 0.9)),
        block("Page 1 of 2", "Page-footer", box=(0.4, 0.95, 0.6, 0.97)),
        block("in 2026.", page=2, box=(0.1, 0.1, 0.9, 0.15)),
        block("A | B", "Table", page=2, grid=[["A", "B"], ["1", "2"]]),
        block("A | B", "Table", page=3, grid=[["A", "B"], ["3", "4"]]),
    ]
    role = ["heading", "body", "drop", "body", "table", "table"]
    merge = [0, 0, 0, 1, 0, 1]
    parent = [-1, -1, -1, -1, -1, -1]
    tree = assemble(blocks, role, merge, parent)
    sec = tree["section_objects"][0]
    assert sec["heading"] == "Introduction"              # the number is not part of the heading text
    assert sec["content"] == "The study starts in 2026."
    assert len(sec["tables"]) == 1                       # the continuation joined the first table
    html = sec["tables"][0]["html_content"]
    assert html.count("<tr>") == 3                       # repeated header row dropped: A B / 1 2 / 3 4


def test_assemble_parents_and_page_order():
    blocks = [block("1 Scope", "Section-header"), block("1.1 Sites", "Section-header"),
              block("text a"), block("2 Methods", "Section-header"), block("1.2 Late", "Section-header")]
    role = ["heading", "heading", "body", "heading", "heading"]
    # 1.2 claims parent "1 Scope", which is no longer open after "2 Methods": it must not move before section 2
    parent = [-1, 0, -1, -1, 0]
    tree = assemble(blocks, role, [0] * 5, parent)
    top = [s["heading"] for s in tree["section_objects"]]
    assert top == ["Scope", "Methods"]
    assert tree["section_objects"][0]["children"][0]["heading"] == "Sites"
    assert tree["section_objects"][1]["children"][0]["heading"] == "Late"


def test_hierarchy_scores_require_the_right_parent():
    gt = {"section_objects": [{"section_id": "a", "heading": "1 Scope", "children": [
        {"section_id": "b", "heading": "1.1 Sites", "children": []}]}]}
    flat = {"section_objects": [{"section_id": "a", "heading": "1 Scope", "children": []},
                                {"section_id": "b", "heading": "1.1 Sites", "children": []}]}
    assert heading_parents(gt) == [("scope", ""), ("sites", "scope")]
    assert hierarchy_scores(gt, gt)["tree_f1"] == 1.0
    assert hierarchy_scores(gt, flat)["tree_f1"] == 0.5


def test_gt_tree_depth_and_parent(tmp_path):
    doc = {"section_objects": [{"section_id": "a", "heading": "1 Scope", "content": "Intro text",
                                "children": [{"section_id": "b", "heading": "1.1 Sites", "content": "",
                                              "children": []}]}]}
    p = tmp_path / "gt.json"
    p.write_text(json.dumps(doc))
    t = gt_tree(p)
    assert [(h["key"], h["depth"], h["parent"]) for h in t["headings"]] == [("scope", 0, -1), ("sites", 1, 0)]
    assert t["paragraphs"][0]["section"] == 0


def test_rules_baseline_numbering_parents_and_merges():
    blocks = [
        block("Protocol header", "Page-header", box=(0.1, 0.01, 0.9, 0.04)),
        block("3 Design", "Section-header"),
        block("3.1 Arms", "Section-header"),
        block("Patients are", box=(0.1, 0.8, 0.9, 0.86), ends_punct=False),
        block("randomised.", page=2, box=(0.1, 0.12, 0.9, 0.16), starts_lower=True),
    ]
    role, merge, parent = rules_predict(blocks)
    assert role == ["drop", "heading", "heading", "body", "body"]
    assert parent[2] == 1 and parent[1] == -1
    assert merge[4] == 1
    assert number_of("3.1 Arms") == "3.1" and number_of("Arms") == ""
    assert prev_kept(blocks)[1] == -1 and prev_kept(blocks)[4] == 3


def test_strip_numbering_keeps_years_and_plain_headings():
    assert strip_numbering("8.3.1 Physical Examinations") == "Physical Examinations"
    assert strip_numbering("8.3. Safety Assessments") == "Safety Assessments"
    assert strip_numbering("5.2\tSchedule of study assessments") == "Schedule of study assessments"
    assert strip_numbering("A.1 Background") == "Background"
    assert strip_numbering("IV. Results") == "Results"
    assert strip_numbering("2024 Annual Report") == "2024 Annual Report"
    assert strip_numbering("Study Design") == "Study Design"
    assert strip_numbering("12") == "12"                 # a bare number is left alone


def test_chart_keeps_title_notes_and_labels_not_data():
    raw = ("<chart type=\"multi_line\">\ntitle: Response by dose\naxis[x]: Day\nlegend[color]: items=Low ; High\n"
           "note: BL = Baseline\\; QD = once daily\nannotation: callout ; label=Primary analysis\n\n"
           "| Day | Low | High |\n| --- | --- | --- |\n| 1 | 50 | 70 |\n</chart>")
    assert chart_text(raw) == "Response by dose\nBL = Baseline; QD = once daily\nPrimary analysis"
    blocks = [block("Results", "Section-header"), block("ignored", "Chart", raw=raw), block("Table only", "Chart",
              raw="<chart type=\"bar\">\n| a | 1 |\n</chart>")]
    tree = assemble(blocks, ["heading", "body", "body"], [0, 0, 0], [-1, -1, -1])
    assert tree["section_objects"][0]["content"] == "Response by dose\nBL = Baseline; QD = once daily\nPrimary analysis"


def test_postprocess_drops_repeats_only_in_page_margins():
    blocks = []
    for p in (1, 2, 3):
        blocks.append(block("Study ABC-123 Protocol", page=p, box=(0.1, 0.03, 0.9, 0.06)))      # running header
        blocks.append(block("Batch No.: P95004 (10 mg)", page=p, box=(0.1, 0.4, 0.9, 0.43)))   # form field
    roles = postprocess_roles(blocks, ["body"] * 6)
    assert roles == ["drop", "body"] * 3                 # the running header goes, the repeated form field stays


def test_font_cues_relative_size_rank_and_bold():
    # chars: [centre x, centre y, height pt, bold, italic]; body text 10 pt, one 14 pt bold heading
    body = [[0.2 + 0.01 * i, 0.5, 10.0, 0.0, 0.0] for i in range(40)]
    head = [[0.2 + 0.01 * i, 0.2, 14.0, 1.0, 0.0] for i in range(10)]
    chars = {1: np.asarray(body + head, dtype=np.float32)}
    blocks = [block("Heading", box=(0.1, 0.18, 0.9, 0.22)), block("Body text", box=(0.1, 0.48, 0.9, 0.52)),
              block("picture", "Picture", box=(0.1, 0.7, 0.9, 0.9))]
    add_font_cues(blocks, chars)
    h, b, pic = (x["font"] for x in blocks)
    assert h["size_rank"] == 1 and h["bold"] == 1.0 and abs(h["size_rel"] - 1.4) < 1e-6
    assert b["size_rank"] == 0 and b["bold"] == 0.0 and b["size_rel"] == 1.0
    assert pic["chars"] == 0


def test_docx_rule_depths_prefer_numbering_and_reuse_lookalike_levels():
    pytest.importorskip("docx")
    from parse_finetune.docx_reader import rule_depths

    def para(text, outline=None, ilvl=None, num_depth=0, bold=True, style="normal"):
        return {"kind": "para", "text": text, "outline": outline, "ilvl": ilvl, "num_depth": num_depth,
                "size_rank": 0, "bold": bold, "italic": False, "underline": False, "size_rel": 0.0, "caps": False,
                "centered": False, "style": style}
    items = [para("Study duration", outline=0, ilvl=0, style="heading 1"),
             para("Titration Period"), para("Maintenance Period"), para("Transition Period"),
             para("Allowed Medicine", outline=3, ilvl=2, style="heading 4"),
             para("Prednisone", outline=3, ilvl=3, style="heading 4"),
             para("8.3.1 Physical Examinations", outline=0, num_depth=3, style="heading 1")]
    # unstyled look-alike siblings share a level; numbering beats a flat "Heading" style
    assert rule_depths(items, [1] * len(items)) == [0, 1, 1, 1, 2, 3, 2]
