"""Document structure: tree assembly, the hierarchy metric and the rule baseline (no model, no GPU)."""
import json

from parse_finetune.docstruct import assemble, gt_tree, heading_parents, hierarchy_scores
from parse_finetune.docstruct_model import number_of, prev_kept, rules_predict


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
    assert sec["heading"] == "1 Introduction"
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
    assert top == ["1 Scope", "2 Methods"]
    assert tree["section_objects"][0]["children"][0]["heading"] == "1.1 Sites"
    assert tree["section_objects"][1]["children"][0]["heading"] == "1.2 Late"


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
