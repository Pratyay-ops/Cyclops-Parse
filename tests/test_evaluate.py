"""Scoring rules of parse_finetune.evaluate.score that do not need the model's post-processing code."""
from parse_finetune.evaluate import score


def doc(text: str = "", tables: list[list[str]] | None = None, headings: list[str] | None = None) -> dict:
    tables = tables or []
    return {"text": text, "full": "\n".join([text] + [" ".join(t) for t in tables]), "headings": headings or [],
            "tables": tables, "hf": 0}


def test_body_text_is_scored_where_the_ground_truth_has_some():
    out = score(doc("Purpose and scope of the study"), doc("Purpose and scope of the study"))
    assert out["text_sim"] == 1.0 and out["word_f1"] == 1.0 and out["word_f1_full"] == 1.0


def test_a_document_without_body_text_has_no_text_score():
    gt = doc(tables=[["Visit", "Day 1"]])
    for src in (doc(), doc("Visit Day 1")):                       # silence and stray text alike: no text score
        out = score(gt, src)
        assert "text_sim" not in out and "word_f1" not in out and out["gt_words"] == 0
        assert "table_cell_f1" in out and "word_f1_full" in out   # its table and full-text scores remain
