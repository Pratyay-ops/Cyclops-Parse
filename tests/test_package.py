"""The single-file release: trees as arrays, pack / check / unpack / serving folder, on tiny synthetic models."""
import numpy as np
import pytest

from parse_finetune import package
from parse_finetune.docstruct_model import build_model

torch = pytest.importorskip("torch")
load_file = pytest.importorskip("safetensors.torch").load_file
save_file = pytest.importorskip("safetensors.torch").save_file
HistGradientBoostingClassifier = pytest.importorskip("sklearn.ensemble").HistGradientBoostingClassifier
DocxModel = pytest.importorskip("parse_finetune.docx_reader").DocxModel   # needs python-docx


def data(n=400, d=6, classes=2, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + X[:, 1] > 0).astype(int) if classes == 2 else np.digitize(X[:, 0], [-1, 0, 1])
    X[rng.random(X.shape) < 0.1] = np.nan   # missing values follow each node's learned side
    return X, y


@pytest.mark.parametrize("classes", [2, 4])
def test_tree_arrays_give_scikit_learn_probabilities(classes):
    X, y = data(classes=classes)
    est = HistGradientBoostingClassifier(max_iter=40, random_state=0).fit(X, y)
    packed = package.TreeEnsemble(package.trees_to_arrays(est))
    Xt, _ = data(n=300, classes=classes, seed=1)
    assert np.abs(packed.predict_proba(Xt) - est.predict_proba(Xt)).max() < 1e-9
    assert (packed.predict(Xt) == est.predict(Xt)).all()


@pytest.fixture
def parts(tmp_path):
    parser = tmp_path / "parser"
    (parser / "nemotron_parse").mkdir(parents=True)
    save_file({"decoder.w": torch.randn(4, 4), "encoder.b": torch.randn(4)}, str(parser / "model.safetensors"))
    (parser / "config.json").write_text("{}")
    (parser / "README.md").write_text("base model card")
    (parser / "nemotron_parse" / "postprocessing.py").write_text("")
    seeds = []
    for i in range(2):
        model = build_model(20, 8)
        seeds.append(tmp_path / f"seed{i}.pt")
        torch.save({"state": model.state_dict(), "n_num": 20, "d_emb": 8, "log": []}, seeds[-1])
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    save_file({"embeddings.weight": torch.randn(10, 8)}, str(encoder / "model.safetensors"))
    (encoder / "tokenizer.json").write_text("{}")
    X, y = data(n=300, d=73)
    docx = DocxModel()
    docx.head.set_params(max_iter=20)
    docx.depth.set_params(max_iter=20)
    docx.fit([(np.nan_to_num(X), y, np.digitize(np.nan_to_num(X[:, 2]), [-1, 0, 1]))])
    docx.save(tmp_path / "docx.pkl")
    cue = DocxModel()
    cue.head.set_params(max_iter=15)
    cue.depth.set_params(max_iter=15)
    cue.fit([(np.nan_to_num(X), 1 - y, np.digitize(np.nan_to_num(X[:, 3]), [-1, 0, 1]))])
    cue.uses_visual = True
    cue.save(tmp_path / "docx_cue.pkl")
    return parser, seeds, encoder, tmp_path / "docx.pkl"


def test_pack_check_and_read_back(parts, tmp_path):
    parser, seeds, encoder, docx = parts
    release = tmp_path / "release"
    package.pack(parser, seeds, encoder, docx, release)
    names = set(load_file(str(release / "model.safetensors")))
    assert {"decoder.w", "encoder.b"} <= names                              # parser under its own names
    assert any(n.startswith("docstruct.seed2.") for n in names) and "docstruct.encoder.embeddings.weight" in names
    assert any(n.startswith("docx.head.") for n in names) and not list(release.glob("*.pkl"))
    assert (release / "BASE_MODEL_CARD.md").read_text() == "base model card" and (release / "encoder/tokenizer.json").exists()
    assert package.is_release(release) and not package.is_release(parser)
    assert package.check(release, parser, seeds, encoder, docx) == []
    X, _ = data(n=50, d=73, seed=3)
    packed, original = package.load_docx(release), DocxModel.load(docx)
    for name in ("head", "depth"):
        assert np.abs(getattr(packed, name).predict_proba(X) - getattr(original, name).predict_proba(X)).max() < 1e-9
    assert (packed.threshold, packed.depth_mode) == (original.threshold, original.depth_mode)
    with pytest.raises(FileExistsError):
        package.pack(parser, seeds, encoder, docx, release)


def test_serving_folder_holds_only_the_parser(parts, tmp_path):
    parser, seeds, encoder, docx = parts
    package.pack(parser, seeds, encoder, docx, tmp_path / "release")
    served = package.serving_folder(tmp_path / "release", tmp_path / "served")
    assert set(load_file(str(served / "model.safetensors"))) == {"decoder.w", "encoder.b"}
    assert (served / "config.json").exists() and (served / "nemotron_parse/postprocessing.py").exists()
    assert not (served / "encoder").exists()


def test_check_reports_a_changed_part(parts, tmp_path):
    parser, seeds, encoder, docx = parts
    package.pack(parser, seeds, encoder, docx, tmp_path / "release")
    save_file({"embeddings.weight": torch.randn(10, 8)}, str(encoder / "model.safetensors"))
    assert package.check(tmp_path / "release", parser, seeds, encoder, docx) == [
        "encoder tensor embeddings.weight differs"]


def test_pack_reads_an_exported_fine_tune(parts, tmp_path):
    """export.py writes the parser as shards with an index and a serving_source.json that records local paths."""
    parser, seeds, encoder, docx = parts
    tensors = load_file(str(parser / "model.safetensors"))
    (parser / "model.safetensors").unlink()
    save_file({"decoder.w": tensors["decoder.w"]}, str(parser / "model-00001-of-00002.safetensors"))
    save_file({"encoder.b": tensors["encoder.b"]}, str(parser / "model-00002-of-00002.safetensors"))
    (parser / "model.safetensors.index.json").write_text("{}")
    (parser / "serving_source.json").write_text('{"base": "/some/local/path"}')
    release = tmp_path / "release"
    package.pack(parser, seeds, encoder, docx, release)
    assert {"decoder.w", "encoder.b"} <= set(load_file(str(release / "model.safetensors")))
    assert not list(release.glob("model-0000*")) and not (release / "model.safetensors.index.json").exists()
    assert not (release / "serving_source.json").exists()
    assert package.check(release, parser, seeds, encoder, docx) == []


def test_release_can_hold_the_cue_classifier_too(parts, tmp_path):
    parser, seeds, encoder, docx = parts
    cue = tmp_path / "docx_cue.pkl"
    plain = tmp_path / "plain"
    package.pack(parser, seeds, encoder, docx, plain)
    assert not package.has_docx_cue(plain)
    with pytest.raises(KeyError):
        package.load_docx(plain, cue=True)
    release = tmp_path / "release"
    package.pack(parser, seeds, encoder, docx, release, docx_cue=cue)
    assert package.has_docx_cue(release)
    assert package.check(release, parser, seeds, encoder, docx, cue) == []
    assert package.check(release, parser, seeds, encoder, docx) == [
        "the release holds a cue DOCX classifier that was not checked (give --docx-cue)"]
    X, _ = data(n=50, d=73, seed=4)
    for flag, path in ((False, docx), (True, cue)):
        packed, original = package.load_docx(release, cue=flag), DocxModel.load(path)
        assert packed.uses_visual is flag
        assert np.abs(packed.head.predict_proba(X) - original.head.predict_proba(X)).max() < 1e-9
    with pytest.raises(ValueError, match="needs the page route"):
        package.pack(parser, seeds, encoder, docx, tmp_path / "wrong", docx_cue=docx)   # a no-cue model as the cue one
