"""NVIDIA helpers that ship with the Nemotron 3.5 Parse model snapshot, loaded from there at runtime.

The post-processing package (nemotron_parse, OpenMDW-1.1) and the tokenizer stay in the downloaded snapshot; this
repository does not copy them. Pass the snapshot folder (or a fine-tuned serving folder that keeps those files).
"""
import bisect
import functools
import json
import sys
from pathlib import Path


@functools.lru_cache(maxsize=None)
def postprocessing(model_dir: str):
    """NVIDIA's nemotron_parse.postprocessing module from the given model folder."""
    sys.path.insert(0, str(model_dir))
    try:
        from nemotron_parse import postprocessing as pp
    finally:
        sys.path.remove(str(model_dir))
    return pp


class CoordinateGrid:
    """The coordinate tokens the tokenizer knows, for snapping boxes to values the model can emit."""

    def __init__(self, model_dir: str):
        tok = json.load(open(Path(model_dir) / "tokenizer.json"))
        vocab = tok["model"]["vocab"]
        names = set(vocab) if isinstance(vocab, dict) else {v[0] for v in vocab}
        names |= {a["content"] for a in tok.get("added_tokens", [])}
        self.x = self._axis(names, "<x_")
        self.y = self._axis(names, "<y_")

    @staticmethod
    def _axis(names: set[str], prefix: str) -> tuple[list[float], list[str]]:
        pairs = sorted((float(n[len(prefix):-1]), n) for n in names if n.startswith(prefix) and n.endswith(">"))
        return [p[0] for p in pairs], [p[1] for p in pairs]

    @staticmethod
    def _snap(axis: tuple[list[float], list[str]], v: float) -> str:
        values, tokens = axis
        i = bisect.bisect_left(values, v)
        if i == 0:
            return tokens[0]
        if i == len(values):
            return tokens[-1]
        return tokens[i] if values[i] - v < v - values[i - 1] else tokens[i - 1]

    def point(self, x: float, y: float) -> str:
        return self._snap(self.x, x) + self._snap(self.y, y)


@functools.lru_cache(maxsize=None)
def coordinate_grid(model_dir: str) -> CoordinateGrid:
    return CoordinateGrid(model_dir)
