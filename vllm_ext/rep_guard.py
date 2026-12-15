"""Repetition guard for Nemotron Parse served by vLLM (Model Runner V2 logits-processor interface).

The rule is the one NVIDIA ships with the model as RepetitionStopProcessor (for an older vLLM interface): when the
output ends with more than REP_GUARD_MAX consecutive copies of the same 1-5-token n-gram, the next token is limited to
the x-coordinate tokens. That closes the current block (its end coordinates and class follow) instead of letting a
degenerate loop run to the token limit. This file is an independent implementation for the V2 interface, vectorized
in torch with no host synchronization.

Under speculative decoding a request owns one logits row per draft position; a row's history is the committed output
(req_states.all_token_ids from prompt_len to total_len) followed by the draft tokens before that position
(ctx.input_ids, where local position 0 is the last committed token), the same layout vLLM's bad-words filter uses.

The default of 30 copies sits above the longest legitimate run in the base model's outputs on our protocol and SOP
documents (19 copies, in a table) while still stopping a loop within about 150 tokens.

Environment: REP_GUARD_MAX (default 30), REP_GUARD_NGRAMS (default 1,2,3,4,5).
Load with: --logits-processors rep_guard:RepetitionGuard, with this folder on PYTHONPATH (scripts/serve_vllm.sh
REP_GUARD=1 does both).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)


def _coordinate_x_ids(model_dir: Path) -> list[int]:
    tok = json.load(open(model_dir / "tokenizer.json"))
    vocab = tok["model"]["vocab"]
    ids = dict(vocab) if isinstance(vocab, dict) else {}
    ids.update({a["content"]: a["id"] for a in tok.get("added_tokens", [])})
    return sorted(i for t, i in ids.items() if t.startswith("<x_") and t.endswith(">"))


class RepetitionGuard(LogitsProcessor):
    def __init__(self, vllm_config, req_states: LogitsProcRequestState):
        self.req_states = req_states
        self.max_copies = int(os.environ.get("REP_GUARD_MAX", "30"))
        self.ngrams = [int(x) for x in os.environ.get("REP_GUARD_NGRAMS", "1,2,3,4,5").split(",") if x.strip()]
        self.window = max(self.ngrams) * (self.max_copies + 1)
        device = req_states.device
        mc = vllm_config.model_config
        x_ids = _coordinate_x_ids(Path(mc.tokenizer or mc.model))
        if not x_ids:
            raise RuntimeError("rep_guard: no <x_...> coordinate tokens in tokenizer.json")
        self.x_ids = torch.tensor(x_ids, device=device)
        self.offsets = torch.arange(self.window, device=device)
        self._not_x = None  # [vocab] bool, built on first apply() to match the logits width

    def add_request(self, req_idx: int, sampling_params) -> bool:
        return True

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        rs = self.req_states
        if self._not_x is None or self._not_x.numel() != logits.shape[1]:
            not_x = torch.ones(logits.shape[1], dtype=torch.bool, device=logits.device)
            not_x[self.x_ids[self.x_ids < logits.shape[1]]] = False
            self._not_x = not_x
        rows = logits.shape[0]
        idx = ctx.expanded_idx_mapping.long()
        pos = ctx.expanded_local_pos.long()
        prompt_len = rs.prompt_len.gpu[idx].long()
        out_len = rs.total_len.gpu[idx].long() - prompt_len
        hist = (out_len + pos)[:, None] - self.window + self.offsets[None, :]   # output positions, rows x window
        all_tok = rs.all_token_ids.gpu
        col = (prompt_len[:, None] + hist).clamp(0, all_tok.shape[1] - 1)
        committed = all_tok[idx[:, None], col].long()
        first = torch.arange(rows, device=logits.device) - pos                     # row of local position 0
        spec_at = (first[:, None] + (hist - out_len[:, None]) + 1).clamp(0, ctx.input_ids.shape[0] - 1)
        drafted = ctx.input_ids[spec_at].long()
        tok = torch.where(hist >= out_len[:, None], drafted, committed)
        tok = torch.where(hist >= 0, tok, -1 - self.offsets[None, :])               # missing history never matches
        flagged = torch.zeros(rows, dtype=torch.bool, device=logits.device)
        for n in self.ngrams:
            span = n * self.max_copies                                              # max_copies + 1 copies in a row
            if n <= 0 or span + n > self.window:
                continue
            flagged |= (tok[:, -span:] == tok[:, -span - n:-n]).all(dim=1)
        logits.masked_fill_(flagged[:, None] & self._not_x[None, :], float("-inf"))
        return logits
