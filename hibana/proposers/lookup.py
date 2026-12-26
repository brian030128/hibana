"""Drafts copied from the request's own text (HIBANA_SPEC_LOOKUP): where its last MATCH tokens stood earlier in the
prompt or the reply, what followed them is drafted, more tokens than a trained block holds and at no draft cost.

The drafts are fixed by the text before them, so they are point masses to rejection sampling, and whether a round
takes them is decided before anything is drawn: greedy and sampled replies keep the acceptance rule in force."""
from __future__ import annotations

import numpy as np

MATCH = 12  # tokens that must recur; replies that do not copy lose under 0.5% from 12 on, up to 3% at 6 (45 logged replies)
REACH = 64  # the longest match compared, to choose between places


class Lookup:
    def __init__(self, tokens: int):
        self.tokens = tokens
        # a copied draft's chance of acceptance after the ones before it: a moving accepted / tested
        self.accepted, self.tested = 9.5, 10.0
        self.rounds = 0

    @property
    def rate(self) -> float:
        return self.accepted / self.tested

    def find(self, req) -> list[int] | None:
        """The `tokens` ids that followed the longest earlier match of the request's text (the latest of equals), which run
        on into the draft itself where the match reaches the text's end; None without a match."""
        ids = req.lookup_ids
        n, prompt = len(req.prompt_ids) + len(req.output_ids), len(req.prompt_ids)
        if ids is None or len(ids) < n:
            grown = np.empty(n + 1024, dtype=np.int32)
            have = 0 if ids is None else req.lookup_len
            if have:
                grown[:have] = ids[:have]
            else:
                grown[:prompt], have = req.prompt_ids, prompt
            ids, req.lookup_ids, req.lookup_len = grown, grown, have
        if req.lookup_len < n:
            ids[req.lookup_len:n] = req.output_ids[req.lookup_len - prompt:]
            req.lookup_len = n
        if n <= MATCH:
            return None
        at = np.flatnonzero(ids[MATCH - 1:n - 1] == ids[n - 1]) + MATCH  # where the text goes on after each earlier last token
        for back in range(2, MATCH + 1):
            at = at[ids[at - back] == ids[n - back]]
            if not len(at):
                return None
        for back in range(MATCH + 1, min(REACH, n) + 1):
            longer = at[at >= back]
            longer = longer[ids[longer - back] == ids[n - back]]
            if not len(longer):
                break
            at = longer
        start = int(at[-1])
        found = ids[start:min(n, start + self.tokens)].tolist()
        while len(found) < self.tokens:
            found += found[:self.tokens - len(found)]
        return found

    def observe(self, accepted: int, depth: int, keep: float = 0.98) -> None:
        self.accepted = keep * self.accepted + accepted
        self.tested = keep * self.tested + accepted + (accepted < depth)
