"""Tokenizer for the pinned snapshot, via the `tokenizers` library (no transformers)."""

from __future__ import annotations

import bisect
import collections
import json
import secrets
from pathlib import Path

from tokenizers import Tokenizer

SEEN = 8  # texts an encode can resume from


class SnapshotTokenizer:
    def __init__(self, snap: Path, text_tokens: tuple[str, ...] = ()):
        """`text_tokens`: added tokens that decode as text even where the vocabulary marks them special (Qwen4's
        tokenizer-compat marks <think> and <tool_call> special, which the Qwen3.8 vocabularies do not, so a decode that
        skips special tokens dropped the tags the reply parsers split on)."""
        self._tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
        if text_tokens:
            spec = json.loads(self._tok.to_str())
            for t in spec["added_tokens"]:
                if t["content"] in text_tokens:
                    t["special"] = False
            self._tok = Tokenizer.from_str(json.dumps(spec))
        self._resume()

    def _resume(self) -> None:
        """What `encode_with_offsets` resumes an encode by: the last texts and the added tokens that cut a text. The text
        after such a token encodes as it does alone, unless a step treats a text's first piece differently."""
        spec = json.loads(self._tok.to_str())
        steps = json.dumps([spec.get("normalizer"), spec.get("pre_tokenizer")])
        plain = not any(step in steps for step in ("Metaspace", "Prepend", '"add_prefix_space": true'))
        self._cuts = {t["id"] for t in spec["added_tokens"]
                      if plain and not (t["lstrip"] or t["rstrip"] or t["single_word"] or t["normalized"])}
        self._seen: collections.deque = collections.deque(maxlen=SEEN)

    def encode(self, text: str) -> list[int]:
        # The chat template already carries every special token, so never add any.
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """`encode`, and each token's (start, end) character span in `text`. A conversation's next turn encodes only what
        follows the last added token it shares with an earlier text (15K tokens: 1 ms instead of 28)."""
        ids, offsets = [], []
        for seen, seen_ids, seen_offsets in list(self._seen):
            low, high = 0, min(len(seen), len(text))  # the characters both start with
            while low < high:
                middle = (low + high + 1) // 2
                low, high = (middle, high) if seen[low:middle] == text[low:middle] else (low, middle - 1)
            i = bisect.bisect_right(seen_offsets, low, key=lambda span: span[1])
            while i and seen_ids[i - 1] not in self._cuts:
                i -= 1
            if i > len(ids):
                ids, offsets = seen_ids[:i], seen_offsets[:i]
        at = offsets[-1][1] if offsets else 0
        enc = self._tok.encode(text[at:], add_special_tokens=False)
        ids, offsets = ids + enc.ids, offsets + [(start + at, end + at) for start, end in enc.offsets]
        self._seen.append((text, ids, offsets))
        return ids, offsets

    def without_specials(self, ids: set[int]) -> SnapshotTokenizer:
        """This tokenizer with the added tokens `ids` matched in text no more: their strings encode as text."""
        # Random, since the renamed entry still matches: a request that knew it could write the hidden token.
        return self._renamed(lambda t: f"\x00hibana-unmatched-{secrets.token_hex(16)}\x00" if t["id"] in ids else t["content"])

    def with_markers(self, markers: dict[str, str]) -> SnapshotTokenizer:
        """This tokenizer with each added token of `markers` decoding as its marker, so that a reply parser tells the
        token from the same characters written as text."""
        return self._renamed(lambda t: markers.get(t["content"], t["content"]))

    def _renamed(self, content) -> SnapshotTokenizer:
        spec = json.loads(self._tok.to_str())
        for t in spec["added_tokens"]:  # keep each entry: dropping one renumbers the added tokens after it
            t["content"] = content(t)
        out = SnapshotTokenizer.__new__(SnapshotTokenizer)
        out._tok = Tokenizer.from_str(json.dumps(spec))
        out._resume()
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)
