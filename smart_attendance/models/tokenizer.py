"""Byte-level byte-pair encoding (BPE) tokenizer.

Starting from the 256 bytes means any string can be encoded: there is no "unknown"
token, rare words just cost more tokens.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

PAD, BOS, EOS = 0, 1, 2
_SPECIAL = 3
_WORDS = re.compile(r" ?\S+|\s+")


def _merge(symbols: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges = [tuple(m) for m in (merges or [])]
        self._ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._bytes: dict[int, bytes] = {i + _SPECIAL: bytes([i]) for i in range(256)}
        for rank, (a, b) in enumerate(self.merges):
            self._bytes[256 + _SPECIAL + rank] = self._bytes[a] + self._bytes[b]
        self._cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + _SPECIAL + len(self.merges)

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 512) -> BPETokenizer:
        words: Counter[str] = Counter()
        for text in texts:
            words.update(_WORDS.findall(text))
        corpus = {
            word: tuple(b + _SPECIAL for b in word.encode("utf-8")) for word in words
        }
        merges: list[tuple[int, int]] = []
        while 256 + _SPECIAL + len(merges) < vocab_size:
            pairs: Counter[tuple[int, int]] = Counter()
            for word, symbols in corpus.items():
                for pair in zip(symbols, symbols[1:]):
                    pairs[pair] += words[word]
            if not pairs:
                break
            best, count = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if count < 2:
                break
            new_id = 256 + _SPECIAL + len(merges)
            merges.append(best)
            corpus = {word: _merge(symbols, best, new_id) for word, symbols in corpus.items()}
        return cls(merges)

    def _encode_word(self, word: str) -> tuple[int, ...]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        symbols = tuple(b + _SPECIAL for b in word.encode("utf-8"))
        while len(symbols) > 1:
            candidates = [p for p in zip(symbols, symbols[1:]) if p in self._ranks]
            if not candidates:
                break
            pair = min(candidates, key=self._ranks.__getitem__)  # earliest merge first
            symbols = _merge(symbols, pair, 256 + _SPECIAL + self._ranks[pair])
        self._cache[word] = symbols
        return symbols

    def encode(self, text: str) -> list[int]:
        return [i for word in _WORDS.findall(text) for i in self._encode_word(word)]

    def decode(self, ids: Iterable[int]) -> str:
        data = b"".join(self._bytes[int(i)] for i in ids if int(i) in self._bytes)
        return data.decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"merges": self.merges}))

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        return cls(json.loads(Path(path).read_text())["merges"])
