"""Pruned word n-gram LM (trigram, backoff + add-k smoothing).

Built from plain texts (sentences split on whitespace). Words are keyed with
the same normalization as the evidence gate (casefold + edge punctuation
strip) so beam-search word completions score consistently. This is a pilot
LM for B0b measurement: corpus must be recorded by the caller (experiment
script logs sources). No external KenLM dependency.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable

from frost.emission import _key

_ADD_K = 0.1
_FLOOR = 1e-9


class NGramLM:
    def __init__(self, unigram, bigram, trigram, bigram_ctx, trigram_ctx, vocab_size):
        self.unigram = unigram
        self.bigram = bigram
        self.trigram = trigram
        self.bigram_ctx = bigram_ctx
        self.trigram_ctx = trigram_ctx
        self.vocab_size = max(1, vocab_size)
        self.total = sum(unigram.values())

    @classmethod
    def build(cls, texts: Iterable[str]) -> "NGramLM":
        uni: Counter = Counter()
        bi: Counter = Counter()
        tri: Counter = Counter()
        bi_ctx: Counter = Counter()
        tri_ctx: Counter = Counter()
        for text in texts:
            words = [_key(w) for w in text.split()]
            words = [w for w in words if w]
            for i, w in enumerate(words):
                uni[w] += 1
                if i >= 1:
                    bi[(words[i - 1], w)] += 1
                    bi_ctx[words[i - 1]] += 1
                if i >= 2:
                    tri[(words[i - 2], words[i - 1], w)] += 1
                    tri_ctx[(words[i - 2], words[i - 1])] += 1
        return cls(uni, bi, tri, bi_ctx, tri_ctx, len(uni) + 1)

    def logprob(self, word: str, ctx: tuple[str, ...] = ()) -> float:
        w = _key(word)
        if not w:
            return math.log(_FLOOR)
        ctxk = tuple(_key(c) for c in ctx)
        V = self.vocab_size
        if len(ctxk) >= 2 and self.trigram_ctx.get(ctxk[-2:], 0) > 0:
            c = self.trigram.get((ctxk[-2], ctxk[-1], w), 0)
            p = (c + _ADD_K) / (self.trigram_ctx[ctxk[-2:]] + _ADD_K * V)
        elif len(ctxk) >= 1 and self.bigram_ctx.get(ctxk[-1], 0) > 0:
            c = self.bigram.get((ctxk[-1], w), 0)
            p = (c + _ADD_K) / (self.bigram_ctx[ctxk[-1]] + _ADD_K * V)
        else:
            c = self.unigram.get(w, 0)
            p = (c + _ADD_K) / (self.total + _ADD_K * V)
        return math.log(max(p, _FLOOR))
