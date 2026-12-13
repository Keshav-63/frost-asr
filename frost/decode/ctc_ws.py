"""CTC word spotter (offline B0b form) + greedy word spans.

Simplified CTC-WS per Andrusenko et al. (arXiv 2406.07096): for candidate
spans (1-3 greedy words), score the hotword token path vs the greedy token
path over the span logits with the CTC forward algorithm; accept only if
score_hot + boost - score_greedy >= margin (false-accept control, spec §5.3).
Whole-file offline version: no streaming state. The streaming variant
(arXiv 2605.18222) carries active states across steps — adopted later in P3
if B0b shows promise.
"""

from __future__ import annotations

import math

from frost.decode.prefix_beam import _logadd

NEG = -1e30


def greedy_word_spans(ids, tokens: list[str], blank: int) -> list[dict]:
    """Collapse greedy ids into words with token-id lists and frame spans."""
    words: list[dict] = []
    cur_text, cur_f0, cur_toks = "", None, []
    prev = None
    for f, tid in enumerate(ids):
        tid = int(tid)
        if tid != prev and tid != blank:
            piece = tokens[tid]
            if piece.startswith("▁") and cur_text:
                words.append({"text": cur_text, "f0": cur_f0, "f1": f, "token_ids": cur_toks})
                cur_text, cur_f0, cur_toks = piece[1:], f, [tid]
            else:
                if cur_f0 is None:
                    cur_f0 = f
                cur_text += piece.lstrip("▁")
                cur_toks.append(tid)
        prev = tid
    if cur_text:
        words.append({"text": cur_text, "f0": cur_f0, "f1": len(ids), "token_ids": cur_toks})
    return words


def ctc_forward_logprob(logp_span, token_seq: list[int], blank: int) -> float:
    """CTC forward log-likelihood of token_seq over logp_span frames [T,V]."""
    import numpy as np

    if len(token_seq) == 0:
        return float(np.sum(logp_span[:, blank])) if len(logp_span) else 0.0
    # extended sequence with blanks between tokens
    ext: list[int] = [blank]
    for tok in token_seq:
        ext += [tok, blank]
    S = len(ext)
    alpha = [NEG] * S
    alpha[0] = float(logp_span[0, blank]) if len(logp_span) else NEG
    if S > 1 and len(logp_span):
        alpha[1] = float(logp_span[0, ext[1]])
    for t in range(1, len(logp_span)):
        new = [NEG] * S
        for s in range(S):
            lp = float(logp_span[t, ext[s]])
            acc = _logadd(alpha[s], new[s]) if False else alpha[s]  # stay
            if s - 1 >= 0:
                acc = _logadd(acc, alpha[s - 1])
            if s - 2 >= 0 and ext[s] != blank and ext[s] != ext[s - 2]:
                acc = _logadd(acc, alpha[s - 2])
            new[s] = acc + lp
        alpha = new
    if not len(logp_span):
        return NEG
    return float(_logadd(alpha[S - 1], alpha[S - 2] if S > 1 else NEG))


def spot_hotwords(logp, words: list[dict], paths: list[dict], blank: int, *,
                  boost: float = 0.0, margin: float = 0.0,
                  max_words_span: int = 3) -> tuple[list[str], list[dict]]:
    """Replace greedy words with hotword canonicals where acoustic evidence
    (with boost) beats the greedy path by >= margin over the same span.

    Returns (new_word_texts, accepted[{canonical, word_span, score_diff}])."""
    texts = [w["text"] for w in words]
    accepted: list[dict] = []
    i = 0
    while i < len(words):
        best = None  # (diff, j_end, canonical)
        for j in range(i, min(len(words), i + max_words_span)):
            f0, f1 = words[i]["f0"], words[j]["f1"]
            span = logp[f0:f1]
            if len(span) == 0:
                continue
            greedy_seq = [t for w in words[i:j + 1] for t in w["token_ids"]]
            greedy_score = ctc_forward_logprob(span, greedy_seq, blank)
            for hw in paths:
                cand_score = ctc_forward_logprob(span, hw["path"], blank)
                diff = cand_score + boost - greedy_score
                if diff >= margin and (best is None or diff > best[0]):
                    best = (diff, j, hw["canonical"])
        if best is not None:
            diff, j_end, canonical = best
            accepted.append({"canonical": canonical, "word_span": [i, j_end],
                             "score_diff": round(float(diff), 3),
                             "replaced": texts[i:j_end + 1]})
            texts[i:j_end + 1] = [canonical]
            i = j_end + 1
        else:
            i += 1
    return texts, accepted
