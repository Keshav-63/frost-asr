"""CTC prefix beam search with optional word n-gram LM shallow fusion.

Standard prefix-beam (Hannun et al.) in log space:
  state per prefix = (log p_blank_ending, log p_nonblank_ending).
Frame pruning: tokens with logp <= log(1e-4) dropped (blank always kept);
blank-dominated frames (p(blank) > blank_skip) process blank only.

LM fusion: when an extension starts a new word (token piece begins with
'▁'), the just-completed word is scored: alpha * lm.logprob(word, context)
+ beta is added to that extension's log probability. Context = last (up to)
two completed words derived from the prefix itself, so no external LM state
needs threading through the beam. With alpha=beta=0 this is plain CTC beam.
"""

from __future__ import annotations

import math

NEG = -1e30


def _logadd(a: float, b: float) -> float:
    if a < -1e29:
        return b
    if b < -1e29:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _words_of(prefix: tuple[int, ...], tokens: list[str]) -> list[str]:
    words, cur = [], ""
    for tid in prefix:
        piece = tokens[tid]
        if piece.startswith("▁"):
            if cur:
                words.append(cur)
            cur = piece[1:]
        else:
            cur += piece
    if cur:
        words.append(cur)
    return words


def prefix_beam_search(logp, tokens: list[str], blank: int, *,
                       beam_width: int = 12, alpha: float = 0.0, beta: float = 0.0,
                       lm=None, prune_logp: float = math.log(1e-4),
                       blank_skip: float = 0.999,
                       topk_cap: int = 24) -> tuple[tuple[int, ...], float]:
    """logp: [T, V] numpy array of log-probs. Returns (best_prefix_ids, score)."""
    import numpy as np

    # prefix -> [log_pb, log_pnb]
    beam: dict[tuple[int, ...], list[float]] = {(): [0.0, NEG]}
    T = logp.shape[0]
    for t in range(T):
        frame = logp[t]
        if math.exp(float(frame[blank])) > blank_skip:
            cand = [(blank, float(frame[blank]))]
        else:
            idx = np.argsort(-frame)[:topk_cap]
            cand = [(int(j), float(frame[j])) for j in idx if frame[j] > prune_logp]
            if all(j != blank for j, _ in cand):
                cand.append((blank, float(frame[blank])))
        new_beam: dict[tuple[int, ...], list[float]] = {}

        def add(prefix, slot, val):
            cur = new_beam.setdefault(prefix, [NEG, NEG])
            cur[slot] = _logadd(cur[slot], val)

        for prefix, (pb, pnb) in beam.items():
            ptot = _logadd(pb, pnb)
            last = prefix[-1] if prefix else None
            for tok, lp in cand:
                if tok == blank:
                    add(prefix, 0, ptot + lp)
                elif tok == last:
                    add(prefix, 1, pnb + lp)  # repeat collapses (no blank needed in output)
                    add(prefix + (tok,), 1, pb + lp)  # blank-separated repeat = new token
                else:
                    score = ptot + lp
                    if lm is not None and (alpha != 0.0 or beta != 0.0) \
                            and tokens[tok].startswith("▁") and prefix:
                        done_words = _words_of(prefix, tokens)
                        if done_words:
                            ctx = tuple(done_words[-2:])
                            score += alpha * lm.logprob(done_words[-1], ctx) + beta
                    add(prefix + (tok,), 1, score)
        if len(new_beam) > beam_width:
            ranked = sorted(new_beam.items(),
                            key=lambda kv: _logadd(kv[1][0], kv[1][1]), reverse=True)
            new_beam = dict(ranked[:beam_width])
        beam = new_beam
        if not beam:
            beam = {(): [0.0, NEG]}

    def _final_score(item):
        # Selection must include the last word's LM score (not yet scored at
        # any extension), else short hypotheses dodge LM penalties entirely.
        prefix, (pb, pnb) = item
        s = _logadd(pb, pnb)
        if lm is not None and (alpha != 0.0 or beta != 0.0) and prefix:
            done_words = _words_of(prefix, tokens)
            if done_words:
                s += alpha * lm.logprob(done_words[-1], tuple(done_words[-2:-1])) + beta
        return s

    best_prefix, best_state = max(beam.items(), key=_final_score)
    return best_prefix, float(_final_score((best_prefix, best_state)))


def decode_prefix(prefix: tuple[int, ...], tokens: list[str]) -> str:
    return " ".join(_words_of(prefix, tokens))
