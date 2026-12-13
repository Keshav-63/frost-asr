#!/usr/bin/env python3
"""Offline trace-replay diagnostic for ctxwin commit signals.

Input: ctx_trace.py output (per-window argmax ids + maxprob/entropy, final
pieces with frame spans). Labels: hyp words aligned to ref words (difflib
matching blocks). For each hyp word, features from the committing window and
cross-window stability. Reports Mann-Whitney AUC per feature for
wrong-word detection. AUC ~0.5 = useless signal; >0.7 = actionable gate.
"""
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def auc(scores, labels):
    """P(score_pos > score_neg) with tie handling. labels: 1=wrong word."""
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def word_spans(pieces, spans):
    """Group pieces into words (▁-separated), return [(word, f0, f1)]."""
    words, cur, f0 = [], [], None
    for piece, (a, b) in zip(pieces, spans):
        if piece.startswith("▁"):
            if cur:
                words.append(("".join(cur), f0, prev_b))
            cur, f0 = [], a
        if f0 is None:
            f0 = a
        cur.append(piece.replace("▁", ""))
        prev_b = b
    if cur:
        words.append(("".join(cur), f0, prev_b))
    return words


def main(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    feats = {k: [] for k in ["neg_maxprob_mean", "neg_maxprob_min", "entropy_mean",
                             "instability", "edge_margin_inv"]}
    labels = []
    n_fixable = n_wrong = 0
    for row in d["rows"]:
        ref_words = row["ref"].split()
        ws = word_spans(row["pieces"], row["spans"])
        hyp_words = [w for w, _, _ in ws]
        sm = SequenceMatcher(None, ref_words, hyp_words, autojunk=False)
        correct = set()
        for i, j, n in sm.get_matching_blocks():
            correct.update(range(j, j + n))
        windows = row["windows"]
        committed = row["committed_ids"]
        for wi_word, (w, f0, f1) in enumerate(ws):
            if f1 <= f0:
                continue
            cw = row["committed_from_window"][f0]
            win = windows[cw]
            off = f0 - win["start_enc"]
            mp = win["maxprob"][off:off + (f1 - f0)]
            en = win["entropy"][off:off + (f1 - f0)]
            if not mp:
                continue
            # stability: fraction of covering windows agreeing with committed id per frame
            agree_fracs = []
            for g in range(f0, f1):
                if g >= len(committed):
                    break
                cov = [x for x in windows if x["start_enc"] <= g < x["start_enc"] + x["n_enc"]]
                agree = sum(1 for x in cov if x["ids"][g - x["start_enc"]] == committed[g])
                agree_fracs.append(agree / len(cov) if cov else 1.0)
            wrong = 0 if wi_word in correct else 1
            labels.append(wrong)
            feats["neg_maxprob_mean"].append(-sum(mp) / len(mp))
            feats["neg_maxprob_min"].append(-min(mp))
            feats["entropy_mean"].append(sum(en) / len(en))
            feats["instability"].append(1.0 - (sum(agree_fracs) / len(agree_fracs) if agree_fracs else 1.0))
            feats["edge_margin_inv"].append(1.0 / (1 + max(0, win["start_enc"] + win["n_enc"] - f1)))
            # fixable: wrong word whose frames later windows mostly disagree with committed id
            if wrong:
                n_wrong += 1
                if agree_fracs and sum(agree_fracs) / len(agree_fracs) < 0.6:
                    n_fixable += 1
    print(f"words analysed: {len(labels)}  wrong: {sum(labels)}")
    for k, v in feats.items():
        a = auc(v, labels)
        print(f"{k:>18} AUC={a:.3f}" if a is not None else f"{k:>18} AUC=n/a")
    print(f"wrong words: {n_wrong}, of which low-stability (<0.6 agree): {n_fixable}")
    inst = feats["instability"]  # >0.4 <=> agree < 0.6
    low = [l for s, l in zip(inst, labels) if s > 0.4]
    if low:
        prec = sum(low) / len(low)
        print(f"low-stability words: {len(low)} of {len(labels)}; precision(wrong|low)={prec:.2f} "
              f"recall={sum(low) / max(1, sum(labels)):.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/ctx_trace_mucs20.json")
