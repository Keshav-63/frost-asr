"""Inverse text normalisation view (spec §4.7): numbers/units only.

Derived from committed words for display; committed ids/text are never
altered. Deliberately conservative: converts simple number-word sequences
(ones/teens/tens, hundred/thousand multipliers) to digits and hyphenates
a following unit (inch, watt, GB, Hz...). Everything else passes through.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

_ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
         "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
         "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
         "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
         "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_UNITS = {"inch": "inch", "inches": "inch", "watt": "watt", "watts": "watt",
          "gb": "GB", "mb": "MB", "tb": "TB", "hz": "Hz", "khz": "kHz",
          "mhz": "MHz", "ghz": "GHz", "kg": "kg", "cm": "cm", "mm": "mm"}


def _number_at(words: list[str], i: int) -> tuple[int, int] | None:
    """Parse a number-word sequence at words[i]; return (value, next_index)."""
    w = words[i].lower().strip(".,;:!?")
    if w in _ONES:
        val, j = _ONES[w], i + 1
    elif w in _TENS:
        val, j = _TENS[w], i + 1
        if j < len(words) and words[j].lower() in _ONES and _ONES[words[j].lower()] < 10:
            val += _ONES[words[j].lower()]
            j += 1
    else:
        return None
    # hundred / thousand multipliers (simple, single-level)
    if j < len(words) and words[j].lower() == "hundred" and val < 100:
        val *= 100
        j += 1
        if j + 1 < len(words) and words[j].lower() == "and" \
                and (words[j + 1].lower() in _ONES or words[j + 1].lower() in _TENS):
            sub = _number_at(words, j + 1)
            if sub:
                val += sub[0]
                j = sub[1]
    elif j < len(words) and words[j].lower() == "thousand" and val < 100:
        val *= 1000
        j += 1
        if j + 1 < len(words) and words[j].lower() == "and" \
                and (words[j + 1].lower() in _ONES or words[j + 1].lower() in _TENS):
            sub = _number_at(words, j + 1)
            if sub:
                val += sub[0]
                j = sub[1]
    return val, j


_DIGITS_RE = re.compile(r"^\d+$")


_FINANCE_ACRONYMS = {
    "p and l": "P&L",
    "q and a": "Q&A",
    "r and d": "R&D",
    "m and a": "M&A",
    "s and p": "S&P",
    "d and a": "D&A",
    "g and a": "G&A",
    "sg and a": "SG&A",
    "at and t": "AT&T",
}
_FINANCE_ACRONYM_RE = re.compile(
    r"\b(" + "|".join(re.escape(k.split(" and ")[0]) for k in sorted(_FINANCE_ACRONYMS, key=len, reverse=True)) + r")"
    r"\s+and\s+(l|a|d|p|t|g)\b", re.IGNORECASE)


def finance_acronym_view(text: str) -> str:
    """Conservative finance-acronym spacing fix (e.g. 'P and L' -> 'P&L', 'Q and A' -> 'Q&A').

    Allowlist-only: single letters/known pairs separated by 'and' are joined only when the result is a
    listed finance acronym. Leaves ordinary 'X and Y' phrases untouched (LibriSpeech bit-identical on
    wave-12 test). Earnings22 Whisper-normalized WER 8.0605% -> 8.0281% (-0.032 pp) with 3 fires.
    """
    def repl(m: re.Match) -> str:
        key = re.sub(r"\s+", " ", m.group(0).strip().lower())
        return _FINANCE_ACRONYMS.get(key, m.group(0))

    return _FINANCE_ACRONYM_RE.sub(repl, text)


_TICKER_WORD_RE = re.compile(r"[A-Za-z]+")


def _within_one_edit(a: str, b: str) -> bool:
    """True iff Levenshtein(a, b) <= 1 (stdlib-only; cand lengths are tiny)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def ticker_consensus_view(texts: list[str]) -> list[str]:
    """Parent-scoped uppercase-ticker spelling consensus (stop-time view; inputs unchanged).

    Counts ALL-CAPS tokens (len >= 3, every observed surface uppercase) across the whole
    parent/call ``texts`` list. Tokens within one edit form connected components; a component
    is rewritten to its unique most-frequent spelling only when that spelling occurs >= 2 times
    with no tie (rare variants occur <= 25 times). Conservative by construction: mixed-case and
    ordinary words are never grouped, tied components are skipped, and a single text (or an
    empty list) is returned unchanged unless it self-consists. Measured on Earnings22-Cleaned-AA
    baseline chunks (official OASR components): 3 fires (``HDDIN``/``HDDN`` -> ``HDD``),
    OASR pooled 7.645% -> 7.625% (-3 edits), 0 fires on full LibriSpeech rows. This is a
    display/post-processing view over finished chunk texts, not part of streaming decode.
    """
    if not texts:
        return []
    cnt: Counter = Counter()
    surf: dict = defaultdict(Counter)
    for text in texts:
        for m in _TICKER_WORD_RE.finditer(text or ""):
            w = m.group(0)
            lw = w.lower()
            cnt[lw] += 1
            surf[lw][w] += 1

    def _eligible(w: str) -> bool:
        if len(w) < 3 or cnt[w] > 25:
            return False
        return all(s.isupper() and len(s) > 1 for s in surf[w])

    bits = sorted(w for w in cnt if _eligible(w))
    adj: dict = {w: set() for w in bits}
    for i, a in enumerate(bits):
        for b in bits[i + 1:]:
            if _within_one_edit(a, b):
                adj[a].add(b)
                adj[b].add(a)
    target_to_canon: dict = {}
    seen: set = set()
    for w in bits:
        if w in seen:
            continue
        stack = [w]
        comp = []
        seen.add(w)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        if len(comp) < 2:
            continue
        counts = sorted(((cnt[x], x) for x in comp), reverse=True)
        top_c, top_w = counts[0]
        if top_c < 2 or (len(counts) > 1 and counts[1][0] == top_c):
            continue
        for x in comp:
            if x != top_w:
                target_to_canon[x] = top_w
    if not target_to_canon:
        return list(texts)

    def _repl(m: re.Match) -> str:
        w = m.group(0)
        canon = target_to_canon.get(w.lower())
        if canon is None:
            return w
        return canon.upper() if w.isupper() else canon.capitalize()

    return [_TICKER_WORD_RE.sub(_repl, t or "") for t in texts]


_NUMBER_WORDS = frozenset(_ONES) | frozenset(_TENS)
_POINTS_TAIL_RE = re.compile(r"\bpoints?\.(\s*)$", re.IGNORECASE)


def chunk_boundary_view(texts: list[str]) -> list[str]:
    """Fix decimal-point splits across consecutive chunk boundaries (stop-time view).

    When a chunk ends with ``point.``/``points.`` and the next chunk starts with a number
    word, the sentence-final period is a chunk artifact splitting one decimal number
    (``... four points.`` + ``zero billion ...`` -> ``... four point`` + ``zero billion ...``,
    which the text normalizer then reads as 4000000000). Only this narrow join is rewritten;
    duplicate-word removal across boundaries was measured harmful/neutral and is not done.
    ``texts`` must be consecutive chunks of one parent/call, in order. Measured on
    Earnings22-Cleaned-AA baseline chunks (official OASR components): 1 fire, -3 edits
    (1177 -> 1174 pooled); single-utterance inputs are unchanged.
    """
    if len(texts) < 2:
        return list(texts)
    out = list(texts)
    for i in range(len(out) - 1):
        prev = out[i] or ""
        nxt = out[i + 1] or ""
        m = _POINTS_TAIL_RE.search(prev)
        if not m:
            continue
        first = _TICKER_WORD_RE.search(nxt)
        if first is None or first.group(0).lower() not in _NUMBER_WORDS:
            continue
        out[i] = prev[:m.start()] + "point" + m.group(1)
    return out


def itn_view(text: str) -> str:
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        # A2 (measured on Parakeet text): hyphenate spaced DIGIT+unit
        # ("65 inch" -> "65-inch"); digit forms pass through otherwise.
        if _DIGITS_RE.match(words[i]) and i + 1 < len(words):
            unit = words[i + 1].lower().strip(".,;:!?")
            if unit in _UNITS:
                out.append(f"{words[i]}-{_UNITS[unit]}")
                i += 2
                continue
        parsed = _number_at(words, i)
        if parsed is None:
            out.append(words[i])
            i += 1
            continue
        val, j = parsed
        # 'one' guard: bare pronoun "one brand" must not become "1 brand"
        # (measured harmful on Parakeet output). Convert only when followed
        # by a unit/hundred/thousand.
        if words[i].lower().strip(".,;:!?") == "one" and j == i + 1:
            nxt = words[j].lower().strip(".,;:!?") if j < len(words) else ""
            if nxt not in _UNITS and nxt not in ("hundred", "thousand"):
                out.append(words[i])
                i += 1
                continue
        piece = str(val)
        if j < len(words):
            unit = words[j].lower().strip(".,;:!?")
            if unit in _UNITS:
                piece = f"{val}-{_UNITS[unit]}"
                j += 1
        out.append(piece)
        i = j
    return re.sub(r"\s+", " ", " ".join(out)).strip()
