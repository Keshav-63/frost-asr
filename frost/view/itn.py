"""Inverse text normalisation view (spec §4.7): numbers/units only.

Derived from committed words for display; committed ids/text are never
altered. Deliberately conservative: converts simple number-word sequences
(ones/teens/tens, hundred/thousand multipliers) to digits and hyphenates
a following unit (inch, watt, GB, Hz...). Everything else passes through.
"""

from __future__ import annotations

import re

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


def itn_view(text: str) -> str:
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        parsed = _number_at(words, i)
        if parsed is None:
            out.append(words[i])
            i += 1
            continue
        val, j = parsed
        piece = str(val)
        if j < len(words):
            unit = words[j].lower().strip(".,;:!?")
            if unit in _UNITS:
                piece = f"{val}-{_UNITS[unit]}"
                j += 1
        out.append(piece)
        i = j
    return re.sub(r"\s+", " ", " ".join(out)).strip()
