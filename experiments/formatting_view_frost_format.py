"""Derived formatting view prototype for Parakeet-TDT English transcripts (TEMP).

Raw committed text is immutable.  Everything here is a pure function of raw
text (or an append-only accumulator that never edits already-formatted stable
sentences), so encoder/TDT outputs, committed tokens and raw WER are untouched.

Layers
------
1. surface(): whitespace / punctuation spacing normalisation (safe, idempotent).
2. capitalize_sentences(): safe sentence-initial caps + standalone pronoun "i".
3. itn_text(): conservative inverse text normalisation (numbers, units,
   percentages, currency, dates, times) with ambiguity guards.
4. split_sentences()/split_paragraphs(): display / export segmentation.
5. StreamingFormattedView: incremental view with a stable-prefix boundary and a
   raw (or provisional) tail; finalize() == format_text(raw).
6. format_text()/format_document()/export_txt()/export_srt()/export_vtt().

Conventions kept from frost.view.itn (tests/test_itn.py):
  65 inch      -> 65-inch        (digit/word + unit is hyphenated)
  fifty watt   -> 50-watt
  three gb     -> 3-GB
  one hundred and twenty kg -> 120-kg
Native glued forms (3GB, 64GB) pass through by default (already compact);
canonicalize_glued=True rewrites them to 3-GB / 64-GB for a single convention.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Number / unit tables
# ---------------------------------------------------------------------------
_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000}

# Existing frost.view.itn._UNITS keys/values are preserved verbatim.
_UNITS = {
    "inch": "inch", "inches": "inch",
    "watt": "watt", "watts": "watt",
    "gb": "GB", "mb": "MB", "tb": "TB",
    "hz": "Hz", "khz": "kHz", "mhz": "MHz", "ghz": "GHz",
    "kg": "kg", "cm": "cm", "mm": "mm",
}
# Extended aliases (same canonical symbols; full-word forms for the same units).
_UNIT_ALIASES = {
    **_UNITS,
    "kilogram": "kg", "kilograms": "kg",
    "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "kilobyte": "KB", "kilobytes": "KB",
    "megabyte": "MB", "megabytes": "MB",
    "gigabyte": "GB", "gigabytes": "GB",
    "terabyte": "TB", "terabytes": "TB",
    "hertz": "Hz", "kilohertz": "kHz", "megahertz": "MHz", "gigahertz": "GHz",
    "kilowatt": "kW", "kilowatts": "kW", "megawatt": "MW", "megawatts": "MW",
    "millisecond": "ms", "milliseconds": "ms",
    "megapixel": "MP", "megapixels": "MP",
}

_ORDINAL_WORDS = {
    "first": "one", "second": "two", "third": "three", "fourth": "four",
    "fifth": "five", "sixth": "six", "seventh": "seven", "eighth": "eight",
    "ninth": "nine", "tenth": "ten", "eleventh": "eleven", "twelfth": "twelve",
    "thirteenth": "thirteen", "fourteenth": "fourteen", "fifteenth": "fifteen",
    "sixteenth": "sixteen", "seventeenth": "seventeen", "eighteenth": "eighteen",
    "nineteenth": "nineteen", "twentieth": "twenty", "thirtieth": "thirty",
    "fortieth": "forty", "fiftieth": "fifty", "sixtieth": "sixty",
    "seventieth": "seventy", "eightieth": "eighty", "ninetieth": "ninety",
    "hundredth": "hundred", "thousandth": "thousand",
}
_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}
_AMBIGUOUS_LOWER_MONTHS = {"may", "march", "august"}
_RANGE_CONNECTORS = {"to", "or", "versus", "vs", "through"}
_CURRENCY = {"dollars": "$", "dollar": "$", "euros": "€", "euro": "€"}
# Number + these nouns is ambiguous between currency and weight/other: keep raw.
_AMBIGUOUS_NUM_NOUNS = {"pounds", "pound", "bucks", "quid", "cents", "cent"}
_DIGIT_WORDS = {w: n for w, n in _ONES.items() if n <= 9}
_MERIDIEM_SINGLE = {"am": "AM", "pm": "PM"}
_MINUTE_OH = {"oh", "o"}  # "three oh five" -> 3:05; bare "o" only with clock/meridiem
_HOUR_WORDS = {w for w, n in _ONES.items() if 1 <= n <= 12}
_CARDINAL_START = set(_ONES) | set(_TENS)
_RE_GLUED_UNIT = re.compile(r"(\d+(?:\.\d+)?)([A-Za-z]+)\Z")
_RE_HYPHEN_UNIT = re.compile(r"(\d+(?:\.\d+)?)-([A-Za-z]+)\Z")
_RE_DIGITS_ONLY = re.compile(r"\d+(?:\.\d+)?\Z")
_RE_ALPHA_WORD = re.compile(r"[a-z]+(?:['’][a-z]+)?\Z")

_TRAIL = ".,;:!?\"'”’)]}"
_LEAD = "\"'“”‘([{"

# Abbreviations whose period does not end a sentence (conservative: false
# negatives only keep a boundary un-split; they never cause a false split).
_ABBREV = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.",
    "e.g.", "i.e.", "a.m.", "p.m.", "approx.", "fig.", "dept.", "est.",
    "inc.", "ltd.", "co.", "vol.", "jan.", "feb.", "mar.", "apr.", "jun.",
    "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.",
}
_DOTTED_RE = re.compile(r"^(?:[a-z]\.){2,}$")
_INITIAL_RE = re.compile(r"^[a-z]\.$")

_DIALOGUE_VERBS = {
    "said", "says", "asked", "asks", "inquired", "enquired", "replied", "answered",
    "cried", "called", "shouted", "whispered", "murmured", "muttered", "remarked",
    "exclaimed", "added", "continued", "began", "returned", "responded", "repeated",
    "observed", "suggested", "insisted", "declared", "explained", "went on",
}

# Safe case-fix tables (only for sentence-initial lowercase tokens).
_LOWER_PROTECTED = {
    "iphone", "ipad", "ipod", "ios", "ipados", "imac", "macos", "ebay",
    "mRNA", "tRNA", "rRNA", "pH", "e.g.", "i.e.", "etc.", "vs.",
}
_ACRONYMS = {
    "tv": "TV", "tvs": "TVs", "ui": "UI", "uis": "UIs", "ai": "AI",
    "api": "API", "apis": "APIs", "cpu": "CPU", "gpu": "GPU", "ram": "RAM",
    "ssd": "SSD", "hdd": "HDD", "usb": "USB", "hdmi": "HDMI", "led": "LED",
    "lcd": "LCD", "oled": "OLED", "url": "URL", "urls": "URLs", "html": "HTML",
    "css": "CSS", "json": "JSON", "http": "HTTP", "https": "HTTPS", "pdf": "PDF",
    "ok": "OK", "u.s.": "U.S.", "u.k.": "U.K.",
}

# ---------------------------------------------------------------------------
# Surface normalisation
# ---------------------------------------------------------------------------
_RE_WS = re.compile(r"\s+")
_RE_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([,.;:!?])")
_RE_DIGIT_PCT = re.compile(r"(\d)[ \t]+%")
_RE_SPACE_AFTER_PUNCT = re.compile(r"([,;:!?])(?=[A-Za-z])")
_RE_DOT_GLUE = re.compile(r"(?<=[a-z])\.(?=[A-Z])")
_RE_DOLLAR_GAP = re.compile(r"\$[ \t]+(?=\d)")
_RE_PCT_GAP = re.compile(r"(?<=\d)[ \t]+%")
_RE_COLON_DIGITS = re.compile(r"(?<=\d)[ \t]+:[ \t]+(?=\d)")
# Single-pass detector for text that already needs no surface work (fast path).
_NEEDS_SURFACE = re.compile(
    r"^\s|\s$|\s{2,}|[\t\r\n]|[ \t]+[,.;:!?]|\d[ \t]+%|\$[ \t]+\d|"
    r"(?<=[a-z])\.(?=[A-Z])|[,;:!?](?=[A-Za-z])|(?<=\d)[ \t]+:[ \t]+(?=\d)"
)
_RE_PRONOUN_I = re.compile(r"(?<![\w'’])i(?=(?:['’](?:m|ve|ll|d))?(?![\w'’]|\.\w))")


def surface(text: str) -> str:
    """Safe whitespace/punctuation spacing normalisation; idempotent.

    Never inserts missing sentence punctuation or alters word spellings.
    """
    if not text:
        return ""
    if not _NEEDS_SURFACE.search(text):
        return text
    s = _RE_WS.sub(" ", text).strip()
    if not s:
        return ""
    # A stray space before punctuation is never meaningful in English output.
    s = _RE_SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = _RE_DIGIT_PCT.sub(r"\1%", s)
    s = _RE_PCT_GAP.sub("%", s)
    s = _RE_DOLLAR_GAP.sub("$", s)
    # glue "done.Next" -> "done. Next" only when previous is lowercase (avoids U.S.A)
    s = _RE_DOT_GLUE.sub(". ", s)
    # ensure a space after sentence/comma punctuation before a letter
    s = _RE_SPACE_AFTER_PUNCT.sub(r"\1 ", s)
    # colon inside numeric time-like "10 : 30" -> "10:30"
    s = _RE_COLON_DIGITS.sub(":", s)
    return _RE_WS.sub(" ", s).strip()


# ---------------------------------------------------------------------------
# Sentence segmentation
# ---------------------------------------------------------------------------
def _is_nonboundary_dot(text: str, i: int) -> bool:
    # find token start (letters, dots, apostrophe, digits)
    j = i
    while j > 0 and (text[j - 1].isalnum() or text[j - 1] in ".'"):
        j -= 1
    tok = text[j:i + 1].lower().lstrip("\"'“”‘([{")
    if tok in _ABBREV:
        return True
    if _DOTTED_RE.match(tok):
        return True
    if _INITIAL_RE.match(tok):
        return True
    # decimals / versions / domains: dot between alphanumerics was never a
    # boundary candidate because next char is not whitespace; nothing to do.
    return False


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans [start, end) of sentences in *text* (whitespace-trimmed).

    A boundary is [.!?] followed by optional closing quotes/brackets and either
    whitespace or end-of-text.  Periods in common abbreviations, dotted
    acronyms (U.S.), single initials and decimals are not boundaries.
    """
    if not text:
        return []
    n = len(text)
    spans: list[tuple[int, int]] = []
    start = 0
    i = 0
    closing = "\"')]}”’"
    while i < n:
        ch = text[i]
        if ch in ".!?":
            # decimal dot: digit . digit -> not boundary (next char not ws anyway)
            end = i + 1
            if ch == "." and i + 1 < n and text[i + 1] == ".":
                # let the last dot of an ellipsis decide
                i += 1
                continue
            while end < n and text[end] in closing:
                end += 1
            nxt_ws = end >= n or text[end].isspace()
            if nxt_ws and not (ch == "." and _is_nonboundary_dot(text, i)):
                # trim leading whitespace of this sentence
                s0 = start
                while s0 < end and text[s0].isspace():
                    s0 += 1
                s1 = end
                while s1 > s0 and text[s1 - 1].isspace():
                    s1 -= 1
                if s1 > s0:
                    spans.append((s0, s1))
                # move start past whitespace following boundary
                k = end
                while k < n and text[k].isspace():
                    k += 1
                start = k
                i = k
                continue
        i += 1
    # trailing text
    s0 = start
    while s0 < n and text[s0].isspace():
        s0 += 1
    s1 = n
    while s1 > s0 and text[s1 - 1].isspace():
        s1 -= 1
    if s1 > s0:
        # avoid duplicating if boundary ended exactly at n and start == n
        spans.append((s0, s1))
    return spans


def split_sentences(text: str) -> list[str]:
    return [text[a:b] for a, b in sentence_spans(text)]


# ---------------------------------------------------------------------------
# Sentence-initial capitalisation (safe fixes only)
# ---------------------------------------------------------------------------
def _case_fix_word(word: str) -> str | None:
    """Return replacement for a sentence-initial token, or None if unsafe."""
    if not word:
        return None
    # preserve leading quotes/brackets and trailing punctuation
    lead = ""
    k = 0
    while k < len(word) and word[k] in _LEAD:
        lead += word[k]
        k += 1
    # dotted acronyms: u.s. -> U.S. (period is part of the token, not trail)
    body = word[k:]
    md = re.fullmatch(r"((?:[a-z]\.){2,})(.*)", body)
    if md:
        return lead + md.group(1).upper() + md.group(2)
    trail = ""
    j = len(word)
    while j > k and word[j - 1] in _TRAIL:
        trail = word[j - 1] + trail
        j -= 1
    core = word[k:j]
    if not core or not core[0].islower():
        return None
    low = core.lower()
    if low in _LOWER_PROTECTED:
        return None
    if low in _ACRONYMS:
        return lead + _ACRONYMS[low] + trail
    # Only plain alphabetic / apostrophe words; leave units, URLs, dotted forms.
    if not _RE_ALPHA_WORD.fullmatch(core):
        return None
    return lead + core[0].upper() + core[1:] + trail


def _pronoun_i_fix(word: str) -> str | None:
    lead = ""
    k = 0
    while k < len(word) and word[k] in _LEAD:
        lead += word[k]
        k += 1
    trail = ""
    j = len(word)
    while j > k and word[j - 1] in _TRAIL:
        trail = word[j - 1] + trail
        j -= 1
    core = word[k:j]
    if core == "i" or core in ("i'm", "i've", "i'll", "i'd"):
        return lead + "I" + core[1:] + trail
    return None


def _capitalize_span(sentence: str, *, allow_initial: bool = True) -> str:
    """Capitalise first safe token + standalone pronoun i inside one sentence."""
    if not sentence:
        return sentence
    # first token
    m = re.match(r"(\s*)(\S+)(.*)", sentence, flags=re.S)
    if m and allow_initial:
        lead_ws, tok, rest = m.groups()
        fixed = _case_fix_word(tok)
        if fixed is not None:
            sentence = lead_ws + fixed + rest
    # standalone pronoun i / i'm etc.: one regex pass, no per-token _affix
    return _RE_PRONOUN_I.sub("I", sentence)


def capitalize_sentences(text: str) -> str:
    """Apply safe sentence-initial caps and standalone-I fixes.

    Only fixes lowercase tokens at true sentence starts (or utterance start).
    Protected forms (iPhone, iOS, eBay, pH...) and acronyms (tv -> TV) are
    handled without naive title-casing.
    """
    spans = sentence_spans(text)
    if not spans:
        return text
    out = []
    prev = 0
    prev_term = ""
    for a, b in spans:
        is_dialogue_tag = False
        if prev_term and prev_term in "?!":
            toks = text[a:b].split()[:4]
            first_core = _affix(toks[0])[1].lower() if toks else ""
            # tag can be "said he", "she called out", "the man replied"
            if first_core in _DIALOGUE_VERBS or any(
                    _affix(t)[1].lower() in _DIALOGUE_VERBS for t in toks):
                # e.g. "Is that you? she called out." - lowercase dialogue tag
                # after ?/! is conventional in fiction; keep it lowercase.
                is_dialogue_tag = True
        out.append(text[prev:a])
        out.append(_capitalize_span(text[a:b], allow_initial=not is_dialogue_tag))
        prev = b
        seg = text[a:b].rstrip()
        # skip closing quotes/brackets to find the terminator
        k = len(seg) - 1
        while k >= 0 and seg[k] in "\"')]}”’":
            k -= 1
        prev_term = seg[k] if k >= 0 else ""
    out.append(text[prev:])
    return "".join(out)


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------
def _affix(tok: str) -> tuple[str, str, str]:
    i = 0
    n = len(tok)
    while i < n and tok[i] in _LEAD:
        i += 1
    j = n
    while j > i and tok[j - 1] in _TRAIL:
        j -= 1
    return tok[:i], tok[i:j], tok[j:]


def _core_low(tok: str) -> str:
    return _affix(tok)[1].lower()


def _suffix(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _ordinal_str(n: int) -> str:
    return f"{n}{_suffix(n)}"


# A parsed number-word token: (kind, value). kinds: ones/tens/combo/hundred/thousand/and/ordinal
def _num_token(tok: str) -> tuple[str, int] | None:
    _, core, _ = _affix(tok)
    if not core:
        return None
    low = core.lower()
    if low in _ONES:
        return ("ones", _ONES[low])
    if low in _TENS:
        return ("tens", _TENS[low])
    if low in _SCALES:
        return (low, _SCALES[low])
    if low == "and":
        return ("and", 0)
    if "-" in low:
        parts = low.split("-")
        if len(parts) == 2:
            a, b = parts
            if a in _TENS and b in _ONES and 1 <= _ONES[b] <= 9:
                return ("combo", _TENS[a] + _ONES[b])
            if a in _TENS and b in _ORDINAL_WORDS:
                card = _ORDINAL_WORDS[b]
                if card in _ONES and 1 <= _ONES[card] <= 9:
                    return ("combo_ordinal", _TENS[a] + _ONES[card])
    return None


def _ordinal_word_value(tok: str) -> int | None:
    """Ordinal value if this single token is an ordinal word (incl. twenty-first)."""
    _, core, _ = _affix(tok)
    low = core.lower()
    if low in _ORDINAL_WORDS:
        # only units/tens/hundred/thousand ordinals directly
        card = _ORDINAL_WORDS[low]
        if card in _ONES:
            return _ONES[card]
        if card in _TENS:
            return _TENS[card]
        if card in _SCALES:
            return _SCALES[card]
        return None
    if "-" in low:
        parts = low.split("-")
        if len(parts) == 2 and parts[0] in _TENS and parts[1] in _ORDINAL_WORDS:
            card = _ORDINAL_WORDS[parts[1]]
            if card in _ONES and 1 <= _ONES[card] <= 9:
                return _TENS[parts[0]] + _ONES[card]
    return None


def _parse_below_100(tokens: Sequence[str], i: int) -> tuple[int, int] | None:
    """Parse 0..99 from tokens[i:]; returns (value, next_idx)."""
    n = len(tokens)
    if i >= n:
        return None
    t = _num_token(tokens[i])
    if t is None:
        return None
    kind, val = t
    lead, _, trail = _affix(tokens[i])
    if kind == "ones":
        return (val, i + 1)
    if kind == "combo":
        return (val, i + 1)
    if kind == "tens":
        j = i + 1
        if trail == "" and j < n:
            t2 = _num_token(tokens[j])
            if t2 is not None and t2[0] == "ones" and 1 <= t2[1] <= 9:
                _, core2, _ = _affix(tokens[j])
                # "twenty five" only if next token is a clean word (no leading punct)
                if core2 and tokens[j][0] not in _LEAD:
                    return (val + t2[1], j + 1)
        return (val, j)
    return None


def _parse_under_1000(tokens: Sequence[str], i: int) -> tuple[int, int] | None:
    n = len(tokens)
    r = _parse_below_100(tokens, i)
    if r is None:
        return None
    val, j = r
    if j < n:
        prev_trail = _affix(tokens[j - 1])[2]
        t = _num_token(tokens[j])
        if prev_trail == "" and t is not None and t[0] == "hundred" and 1 <= val <= 9:
            _, _, hundred_trail = _affix(tokens[j])
            val *= 100
            j += 1
            # optional "and" + remainder, or direct remainder
            if j < n and hundred_trail == "":
                t_and = _num_token(tokens[j])
                if t_and is not None and t_and[0] == "and" and _affix(tokens[j])[2] == "":
                    r2 = _parse_below_100(tokens, j + 1)
                    if r2 is not None:
                        return (val + r2[0], r2[1])
                else:
                    r2 = _parse_below_100(tokens, j)
                    if r2 is not None:
                        return (val + r2[0], r2[1])
            return (val, j)
    return (val, j)


def parse_cardinal(tokens: Sequence[str], i: int) -> tuple[int, int] | None:
    """Parse an English cardinal phrase (0..999,999) from tokens[i:].

    Handles optional 'and' after hundred/thousand, tens+ones, and hyphenated
    twenty-one tokens.  Returns (value, next_index) or None.
    """
    n = len(tokens)
    r = _parse_under_1000(tokens, i)
    if r is None:
        return None
    val, j = r
    if j < n:
        prev_trail = _affix(tokens[j - 1])[2]
        t = _num_token(tokens[j])
        if prev_trail == "" and t is not None and t[0] == "thousand" and 1 <= val <= 999:
            _, _, thousand_trail = _affix(tokens[j])
            val *= 1000
            j += 1
            if j < n and thousand_trail == "":
                t_and = _num_token(tokens[j])
                if t_and is not None and t_and[0] == "and" and _affix(tokens[j])[2] == "":
                    r2 = _parse_under_1000(tokens, j + 1)
                    if r2 is not None:
                        return (val + r2[0], r2[1])
                else:
                    r2 = _parse_under_1000(tokens, j)
                    if r2 is not None:
                        return (val + r2[0], r2[1])
            return (val, j)
    return (val, j)


def _starts_cardinal(tokens: Sequence[str], i: int) -> bool:
    """Cheap test: can a cardinal phrase start at tokens[i]?"""
    if i >= len(tokens):
        return False
    lead, core, trail = _affix(tokens[i])
    low = core.lower()
    if low in _CARDINAL_START:
        return True
    if "-" in low:
        first = low.split("-", 1)[0]
        return first in _TENS
    return False


def parse_ordinal(tokens: Sequence[str], i: int) -> tuple[int, int] | None:
    """Parse an ordinal phrase ('fifth', 'twenty first', 'one hundred and first')."""
    n = len(tokens)
    # gather a short window of cardinal/ordinal-looking tokens (allow hyphenated pieces)
    window = []
    k = i
    while k < n and len(window) < 8:
        lead, core, trail = _affix(tokens[k])
        if lead and k > i:
            break
        low = core.lower()
        ok = (low in _ONES or low in _TENS or low in _SCALES or low == "and"
              or low in _ORDINAL_WORDS or "-" in low)
        if not ok:
            break
        window.append(k)
        if trail != "":
            break  # trailing punctuation terminates candidate phrase
        k += 1
    if not window:
        return None
    # try longest suffix first (last token ordinal)
    for last_pos in range(len(window) - 1, -1, -1):
        idxs = window[:last_pos + 1]
        last = tokens[idxs[-1]]
        _, core, _ = _affix(last)
        low = core.lower()
        # single-token ordinal or hyphenated ordinal (e.g. twenty-first)
        if last_pos == 0:
            v = _ordinal_word_value(last)
            if v is not None:
                return (v, idxs[-1] + 1)
            continue
        # multi-token: replace final token by its cardinal equivalent
        if low in _ORDINAL_WORDS:
            card = _ORDINAL_WORDS[low]
            fake = list(tokens[i:idxs[-1]]) + [card + _affix(last)[2]]
            r = parse_cardinal(fake, 0)
            if r is not None and r[1] == len(fake):
                return (r[0], idxs[-1] + 1)
        elif "-" in low:
            parts = low.split("-")
            if len(parts) == 2 and parts[0] in _TENS and parts[1] in _ORDINAL_WORDS:
                card = _ORDINAL_WORDS[parts[1]]
                if card in _ONES and 1 <= _ONES[card] <= 9:
                    val = _TENS[parts[0]] + _ONES[card]
                    fake = list(tokens[i:idxs[-1]]) + [f"{parts[0]} {card}" + _affix(last)[2]]
                    # parse all but final composite by manually running prefix cardinal
                    prefix = parse_cardinal(fake[:-1], 0) if len(fake) > 1 else (0, 0)
                    if prefix is not None and prefix[1] == len(fake) - 1:
                        return (prefix[0] + val, idxs[-1] + 1)
    return None


# ---------------------------------------------------------------------------
# ITN engine
# ---------------------------------------------------------------------------
@dataclass
class FormatResult:
    formatted: str
    raw: str
    changes: list[dict] = field(default_factory=list)      # ITN rewrites only
    flags: list[dict] = field(default_factory=list)        # ambiguity guards / pass-throughs
    counts: dict = field(default_factory=dict)
    surface_changed: bool = False                          # whitespace/punct spacing normalised
    case_changed: bool = False                             # safe sentence caps / pronoun I


def _fmt_tokens(out: list[str]) -> str:
    return " ".join(t for t in out if t != "").strip()


def _strip_money_frac(n: int, c: int) -> str:
    return f"{n}.{c:02d}"


def _parse_meridiem(tokens: Sequence[str], i: int) -> tuple[str, int] | None:
    """Parse AM/PM/a m/p m; returns ('AM'|'PM', next_idx)."""
    n = len(tokens)
    if i >= n:
        return None
    lead, core, trail = _affix(tokens[i])
    if lead:
        return None
    low = core.lower()
    if low in ("am", "pm"):
        return (_MERIDIEM_SINGLE[low], i + 1)
    if low in ("a", "p") and trail == "" and i + 1 < n:
        l2, c2, t2 = _affix(tokens[i + 1])
        if not l2 and c2.lower() == "m":
            return (_MERIDIEM_SINGLE[low + "m"], i + 2)
    return None


def _try_time(tokens: Sequence[str], i: int, out: list[str], res: FormatResult) -> int | None:
    """Try deterministic time at tokens[i]; return next index or None."""
    n = len(tokens)
    # hour: single cardinal word (one..twelve), no punctuation/trail
    lead, core, trail = _affix(tokens[i])
    if trail != "" or core.lower() not in _ONES or not (1 <= _ONES[core.lower()] <= 12):
        return None
    hour = _ONES[core.lower()]
    lead0 = lead
    k = i + 1
    if k >= n:
        return None
    # "three o'clock" / "three oclock"
    _, c1, t1 = _affix(tokens[k])
    if not tokens[k].startswith(_LEAD) and c1.lower() in ("o'clock", "oclock"):
        out.append(f"{lead0}{hour} o'clock{t1}")
        res.changes.append({"rule": "time_oclock", "raw": " ".join(tokens[i:k + 1]), "formatted": out[-1]})
        return k + 1
    # "three o clock" (STT may split o'clock)
    if c1.lower() == "o" and t1 == "" and k + 1 < n and _core_low(tokens[k + 1]) == "clock":
        t2 = _affix(tokens[k + 1])[2]
        out.append(f"{lead0}{hour} o'clock{t2}")
        res.changes.append({"rule": "time_oclock", "raw": " ".join(tokens[i:k + 2]), "formatted": out[-1]})
        return k + 2

    # exact hour + meridiem: "three pm", "three p m"
    mer = _parse_meridiem(tokens, k)
    if mer is not None:
        mp, j = mer
        # trailing punctuation sits on last consumed token
        trail_last = _affix(tokens[j - 1])[2]
        out.append(f"{lead0}{hour} {mp}{trail_last}")
        res.changes.append({"rule": "time_hour_meridiem", "raw": " ".join(tokens[i:j]), "formatted": out[-1]})
        return j

    # minute forms
    # "three oh five" / "three oh five pm"
    _, ck, tk = _affix(tokens[k])
    if ck.lower() in _MINUTE_OH and tk == "" and k + 1 < n:
        t2 = _num_token(tokens[k + 1])
        if t2 is not None and t2[0] == "ones" and 1 <= t2[1] <= 9:
            minute = t2[1]
            j = k + 2
            mer = _parse_meridiem(tokens, j)
            if mer is not None:
                mp, j2 = mer
                trail_last = _affix(tokens[j2 - 1])[2]
                out.append(f"{lead0}{hour}:{minute:02d} {mp}{trail_last}")
                res.changes.append({"rule": "time_hm_meridiem", "raw": " ".join(tokens[i:j2]), "formatted": out[-1]})
                return j2
            return None  # ambiguous without AM/PM ("three oh five")
    # regular minute phrase (10..59) + required meridiem
    minute_parse = parse_cardinal(tokens, k)
    if minute_parse is not None:
        minute, j = minute_parse
        if 10 <= minute <= 59:
            mer = _parse_meridiem(tokens, j)
            if mer is not None:
                mp, j2 = mer
                trail_last = _affix(tokens[j2 - 1])[2]
                out.append(f"{lead0}{hour}:{minute:02d} {mp}{trail_last}")
                res.changes.append({"rule": "time_hm_meridiem", "raw": " ".join(tokens[i:j2]), "formatted": out[-1]})
                return j2
    return None


def _month_token(tokens: Sequence[str], i: int) -> tuple[str, int, str] | None:
    lead, core, trail = _affix(tokens[i])
    low = core.lower()
    if low not in _MONTHS:
        return None
    return core, i + 1, trail


def _try_date(tokens: Sequence[str], i: int, out: list[str], res: FormatResult) -> int | None:
    """Deterministic date forms:
       Month [the] <day ordinal/cardinal>   -> Month D        (January fifth -> January 5)
       the <day ordinal> of Month           -> the 5th of January
    """
    n = len(tokens)
    # Form 2: the <ordinal> of <Month>
    _, c0, t0 = _affix(tokens[i])
    if c0.lower() == "the" and t0 == "" and i + 3 < n:
        o = parse_ordinal(tokens, i + 1)
        if o is not None:
            day, j = o
            if 1 <= day <= 31 and j < n and _core_low(tokens[j]) == "of" and _affix(tokens[j])[2] == "":
                mt = _month_token(tokens, j + 1)
                if mt is not None:
                    month, k, mt_trail = mt
                    out.extend(["the", _ordinal_str(day), "of", f"{month}{mt_trail}"])
                    res.changes.append({"rule": "date_day_of_month", "raw": " ".join(tokens[i:k]), "formatted": " ".join(out[-4:])})
                    return k
    # Form 1: Month [the] <day>
    mt = _month_token(tokens, i)
    if mt is None:
        return None
    month, k, m_trail = mt
    if m_trail != "":
        return None  # "January." followed by a number in the next sentence is not a date
    low_m = month.lower()
    _, mcore, _ = _affix(tokens[i])
    if low_m in _AMBIGUOUS_LOWER_MONTHS and not mcore[:1].isupper():
        res.flags.append({"flag": "ambiguous_month_lowercase", "raw": tokens[i], "at": i})
        return None
    j = k
    drop_the = False
    if j < n and _core_low(tokens[j]) == "the" and _affix(tokens[j])[2] == "":
        # only if ordinal follows
        if parse_ordinal(tokens, j + 1) is not None:
            drop_the = True
            j += 1
    # ordinal day first, then cardinal day
    o = parse_ordinal(tokens, j)
    day = None
    end = None
    if o is not None:
        day, end = o
    else:
        c = parse_cardinal(tokens, j)
        if c is not None:
            day, end = c
    if day is None or not (1 <= day <= 31) or end is None:
        return None
    trail_last = _affix(tokens[end - 1])[2]
    out.append(f"{month} {day}{trail_last}")
    res.changes.append({"rule": "date_month_day", "raw": " ".join(tokens[i:end]), "formatted": out[-1]})
    return end


def _try_currency(num_str: str, is_int: bool, int_val: int | None,
                  tokens: Sequence[str], j: int, lead0: str,
                  out: list[str], res: FormatResult) -> int | None:
    """Try currency at tokens[j] after a parsed number."""
    n = len(tokens)
    if j >= n:
        return None
    _, core, trail = _affix(tokens[j])
    low = core.lower()
    sym = _CURRENCY.get(low)
    if sym is None:
        return None
    # singular "dollar" only for 1; plural for any; decimals only with plural
    if low in ("dollar", "euro") and not (is_int and int_val == 1):
        return None
    if not is_int and low in ("dollar", "euro"):
        return None
    # "five dollars and fifty cents" -> $5.50
    if is_int and int_val is not None and trail == "" and j + 1 < n and _core_low(tokens[j + 1]) == "and":
        c = parse_cardinal(tokens, j + 2)
        if c is not None and 0 <= c[0] <= 99 and c[1] < n:
            _, cc, ct = _affix(tokens[c[1]])
            if cc.lower() in ("cents", "cent"):
                val = _strip_money_frac(int_val, c[0])
                out.append(f"{lead0}{sym}{val}{ct}")
                res.changes.append({"rule": "currency", "raw": " ".join(tokens[j - 1:c[1] + 1]) if False else f"{num_str} {low} and {c[0]} {cc}{ct}", "formatted": out[-1]})
                return c[1] + 1
    out.append(f"{lead0}{sym}{num_str}{trail}")
    res.changes.append({"rule": "currency", "raw": f"{num_str} {core}{trail}", "formatted": out[-1]})
    return j + 1


def _try_unit(num_str: str, tokens: Sequence[str], j: int, lead0: str,
              out: list[str], res: FormatResult) -> int | None:
    n = len(tokens)
    if j >= n:
        return None
    _, core, trail = _affix(tokens[j])
    low = core.lower()
    canon = _UNIT_ALIASES.get(low)
    if canon is None:
        return None
    out.append(f"{lead0}{num_str}-{canon}{trail}")
    res.changes.append({"rule": "unit", "raw": f"{num_str} {core}{trail}", "formatted": out[-1]})
    return j + 1


def _try_percent(num_str: str, tokens: Sequence[str], j: int, lead0: str,
                 out: list[str], res: FormatResult) -> int | None:
    n = len(tokens)
    if j >= n:
        return None
    _, core, trail = _affix(tokens[j])
    low = core.lower()
    if low == "percent":
        out.append(f"{lead0}{num_str}%{trail}")
        res.changes.append({"rule": "percent", "raw": f"{num_str} {core}{trail}", "formatted": out[-1]})
        return j + 1
    # British "per cent": two tokens
    if low == "per" and trail == "" and j + 1 < n:
        _, core2, trail2 = _affix(tokens[j + 1])
        if core2.lower() == "cent":
            out.append(f"{lead0}{num_str}%{trail2}")
            res.changes.append({"rule": "percent", "raw": f"{num_str} per {core2}{trail2}", "formatted": out[-1]})
            return j + 2
    return None


def _parse_decimal(tokens: Sequence[str], i: int, int_val: int, j: int) -> tuple[str, int] | None:
    """Extend an integer parse at tokens[j:] with 'point <digits>'."""
    n = len(tokens)
    if j >= n:
        return None
    lead, core, trail = _affix(tokens[j])
    if lead or trail or core.lower() != "point":
        return None
    k = j + 1
    digits: list[str] = []
    while k < n:
        _, c, _ = _affix(tokens[k])
        low = c.lower()
        if low in _DIGIT_WORDS:
            digits.append(str(_DIGIT_WORDS[low]))
            k += 1
        elif low in _MINUTE_OH and not digits:
            digits.append("0")
            k += 1
        else:
            break
    if not digits:
        return None
    return (f"{int_val}." + "".join(digits), k)


def itn_tokens(tokens: list[str], res: FormatResult, *, canonicalize_glued: bool = False) -> list[str]:
    n = len(tokens)
    out: list[str] = []
    i = 0
    last_core = ""
    prev2_was_number = False

    def _is_number_word_start(idx: int) -> bool:
        return idx < n and _starts_cardinal(tokens, idx)

    while i < n:
        tok = tokens[i]
        lead, core, trail = _affix(tok)
        core_l = core.lower()

        # -- date (starts with month or "the") -------------------------------
        if core_l in _MONTHS or core_l == "the":
            nxt = _try_date(tokens, i, out, res)
            if nxt is not None:
                prev2_was_number = False
                last_core = _core_low(out[-1]) if out else ""
                i = nxt
                continue

        # -- time (starts with hour word) ------------------------------------
        if core_l in _HOUR_WORDS:
            nxt = _try_time(tokens, i, out, res)
            if nxt is not None:
                prev2_was_number = False
                last_core = _core_low(out[-1]) if out else ""
                i = nxt
                continue

        # -- numeric / unit / date / time patterns only for digit-leading or
        #    number-word tokens; cheap guards keep ordinary words on the fast path.
        if core and core[0].isdigit() and core_l not in _HOUR_WORDS:
            # already-glued native digit+unit (3GB, 64gb, 50watt)
            m = _RE_GLUED_UNIT.fullmatch(core)
            if m and m.group(2).lower() in _UNIT_ALIASES:
                canon = _UNIT_ALIASES[m.group(2).lower()]
                if canonicalize_glued:
                    out.append(f"{lead}{m.group(1)}-{canon}{trail}")
                    res.changes.append({"rule": "glued_unit", "raw": tok, "formatted": out[-1]})
                else:
                    out.append(tok)
                    res.counts["glued_units_kept"] = res.counts.get("glued_units_kept", 0) + 1
                prev2_was_number = True
                last_core = core_l
                i += 1
                continue
            # already hyphenated digit-unit (65-inch): leave
            m = _RE_HYPHEN_UNIT.fullmatch(core)
            if m and m.group(2).lower() in _UNIT_ALIASES:
                out.append(tok)
                prev2_was_number = True
                last_core = core_l
                i += 1
                continue

            # spaced digits + unit / percent ("65 inch" -> 65-inch)
            if _RE_DIGITS_ONLY.fullmatch(core) and i + 1 < n:
                _, c2, _ = _affix(tokens[i + 1])
                low2 = c2.lower()
                if low2 in _UNIT_ALIASES:
                    j = _try_unit(core, tokens, i + 1, lead, out, res)
                    assert j is not None
                    prev2_was_number, last_core = True, core
                    i = j
                    continue
                if low2 == "percent":
                    j = _try_percent(core, tokens, i + 1, lead, out, res)
                    assert j is not None
                    prev2_was_number, last_core = True, core
                    i = j
                    continue

        # -- number-word phrase ----------------------------------------------
        can_start_number = (core_l in _CARDINAL_START) or ("-" in core_l and core_l.split("-", 1)[0] in _TENS)
        parsed = parse_cardinal(tokens, i) if can_start_number else None
        if parsed is not None:
            int_val, j = parsed
            # decimal extension
            dec = _parse_decimal(tokens, i, int_val, j)
            dec_str = None
            if dec is not None:
                dec_str, j_dec = dec
            consumed_end = j_dec if dec_str is not None else j
            # context after integer/decimal: unit? percent? currency?
            # Determine numeric text and last trail (unit token carries trail).
            num_str = dec_str if dec_str is not None else str(int_val)

            # deterministic unit / percent / currency: no bare guards apply
            u_end = _try_unit(num_str, tokens, consumed_end, lead, out, res)
            if u_end is not None:
                prev2_was_number, last_core = True, num_str
                i = u_end
                continue
            u_end = _try_percent(num_str, tokens, consumed_end, lead, out, res)
            if u_end is not None:
                prev2_was_number, last_core = True, num_str
                i = u_end
                continue
            # ambiguous currency ellipsis: "five dollars and fifty" (no "cents")
            # -> keep whole phrase raw instead of "$5 and 50"
            if (consumed_end < n and dec_str is None
                    and _core_low(tokens[consumed_end]) in _CURRENCY
                    and _affix(tokens[consumed_end])[2] == ""
                    and consumed_end + 2 < n
                    and _core_low(tokens[consumed_end + 1]) == "and"
                    and _affix(tokens[consumed_end + 1])[2] == ""
                    and _starts_cardinal(tokens, consumed_end + 2)):
                c = parse_cardinal(tokens, consumed_end + 2)
                if c is not None:
                    has_cents = (c[1] < n and _core_low(tokens[c[1]]) in ("cents", "cent"))
                    if not has_cents:
                        end = c[1]
                        raw = " ".join(tokens[i:end])
                        out.append(raw)
                        res.flags.append({"flag": "ambiguous_currency_ellipsis", "raw": raw, "at": i})
                        prev2_was_number, last_core = False, ""
                        i = end
                        continue
            u_end = _try_currency(num_str, dec_str is None, int_val if dec_str is None else None,
                                  tokens, consumed_end, lead, out, res)
            if u_end is not None:
                prev2_was_number, last_core = True, num_str
                i = u_end
                continue

            # unparsed scale word: "twenty hundred", "twenty one hundred" -> pass
            if consumed_end < n and _core_low(tokens[consumed_end]) in _SCALES:
                raw = " ".join(tokens[i:consumed_end + 1])
                out.append(raw)
                res.flags.append({"flag": "scale_not_parsed", "raw": raw, "at": i})
                prev2_was_number, last_core = False, ""
                i = consumed_end + 1
                continue

            # --- bare number guards (pass through untouched, never half-convert)
            def _raw_through(end_idx: int, flag: str) -> int:
                raw = " ".join(tokens[i:end_idx])
                out.append(raw)
                res.flags.append({"flag": flag, "raw": raw, "at": i})
                return end_idx

            # ordinal compounds not in a date: "seven hundred and eighteenth",
            # "twenty first" -> pass through whole instead of "700 and eighteenth"
            if consumed_end < n and _affix(tokens[consumed_end])[0] == "":
                next_core = _core_low(tokens[consumed_end])
                if _ordinal_word_value(tokens[consumed_end]) is not None:
                    end = consumed_end + 1
                    i = _raw_through(end, "ordinal_compound_passthrough")
                    prev2_was_number, last_core = False, ""
                    continue
                if (next_core == "and" and _affix(tokens[consumed_end])[2] == ""
                        and consumed_end + 1 < n
                        and _ordinal_word_value(tokens[consumed_end + 1]) is not None):
                    op = parse_ordinal(tokens, consumed_end + 1)
                    end = op[1] if op is not None else consumed_end + 2
                    i = _raw_through(end, "ordinal_compound_passthrough")
                    prev2_was_number, last_core = False, ""
                    continue

            # ambiguous "X and Y" where X is a simple number: "eight and thirty"
            # A comma before "and" (e.g. "twenty two, and thirty one") is a list,
            # not an archaic compound, and remains convertible.
            prev_phrase_trail = _affix(tokens[j - 1])[2]
            if (int_val < 100 and _core_low(tokens[j - 1]) not in _SCALES and j < n
                    and prev_phrase_trail == ""
                    and _core_low(tokens[j]) == "and" and _affix(tokens[j])[2] == ""
                    and _starts_cardinal(tokens, j + 1)):
                r2 = parse_cardinal(tokens, j + 1)
                end = r2[1] if r2 is not None else j + 1
                # include a following unit token in the raw passthrough
                if end < n and _core_low(tokens[end]) in _UNIT_ALIASES:
                    end += 1
                i = _raw_through(end, "ambiguous_and_sequence")
                prev2_was_number, last_core = False, ""
                continue

            # ambiguous currency/weight nouns kept whole: "five pounds", "five cents"
            if consumed_end < n and _affix(tokens[consumed_end])[0] == "" \
                    and _core_low(tokens[consumed_end]) in _AMBIGUOUS_NUM_NOUNS:
                end = consumed_end + 1
                i = _raw_through(end, "ambiguous_number_noun")
                prev2_was_number, last_core = False, ""
                continue

            # adjacent cardinal phrases: "nineteen ninety four", "three thirty"
            if consumed_end < n and _starts_cardinal(tokens, consumed_end):
                end = consumed_end
                while end < n and _starts_cardinal(tokens, end):
                    r2 = parse_cardinal(tokens, end)
                    if r2 is None or r2[1] <= end:
                        break
                    end = r2[1]
                if end < n and _core_low(tokens[end]) in _UNIT_ALIASES:
                    end += 1
                i = _raw_through(end, "adjacent_number_phrases")
                prev2_was_number, last_core = False, ""
                continue

            # bare "one" guard (existing ITN rule) with range-endpoint exception
            raw_first_core = _core_low(tokens[i])
            is_bare_one = (raw_first_core == "one" and j == i + 1)
            if is_bare_one:
                range_next = (j < n and _core_low(tokens[j]) in _RANGE_CONNECTORS
                              and _affix(tokens[j])[2] == "" and _starts_cardinal(tokens, j + 1))
                range_prev = (last_core in _RANGE_CONNECTORS and prev2_was_number)
                if not (range_next or range_prev):
                    out.append(tok)
                    res.flags.append({"flag": "one_guard", "raw": tok, "at": i})
                    prev2_was_number = prev2_was_number  # unchanged? this token is a number word
                    last_core = raw_first_core
                    prev2_was_number = False
                    i += 1
                    continue

            trail_last = _affix(tokens[consumed_end - 1])[2]
            out.append(f"{lead}{num_str}{trail_last}")
            res.changes.append({"rule": "decimal" if dec_str is not None else "number",
                                "raw": " ".join(tokens[i:consumed_end]), "formatted": out[-1]})
            last_core = num_str
            prev2_was_number = True
            i = consumed_end
            continue

        # -- default: copy token ---------------------------------------------
        out.append(tok)
        # Keep "token before the range connector was numeric" across the
        # connector so "one to one" converts both endpoints consistently.
        if not (core.lower() in _RANGE_CONNECTORS and prev2_was_number):
            prev2_was_number = False
        last_core = core.lower()
        i += 1
    return out


def itn_text(text: str, *, canonicalize_glued: bool = False,
             with_audit: bool = False) -> str | FormatResult:
    """Conservative ITN over whitespace-normalised text.  Pure function."""
    t = _RE_WS.sub(" ", text).strip()
    if not t:
        res = FormatResult("", text)
        return res if with_audit else ""
    tokens = t.split(" ")
    res = FormatResult("", text)
    out = itn_tokens(tokens, res, canonicalize_glued=canonicalize_glued)
    res.formatted = _fmt_tokens(out)
    return res if with_audit else res.formatted


# ---------------------------------------------------------------------------
# Full formatting pipeline
# ---------------------------------------------------------------------------
def format_with_audit(raw: str, *, itn: bool = True, canonicalize_glued: bool = False,
                      capitalize: bool = True) -> FormatResult:
    """raw -> formatted view + audit of changes/flags.  *raw* is never mutated."""
    if not raw or not raw.strip():
        return FormatResult("", raw)
    s0 = surface(raw)
    s1 = capitalize_sentences(s0) if capitalize else s0
    res = FormatResult("", raw, surface_changed=(s0 != raw), case_changed=(s1 != s0))
    if itn:
        res = itn_text(s1, canonicalize_glued=canonicalize_glued, with_audit=True)
        res.raw = raw
        res.surface_changed = (s0 != raw)
        res.case_changed = (s1 != s0)
    else:
        res.formatted = s1
    # surface check after ITN (idempotent)
    res.formatted = surface(res.formatted)
    return res


def format_text(raw: str, *, itn: bool = True, canonicalize_glued: bool = False,
                capitalize: bool = True) -> str:
    """Pure raw -> formatted view.  Fast path used by UI/SSE/CLI.

    Never mutates *raw*; raw committed text and WER are unchanged by design.
    """
    if not raw:
        return ""
    s = surface(raw)
    if capitalize:
        s = capitalize_sentences(s)
    if itn:
        s = itn_text(s, canonicalize_glued=canonicalize_glued)
    return s


# ---------------------------------------------------------------------------
# Paragraph / document / export
# ---------------------------------------------------------------------------
def split_paragraphs(text: str, *, sentences_per_para: int = 3,
                     max_words: int = 70) -> list[list[str]]:
    """Group sentences into deterministic display paragraphs.

    Explicit blank lines are respected when present; otherwise groups of
    sentences_per_para (or >= max_words) form a paragraph.  Layout heuristic
    only: no text is changed.
    """
    if not text or not text.strip():
        return []
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    paras: list[list[str]] = []
    for block in blocks:
        flat = _RE_WS.sub(" ", block).strip()
        sents = split_sentences(flat) if len(blocks) == 1 else split_sentences(flat)
        cur: list[str] = []
        words = 0
        for s in sents:
            cur.append(s)
            words += len(s.split())
            if len(cur) >= sentences_per_para or words >= max_words:
                paras.append(cur)
                cur, words = [], 0
        if cur:
            paras.append(cur)
    return paras


def format_paragraphs(raw: str, *, itn: bool = True, canonicalize_glued: bool = False,
                      sentences_per_para: int = 3, max_words: int = 70) -> list[str]:
    """Formatted paragraphs (list of strings) for UI <p> blocks / export."""
    formatted = format_text(raw, itn=itn, canonicalize_glued=canonicalize_glued)
    return [" ".join(p) for p in split_paragraphs(formatted, sentences_per_para=sentences_per_para,
                                                   max_words=max_words)]


def format_document(raw: str, *, itn: bool = True, canonicalize_glued: bool = False,
                    sentences_per_para: int = 3, max_words: int = 70) -> str:
    """Formatted multi-paragraph document (blank line between paragraphs)."""
    return "\n\n".join(format_paragraphs(raw, itn=itn, canonicalize_glued=canonicalize_glued,
                                         sentences_per_para=sentences_per_para, max_words=max_words))


def export_txt(raw: str, *, paragraphs: bool = True, itn: bool = True,
               canonicalize_glued: bool = False, sentences_per_para: int = 3,
               max_words: int = 70) -> str:
    if not paragraphs:
        return format_text(raw, itn=itn, canonicalize_glued=canonicalize_glued)
    return format_document(raw, itn=itn, canonicalize_glued=canonicalize_glued,
                           sentences_per_para=sentences_per_para, max_words=max_words)


def _ts_srt(t: float) -> str:
    if t < 0:
        t = 0.0
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ts_vtt(t: float) -> str:
    return _ts_srt(t).replace(",", ".")


def export_srt(cues: Sequence[dict]) -> str:
    """SRT from cues [{start_s, end_s, text}] (text already formatted)."""
    lines = []
    idx = 0
    for c in cues:
        start = max(0.0, float(c.get("start_s", 0.0)))
        end = max(start, float(c.get("end_s", start)))
        text = _RE_WS.sub(" ", str(c.get("text", ""))).strip()
        if not text:
            continue
        idx += 1
        lines.append(f"{idx}\n{_ts_srt(start)} --> {_ts_srt(end)}\n{text}\n")
    return "\n".join(lines)


def export_vtt(cues: Sequence[dict]) -> str:
    """WebVTT from cues [{start_s, end_s, text}] (text already formatted)."""
    out = ["WEBVTT\n"]
    idx = 0
    for c in cues:
        start = max(0.0, float(c.get("start_s", 0.0)))
        end = max(start, float(c.get("end_s", start)))
        text = _RE_WS.sub(" ", str(c.get("text", ""))).strip()
        if not text:
            continue
        idx += 1
        out.append(f"{idx}\n{_ts_vtt(start)} --> {_ts_vtt(end)}\n{text}\n")
    return "\n".join(out)


def export_timed(raw: str, cues: Sequence[dict], *, itn: bool = True,
                 canonicalize_glued: bool = False) -> list[dict]:
    """Format per-cue text from timed raw commit chunks (no sentence caps added
    to mid-sentence fragments unless the fragment starts a sentence after the
    previous cue's terminator).  Timing mapping is the caller's contract:
    cues = [{start_s, end_s, text(raw delta)}...].
    """
    out = []
    prev_end = 0.0
    prev_terminal = True
    for c in cues:
        raw_txt = str(c.get("text", "")).strip()
        if not raw_txt:
            continue
        s = surface(raw_txt)
        # a new chunk starts a sentence only if the previous chunk ended with
        # terminal punctuation; otherwise keep mid-sentence lowercase intact
        if prev_terminal:
            out_txt = format_text(s, itn=itn, canonicalize_glued=canonicalize_glued)
        else:
            out_txt = format_text(s, itn=itn, canonicalize_glued=canonicalize_glued,
                                  capitalize=False)
        start = max(0.0, float(c.get("start_s", prev_end)))
        end = max(start, float(c.get("end_s", start)))
        out.append({"start_s": start, "end_s": end, "text": out_txt})
        prev_terminal = bool(re.search(r"[.!?][\"')\]]*$", s))
        prev_end = end
    return out


# ---------------------------------------------------------------------------
# Streaming / incremental view (no flicker in stable prefix)
# ---------------------------------------------------------------------------
@dataclass
class ViewSnapshot:
    raw: str
    formatted: str            # complete view ready to render/export
    stable: str               # formatted completed sentences (never revised)
    tail_raw: str             # unformatted raw tail (after last confirmed boundary)
    tail_formatted: str       # provisional formatted tail (== format(tail_raw))
    stable_sentences: list[str] = field(default_factory=list)
    n_sentences_finalized: int = 0
    version: int = 0


class StreamingFormattedView:
    """Incremental raw -> formatted view.

    * raw_text: immutable committed raw string, append-only via append_commit().
    * stable: formatted sentences whose sentence boundary has been confirmed
      (terminator + whitespace + next token).  Once stable, a sentence never
      changes: no flicker, no ITN revision.
    * tail: everything after the last confirmed boundary.  tail_mode='raw'
      (default) shows it unformatted until finalized (zero flicker); 'provisional'
      applies format_text() to the tail for a nicer live preview; only the tail
      may revise as more words commit.
    * finalize(): formats the remaining tail as the final sentence(s).  After
      finalize, snapshot.formatted == format_text(raw) (sentence-per-sentence).
    """

    def __init__(self, *, tail_mode: str = "raw", itn: bool = True,
                 canonicalize_glued: bool = False, capitalize: bool = True):
        if tail_mode not in ("raw", "provisional"):
            raise ValueError("tail_mode must be 'raw' or 'provisional'")
        self.tail_mode = tail_mode
        self.itn = itn
        self.canonicalize_glued = canonicalize_glued
        self.capitalize = capitalize
        self._raw = ""
        self._stable_sentences: list[str] = []
        self._tail_start = 0  # char offset in _raw where unconfirmed tail starts
        self._finalized = False
        self._version = 0
        self._last_term = ""  # terminator of last stable sentence (dialogue-tag guard)
        self._cached_stable = ""
        self._cached_tail_raw = ""
        self._cached_tail_fmt = ""

    # -- properties ---------------------------------------------------------
    @property
    def raw(self) -> str:
        return self._raw

    @property
    def finalized(self) -> bool:
        return self._finalized

    @property
    def stable(self) -> str:
        return self._cached_stable

    @property
    def tail_raw(self) -> str:
        return self._cached_tail_raw

    def _complete_sentences(self, text: str) -> tuple[list[str], int]:
        """Return (completed sentence strings, end offset up to which consumed).

        Only sentences followed by actual whitespace/next text are complete:
        a trailing "Dr." or a final "." at the very end of *text* is not
        confirmed yet (next commit could be "Smith" or a unit).  Abbreviation
        guards in sentence_spans() prevent splitting titles/acronyms.
        """
        spans = sentence_spans(text)
        sents: list[str] = []
        consumed = 0
        n = len(text)
        for a, b in spans:
            # Confirm only if there is whitespace/next character after span
            k = b
            while k < n and text[k].isspace():
                k += 1
            if k < n:
                # there is more raw text after this sentence -> confirmed
                sents.append(text[a:b])
                consumed = k
            else:
                # ends at end of raw: not confirmed until more text/finalize
                break
        return sents, consumed

    @staticmethod
    def _term_of(sentence: str) -> str:
        seg = sentence.rstrip()
        k = len(seg) - 1
        while k >= 0 and seg[k] in "\"')]}”’":
            k -= 1
        return seg[k] if k >= 0 else ""

    @staticmethod
    def _allow_initial(x: str, prev_term: str) -> bool:
        # keep lowercase dialogue tag after ?/! ("...? she called out.")
        if prev_term and prev_term in "?!":
            toks = x.split()[:4]
            if any(_affix(t)[1].lower() in _DIALOGUE_VERBS for t in toks):
                return False
        return True

    def _format_sentence(self, s: str, prev_term: str = "") -> str:
        x = surface(s)
        if self.capitalize:
            x = _capitalize_span(x, allow_initial=self._allow_initial(x, prev_term))
        if self.itn:
            x = itn_text(x, canonicalize_glued=self.canonicalize_glued)
        return surface(x)

    def _format_tail_preview(self, tail: str) -> str:
        """Format a tail possibly containing multiple sentences with rolling
        dialogue-tag context; used for provisional and finalize."""
        t = surface(tail)
        if not t:
            return ""
        prev_term = self._last_term
        out = []
        for a, b in sentence_spans(t):
            seg = t[a:b]
            out.append(self._format_sentence(seg, prev_term))
            prev_term = self._term_of(seg)
        return " ".join(out)

    def _refresh(self) -> None:
        self._cached_stable = " ".join(self._stable_sentences)
        tail = self._raw[self._tail_start:].strip()
        self._cached_tail_raw = tail
        if not tail:
            self._cached_tail_fmt = ""
        elif self._finalized:
            self._cached_tail_fmt = self._format_tail_preview(tail)
        elif self.tail_mode == "provisional":
            self._cached_tail_fmt = self._format_tail_preview(tail)
        else:
            # raw tail: only whitespace-normalised; no ITN/case guesses
            self._cached_tail_fmt = surface(tail)

    def _advance_stable(self) -> None:
        if self._finalized:
            return
        span = self._raw[self._tail_start:]
        sents, consumed = self._complete_sentences(span)
        if sents:
            for s in sents:
                self._stable_sentences.append(self._format_sentence(s, self._last_term))
                self._last_term = self._term_of(s)
            self._tail_start += consumed
            # skip leading whitespace in tail bookkeeping
            while self._tail_start < len(self._raw) and self._raw[self._tail_start].isspace():
                self._tail_start += 1

    # -- public incremental API --------------------------------------------
    def reset(self) -> None:
        self._raw = ""
        self._stable_sentences = []
        self._tail_start = 0
        self._finalized = False
        self._version = 0
        self._last_term = ""
        self._refresh()

    def append_commit(self, delta: str) -> ViewSnapshot:
        """Append raw committed delta (word/chunk).  Never edits earlier raw."""
        if self._finalized:
            raise RuntimeError("append_commit after finalize(); call reset() first")
        if delta:
            # append with a separator only if needed (raw chunks normally carry
            # their own leading space from append_segment_text; be robust)
            if self._raw and not self._raw[-1].isspace() and not delta[:1].isspace():
                self._raw += " " + delta
            else:
                self._raw += delta
            self._version += 1
            self._advance_stable()
            self._refresh()
        return self.snapshot()

    def finalize(self) -> ViewSnapshot:
        if not self._finalized:
            self._finalized = True
            tail = surface(self._raw[self._tail_start:].strip())
            if tail:
                # format remaining tail sentence by sentence with rolling
                # dialogue-tag context (offsets into surface(tail))
                for a, b in sentence_spans(tail):
                    seg = tail[a:b]
                    self._stable_sentences.append(self._format_sentence(seg, self._last_term))
                    self._last_term = self._term_of(seg)
                self._tail_start = len(self._raw)
            self._refresh()
        return self.snapshot()

    def snapshot(self) -> ViewSnapshot:
        if self._finalized or not self._cached_tail_raw:
            formatted = self._cached_stable
        elif self._cached_stable:
            formatted = self._cached_stable + " " + self._cached_tail_fmt
        else:
            formatted = self._cached_tail_fmt
        formatted = surface(formatted)
        return ViewSnapshot(
            raw=self._raw, formatted=formatted, stable=self._cached_stable,
            tail_raw=self._cached_tail_raw, tail_formatted=self._cached_tail_fmt,
            stable_sentences=list(self._stable_sentences),
            n_sentences_finalized=len(self._stable_sentences), version=self._version,
        )
