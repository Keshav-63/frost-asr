"""Derived document-structure view for Frost-ASR transcripts (pure Python, stdlib only).

Turns raw committed text (or raw token events with timings) into a conservative,
word-preserving structural view: paragraphs, ordered lists from spoken enumerators,
bullets and (rare) headings.  This is a *derived view*: the raw transcript is
immutable and is never rewritten (punctuation/case/ITN are untouched); the
structural pass only groups and marks sentences.

Promoted from the validated prototype (``docs/STRUCTURAL_LAYOUT_REPORT.md``) with
two production changes:

* **Self-contained**: includes its own abbreviation-aware sentence splitter
  (same rules as the formatting-view prototype) so ``frost.view`` has no
  dependency on ``experiments/``.
* **Incremental streaming view**: :class:`StreamingStructuredView` caches
  finalized blocks and only classifies the pending sentence tail on each append
  (amortized O(new sentences) per chunk instead of recomputing every completed
  sentence, which was O(n^2) on long sessions).  See the class docstring.

Public API
----------
* :class:`StructureConfig`
* :func:`build_structure`, :func:`structure_from_tokens`, :func:`structure_with_diagnostics`
* :func:`group_token_words`, :func:`words_from_text`, :func:`sentence_spans`
* :class:`StreamingStructuredView` (``append_tokens`` / ``append_words`` /
  ``append_text`` / ``finalize`` / ``snapshot``)
* :func:`blocks_to_markdown`, :func:`blocks_to_txt`, :func:`blocks_to_json`,
  :func:`blocks_to_srt`, :func:`blocks_to_vtt`
* :func:`validate_structure`, :func:`accept_llm_structure`
* :func:`stable_signature`, :func:`is_stable_prefix`, :func:`item_view_line`

Rules summary (conservative; 0 lists/bullets/headings on the 157 real transcripts
audited in the report - real data stays paragraphs):
* ordered lists: First/Second/Third/... (delimiter required), Number/Point/Step/
  Item one|two|..., bare One/Two/Three only after a counted lead-in, generic
  next/then/after that continue an active list, finally/last close it;
* bullets: explicit Also/Plus/Besides/Moreover/Furthermore/Additionally/In
  addition/... and Another thing/reason/point...; unmarked bullets only after an
  anchored several/following/these-things lead-in (>= 2 qualifying sentences);
* headings: Title:/Heading: (h1), Topic:/Agenda:/Part one/... (h2), topic cues
  (h2), and a conservative short-title heuristic that needs a pause gap plus
  structural support from the next sentence;
* paragraphs: split at a pause gap > ``pause_threshold_s`` (0.8 s), or after
  ``max_sentences_per_para`` (4) sentences / ``max_words_per_para`` (80) words.

The optional LLM add-on is represented only by :func:`accept_llm_structure`, a
deterministic word-preservation gate over externally proposed blocks (no model
is run here).
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass

_SP = "\u2581"
LEAD_Q = "\"'“”‘([{"


def _tok_to_dict(t) -> dict:
    """Accept token dicts or TokenEvent-like objects (attrs ``piece``, ``t_s``, ``frame``, ``chunk``)."""
    if isinstance(t, dict):
        return t
    if all(hasattr(t, k) for k in ("piece", "t_s", "frame", "chunk")):
        return {"piece": t.piece, "t_s": t.t_s, "frame": t.frame, "chunk": t.chunk}
    return dict(t)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class StructureConfig:
    pause_threshold_s: float = 0.8
    max_sentences_per_para: int = 4
    max_words_per_para: int = 80
    list_min_items: int = 2
    enable_headings: bool = True
    enable_lists: bool = True
    enable_bullets: bool = True
    enable_unmarked_bullets: bool = True
    unmarked_item_max_words: int = 20
    short_heading_max_words: int = 8
    lookahead_sentences: int = 2   # legacy knob (the pending frontier is dynamic)
    min_cue_list_items: int = 2


# ---------------------------------------------------------------------------
# Sentence segmentation (abbreviation-aware; same rules as formatting view)
# ---------------------------------------------------------------------------
_ABBREV = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.",
    "e.g.", "i.e.", "a.m.", "p.m.", "approx.", "fig.", "dept.", "est.",
    "inc.", "ltd.", "co.", "vol.", "jan.", "feb.", "mar.", "apr.", "jun.",
    "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.",
}
_DOTTED_RE = re.compile(r"^(?:[a-z]\.){2,}$")
_INITIAL_RE = re.compile(r"^[a-z]\.$")
_CLOSERS = "\"')]}”’"
_TERMINAL_WORD_RE = re.compile(r"[.!?][\"')\]}”’]*$")


def _is_nonboundary_dot(text: str, i: int) -> bool:
    """True if the period at ``text[i]`` is part of an abbreviation / initial / dotted acronym."""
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
    return False


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans ``[start, end)`` of sentences in *text* (whitespace-trimmed).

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
    while i < n:
        ch = text[i]
        if ch in ".!?":
            end = i + 1
            if ch == "." and i + 1 < n and text[i + 1] == ".":
                # let the last dot of an ellipsis decide
                i += 1
                continue
            while end < n and text[end] in _CLOSERS:
                end += 1
            nxt_ws = end >= n or text[end].isspace()
            if nxt_ws and not (ch == "." and _is_nonboundary_dot(text, i)):
                s0 = start
                while s0 < end and text[s0].isspace():
                    s0 += 1
                s1 = end
                while s1 > s0 and text[s1 - 1].isspace():
                    s1 -= 1
                if s1 > s0:
                    spans.append((s0, s1))
                k = end
                while k < n and text[k].isspace():
                    k += 1
                start = k
                i = k
                continue
        i += 1
    s0 = start
    while s0 < n and text[s0].isspace():
        s0 += 1
    s1 = n
    while s1 > s0 and text[s1 - 1].isspace():
        s1 -= 1
    if s1 > s0:
        spans.append((s0, s1))
    return spans


def split_sentences(text: str) -> list[str]:
    return [text[a:b] for a, b in sentence_spans(text)]


def _word_ends_sentence(text: str) -> bool:
    """True if a single word ends a sentence (incremental equivalent of ``sentence_spans``)."""
    if not text or not _TERMINAL_WORD_RE.search(text):
        return False
    k = len(text) - 1
    while k >= 0 and text[k] in _CLOSERS:
        k -= 1
    if k < 0 or text[k] not in ".!?":
        return False
    if text[k] == "." and _is_nonboundary_dot(text, k):
        return False
    return True


# ---------------------------------------------------------------------------
# Token grouping (SentencePiece pieces -> words with token timestamps)
# ---------------------------------------------------------------------------
def group_token_words(tokens):
    """Group token dicts {piece, t_s[, frame, chunk]} into words.

    A piece starting with '▁' opens a new word; subword / punctuation /
    apostrophe pieces attach to the current word.  ``word.start_s`` = first
    token ``t_s``, ``word.end_s`` = last token ``t_s`` (frame end time).
    """
    words = []
    cur = None
    for ti, raw_tok in enumerate(tokens):
        tok = _tok_to_dict(raw_tok)
        piece = tok.get("piece", "")
        ts = tok.get("t_s")
        if piece.startswith(_SP) or cur is None:
            if cur is not None:
                words.append(cur)
            text = piece.replace(_SP, " ", 1) if piece.startswith(_SP) else piece
            cur = {"text": text, "tok0": ti, "tok1": ti + 1,
                   "start_s": float(ts) if ts is not None else None,
                   "end_s": float(ts) if ts is not None else None,
                   "frame0": tok.get("frame"), "frame1": tok.get("frame"),
                   "chunk0": tok.get("chunk"), "chunk1": tok.get("chunk")}
        else:
            cur["text"] += piece
            cur["tok1"] = ti + 1
            if ts is not None:
                if cur["start_s"] is None:
                    cur["start_s"] = float(ts)
                cur["end_s"] = float(ts)
            cur["frame1"] = tok.get("frame")
            cur["chunk1"] = tok.get("chunk")
    if cur is not None:
        words.append(cur)
    out = []
    for w in words:
        text = w["text"].strip()
        if text:
            w["text"] = text
            out.append(w)
    return out


def words_from_text(raw: str, word_times=None, default_start: float = 0.0,
                    default_step: float = 0.3):
    """Create word dicts from raw text and optional word timings.

    ``word_times`` may be ``[[start, end], ...]``, ``[{'start_s','end_s'}, ...]``
    or scalars; missing timings stay ``None`` (timing-free rules still work).
    """
    toks = [t for t in (raw or "").split() if t]
    out = []
    for i, text in enumerate(toks):
        st = en = None
        if word_times is not None and i < len(word_times):
            wt = word_times[i]
            if isinstance(wt, dict):
                st = wt.get("start_s", wt.get("t_s"))
                en = wt.get("end_s", st)
            elif isinstance(wt, (list, tuple)) and len(wt) >= 2:
                st, en = wt[0], wt[1]
            elif isinstance(wt, (int, float)):
                st = wt
                en = wt + 0.2
        out.append({"text": text,
                    "start_s": float(st) if st is not None else None,
                    "end_s": float(en) if en is not None else None})
    return out


# ---------------------------------------------------------------------------
# Cue parsing
# ---------------------------------------------------------------------------
_ORD_WORD_VALUE = {
    "first": 1, "firstly": 1, "second": 2, "secondly": 2, "third": 3, "thirdly": 3,
    "fourth": 4, "fourthly": 4, "fifth": 5, "fifthly": 5, "sixth": 6, "sixthly": 6,
    "seventh": 7, "seventhly": 7, "eighth": 8, "eighthly": 8, "ninth": 9,
    "ninthly": 9, "tenth": 10, "tenthly": 10,
}
_NUM_WORD = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_ORD_PHRASES = [
    ("first and foremost", 1), ("first of all", 1), ("first off", 1),
    ("to begin with", 1), ("to start with", 1), ("to start", 1), ("to begin", 1),
    ("second of all", 2), ("third of all", 3),
    ("firstly", 1), ("first", 1), ("secondly", 2), ("second", 2), ("thirdly", 3),
    ("third", 3), ("fourthly", 4), ("fourth", 4), ("fifthly", 5), ("fifth", 5),
    ("sixthly", 6), ("sixth", 6), ("seventhly", 7), ("seventh", 7),
    ("eighthly", 8), ("eighth", 8), ("ninthly", 9), ("ninth", 9),
    ("tenthly", 10), ("tenth", 10),
]
_ORD_PHRASES.sort(key=lambda x: -len(x[0]))
_ORD_ALT = "|".join(re.escape(p) for p, _ in _ORD_PHRASES)
_ORD_VALUE = {p: v for p, v in _ORD_PHRASES}
_LEAD = r"[\"'“”‘(\[]*"
_NUM_ALT = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|1|2|3|4|5|6|7|8|9|10)"

_OL_ORD_RE = re.compile(rf"^(?P<lead>{_LEAD})(?P<marker>{_ORD_ALT})\s*[,:;]", re.I)
_OL_CLOSE_RE = re.compile(rf"^(?P<lead>{_LEAD})(?P<marker>last\s+but\s+not\s+least|lastly|finally|last)\s*[,:;]", re.I)
_OL_GENERIC_RE = re.compile(rf"^(?P<lead>{_LEAD})(?P<marker>after\s+that|afterwards|next|then)\s*[,:;]", re.I)
_OL_NUMBERED_RE = re.compile(rf"^(?P<lead>{_LEAD})(?P<marker>(?:number|point|step|item)\s+(?P<val>{_NUM_ALT}))\s*[,:;]", re.I)
_OL_BARE_RE = re.compile(rf"^(?P<lead>{_LEAD})(?P<marker>(?P<val>{_NUM_ALT}))\s*[,:;]", re.I)

_BULLET_COMMA_RE = re.compile(
    rf"^(?P<lead>{_LEAD})(?P<marker>also|plus|besides|moreover|furthermore|additionally|"
    r"in\s+addition|on\s+top\s+of\s+that|what(?:'s| is)\s+more|for\s+one\s+thing)\s*[,:;]", re.I)
_BULLET_ANOTHER_RE = re.compile(
    rf"^(?P<lead>{_LEAD})(?P<marker>another\s+(?:thing|reason|point|factor|benefit|option|example|way))"
    r"(?:\s+(?:is|was))?(?=\s|[,:;.!?]|$)", re.I)

_HEAD_EXPLICIT_RE = re.compile(
    rf"^(?P<lead>{_LEAD})(?P<marker>(?:part|section|chapter|module|lesson|unit)\s+{_NUM_ALT})\b", re.I)
_HEAD_LABEL_RE = re.compile(rf"^(?P<lead>{_LEAD})(?P<marker>title|heading|topic|agenda)\s*:", re.I)
_TOPIC_RE = re.compile(
    r"^(?P<lead>[\"'“”‘(\[]*)(?:let(?:'s| us)\s+(?:talk|start|begin|look)\s+(?:about|at|with|by)\b|"
    r"today\s+(?:we(?:'ll| will)?|i(?:'ll| will)?|you(?:'ll| will)?)\s+(?:cover|talk about|go over|discuss|look at|learn|see)\b|"
    r"in this\s+(?:video|section|episode|guide|tutorial|lesson|chapter|part)\b|"
    r"this\s+(?:video|section|guide|episode|lesson)\s+(?:covers|will cover|is about)\b|"
    r"here(?:'s| is)\s+what\s+(?:we(?:'ll| will)?|you(?:'ll| will)?)\s+(?:cover|talk about|learn|do|go over)\b|"
    r"the topic is\b)", re.I)

_LEAD_NOUNS = (r"(?:things?|reasons?|steps?|ways?|points?|ideas?|tips?|examples?|options?|"
               r"benefits?|problems?|questions?|rules?|parts?|types?|kinds?|items?|areas?|"
               r"factors?|goals?|features?|lessons?|phases?|stages?|mistakes?|categories?|"
               r"guidelines?|considerations?|principles?|tasks?|checks?|topics?)")
_COUNT_NUM = r"(?:two|three|four|five|six|seven|eight|nine|ten|\d+)"
_LEADIN_COUNT_NUM_RE = re.compile(rf"\b(?P<num>{_COUNT_NUM})\s+{_LEAD_NOUNS}\b", re.I)
_LEADIN_VERB_RE = re.compile(
    r"\b(?:there are|there're|here are|here's|here is|i have|we have|i've got|we've got|i've|we've|"
    r"these are|below are|cover|covering|go through|going through|go over|going over|outline|list|"
    r"talk about|discuss|explain|share|show you)\b", re.I)
_LEADIN_COUNT_PREFIX_RE = re.compile(
    r"^(?:so|now|okay|alright|and|but|first(?:ly)?|today|in this\s+\w+|this\s+\w+|the following|below|here(?:'s| is| are))\b", re.I)
_LEADIN_SEVERAL_RE = re.compile(
    rf"^(?:[\"'“”‘(\[]*)(?:so|now|okay|alright|and|but)?\s*(?P<intro>there are|there're|here are|these are|below are|the following are|the following|we have|i have|i've got|we've got|several|a few|a couple of|many|some)\b"
    rf"[^.!?]*?\b(?:several|a few|a couple of|many|some|these|the following|below)\s+{_LEAD_NOUNS}\b", re.I)
_LEADIN_FOLLOW_RE = re.compile(
    r"^(?:[\"'“”‘(\[]*)(?:so|now|okay|alright|and|but)?\s*(?:the following|as follows|here's what|here is what|these are|below are)\b", re.I)


@dataclass
class CueInfo:
    block: str | None = None          # 'ol' | 'ul' | 'h1' | 'h2' | None
    subtype: str = ""                 # first/ordinal/next/close/number/bare/bullet/head_explicit/head_label/topic
    value: int | None = None
    closes: bool = False
    needs_leadin: bool = False
    marker_raw: str = ""              # raw prefix replaced for ol items
    cue_words: int = 0
    content: str = ""                 # sentence after consumed cue prefix
    heading_level: str = ""


def _strip_lead(s: str) -> str:
    return s.lstrip(LEAD_Q)


def _lead_len(s: str) -> int:
    return len(s) - len(_strip_lead(s))


def parse_cue(sentence: str) -> CueInfo:
    """Parse block-start cue at the beginning of one raw sentence."""
    s = (sentence or "").strip()
    if not s:
        return CueInfo()
    # headings first (explicit / label / topic)
    m = _HEAD_LABEL_RE.match(s)
    if m:
        label = m.group("marker").lower()
        lvl = "h1" if label in ("title", "heading") else "h2"
        return CueInfo(block=lvl, subtype="head_label", heading_level=lvl)
    m = _HEAD_EXPLICIT_RE.match(s)
    if m:
        return CueInfo(block="h2", subtype="head_explicit", heading_level="h2")
    m = _TOPIC_RE.match(s)
    if m:
        return CueInfo(block="h2", subtype="topic", heading_level="h2")
    # bullets (item text kept intact; marker added)
    m = _BULLET_COMMA_RE.match(s)
    if m:
        return CueInfo(block="ul", subtype="bullet", marker_raw="", cue_words=0)
    m = _BULLET_ANOTHER_RE.match(s)
    if m:
        return CueInfo(block="ul", subtype="bullet", marker_raw="", cue_words=0)
    # ordered list cues with comma/colon/semicolon delimiter
    for rx, subtype, needs_leadin, closes in (
            (_OL_NUMBERED_RE, "numbered", False, False),
            (_OL_ORD_RE, "ordinal", False, False),
            (_OL_CLOSE_RE, "close", False, True),
            (_OL_GENERIC_RE, "generic", False, False),
            (_OL_BARE_RE, "bare", True, False)):
        m = rx.match(s)
        if not m:
            continue
        marker_raw = s[:m.end()]
        content = s[m.end():].strip()
        if not content:
            continue
        val = None
        if subtype == "ordinal":
            val = _ORD_VALUE.get(re.sub(r"\s+", " ", m.group("marker").lower()))
        elif subtype in ("numbered", "bare"):
            v = m.group("val").lower()
            val = int(v) if v.isdigit() else _NUM_WORD.get(v)
        cue_words = len(marker_raw.split())
        return CueInfo(block="ol", subtype=subtype, value=val, closes=closes,
                       needs_leadin=needs_leadin, marker_raw=marker_raw,
                       cue_words=cue_words, content=content)
    return CueInfo()


def detect_leadin(sentence: str) -> dict | None:
    """Detect list lead-in / count announcement in one sentence."""
    s = _strip_lead((sentence or "").strip())
    if not s:
        return None
    low = s.lower()
    m = _LEADIN_COUNT_NUM_RE.search(low)
    if m:
        before = low[:m.start()]
        count = int(m.group("num")) if m.group("num").isdigit() else _NUM_WORD.get(m.group("num"))
        if (_LEADIN_VERB_RE.search(before) or m.start() <= 12
                or _LEADIN_COUNT_PREFIX_RE.match(low)):
            return {"kind": "counted", "count": count, "raw": m.group(0)}
    if _LEADIN_SEVERAL_RE.match(low):
        return {"kind": "several", "count": None, "raw": _LEADIN_SEVERAL_RE.match(low).group(0)}
    if _LEADIN_FOLLOW_RE.match(low):
        return {"kind": "following", "count": None, "raw": _LEADIN_FOLLOW_RE.match(low).group(0)}
    return None


# ---------------------------------------------------------------------------
# Sentence preparation (static)
# ---------------------------------------------------------------------------
_TERMINAL_RE = re.compile(r'[.!?]["\')\]}”’]*$')


def _word_offsets(raw: str, words):
    offs = []
    pos = 0
    for w in words:
        text = w.get("text", "")
        idx = raw.find(text, pos)
        if idx < 0:
            m = re.search(r"\S+", raw[pos:])
            if not m:
                return None
            idx = pos + m.start()
            end = pos + m.end()
        else:
            end = idx + len(text)
        offs.append((idx, end))
        pos = end
    return offs


def prepare_sentences(words, raw: str | None = None, *, final: bool = True, config: StructureConfig | None = None):
    """Build sentence records from words (+ optional raw string).

    Returns ``{'raw', 'words', 'sentences'}`` where each sentence has
    ``text``, ``word_start``/``word_end`` (global word indices),
    ``start_s``/``end_s``, ``complete``, ``cue``, ``leadin`` and timing gap to
    the next sentence.  A complete sentence ends with [.!?] (abbreviation /
    decimal guarded by ``sentence_spans``); an unpunctuated trailing fragment is
    incomplete unless ``final``.
    """
    cfg = config or StructureConfig()
    raw = raw if raw is not None else " ".join(w.get("text", "") for w in words)
    raw = raw.strip()
    offs = _word_offsets(raw, words) if raw else []
    rec = {"raw": raw, "words": words, "sentences": [], "punct_only_tail": None}
    if not raw or not words or offs is None:
        return rec
    spans = sentence_spans(raw)
    sents = []
    for a, b in spans:
        text = raw[a:b]
        idxs = [i for i, (s, e) in enumerate(offs) if s >= a and e <= b]
        if not idxs:
            continue
        i0, i1 = idxs[0], idxs[-1]
        complete = bool(_TERMINAL_RE.search(text)) or bool(final)
        st = words[i0].get("start_s")
        en = words[i1].get("end_s")
        cue = parse_cue(text)
        lead = detect_leadin(text)
        sents.append({
            "index": len(sents), "text": text, "char_start": a, "char_end": b,
            "word_start": i0, "word_end": i1 + 1, "words": [words[j]["text"] for j in range(i0, i1 + 1)],
            "n_words": i1 + 1 - i0, "start_s": st, "end_s": en,
            "complete": complete, "cue": cue, "leadin": lead, "gap_next_s": None,
        })
    for k in range(len(sents) - 1):
        a = sents[k].get("end_s")
        b = sents[k + 1].get("start_s")
        if a is not None and b is not None:
            sents[k]["gap_next_s"] = round(float(b) - float(a), 4)
    rec["sentences"] = sents
    return rec


# ---------------------------------------------------------------------------
# Classification (ordered lists, bullets, headings)
# ---------------------------------------------------------------------------
_PRONOUN_STARTS = {
    "this", "that", "these", "those", "it", "it's", "its", "i", "i'm", "you", "you're",
    "we", "we're", "they", "they're", "he", "he's", "she", "she's", "there", "there's",
    "here", "here's", "what", "what's", "how", "why", "when", "where", "who", "which",
    "hello", "hi", "okay", "ok", "well", "yes", "no", "but", "and", "so", "also", "then",
    "now", "just", "very", "good", "right", "sure", "thanks", "thank", "listen", "look",
    "wait", "sorry", "please", "actually", "basically", "still", "however", "finally",
}
_UNMARKED_STOP_STARTS = {
    "but", "so", "however", "therefore", "thus", "overall", "then", "now", "finally",
    "lastly", "for", "you", "i", "i'm", "well", "okay", "alright", "meanwhile", "instead",
    "still", "yet", "actually", "basically", "which", "that", "that's", "this", "these",
    "in", "on", "after", "before", "when", "if", "although", "though", "because",
}
_FINITE_WORDS = {
    "is", "are", "was", "were", "be", "been", "being", "am", "has", "have", "had",
    "do", "does", "did", "will", "would", "can", "could", "should", "may", "might",
    "must", "shall", "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't",
    "didn't", "won't", "can't", "couldn't", "shouldn't", "wouldn't", "it's", "that's",
    "takes", "makes", "gives", "means", "includes", "works", "helps", "depends",
    "comes", "goes", "looks", "seems", "shows", "covers", "contains", "needs",
    "runs", "costs", "saves", "reduces", "allows", "lets", "supports", "offers",
}
_TERMINAL_Q_RE = re.compile(r'[!?]["\')\]}”’]*$')


def _first_word_low(text: str) -> str:
    x = _strip_lead(text).strip()
    if not x:
        return ""
    return re.sub(r"^[^\w']+|[^\w']+$", "", x.split()[0].lower())


def _terminator(text: str) -> str:
    t = text.rstrip()
    k = len(t) - 1
    while k >= 0 and t[k] in "\"')]}”’":
        k -= 1
    return t[k] if k >= 0 else ""


def _unmarked_qualifies(sk: dict, cfg: StructureConfig) -> bool:
    if sk["cue"].block is not None or sk["leadin"] is not None:
        return False
    if not (2 <= sk["n_words"] <= cfg.unmarked_item_max_words):
        return False
    if _TERMINAL_Q_RE.search(sk["text"]):
        return False
    if _first_word_low(sk["text"]) in _UNMARKED_STOP_STARTS:
        return False
    return True


def _short_title_shape(s: dict, cfg: StructureConfig) -> bool:
    words = s["text"].split()
    if not (2 <= len(words) <= cfg.short_heading_max_words):
        return False
    if _TERMINAL_Q_RE.search(s["text"]):
        return False
    if _first_word_low(s["text"]) in _PRONOUN_STARTS:
        return False
    if s["cue"].block is not None:
        return False
    low_words = [re.sub(r"^[^\w']+|[^\w']+$", "", w.lower()) for w in words]
    if any(w in _FINITE_WORDS for w in low_words):
        return False
    return True


def _new_ctx() -> dict:
    """Empty incremental-classification context (also seeds static classification)."""
    return {
        "prev_leadin": None,        # leadin dict of the previous frozen sentence
        "prev_leadin_open": False,  # previous frozen sentence is an eligible unmarked-bullet lead-in
        "prev_end_s": None,         # end_s of the previous frozen sentence
        "open_ol": None,            # {'run','expected','n_items','block_idx'} open confirmed ordered run
        "open_ul": None,            # {'run','source','n_items','block_idx'} open bullet run
        "open_para": None,          # block index of the open paragraph (if any)
        "next_ol_run": 0,
        "next_bullet_run": 1000,
        "next_unmarked_run": 2000,
    }


def _classify_active(sents, cfg: StructureConfig, ctx: dict):
    """Classify complete sentence slice ``sents`` (local indices 0..n-1).

    ``ctx`` supplies the frozen-prefix context (previous leadin, open ordered /
    bullet runs).  With :func:`_new_ctx` this is exactly the prototype static
    classifier.  Returns ``(maps, diag, counters)`` where
    ``maps = {'ol','ul','heading'}`` and ``counters`` holds the advanced run-id
    counters.  ``sents`` are not modified.
    """
    n = len(sents)
    ol_map, ul_map, heading_map = {}, {}, {}
    diag = {"rejected_ol_candidates": [], "bullet_runs": 0, "unmarked_runs": 0,
            "short_titles": [], "ordered_runs": 0}
    counters = {"ol": int(ctx.get("next_ol_run", 0)),
                "bullet": int(ctx.get("next_bullet_run", 1000)),
                "unmarked": int(ctx.get("next_unmarked_run", 2000))}

    def prev_leadin(k):
        if k > 0:
            return sents[k - 1]["leadin"]
        return ctx.get("prev_leadin")

    # 1. ordered lists (confirmed >= 2 items, sequence breaks end list)
    if cfg.enable_lists:
        i = 0
        open_ol = ctx.get("open_ol")
        if open_ol is not None:
            # continue the open confirmed run from the frozen prefix
            run = open_ol["run"]
            expected = int(open_ol["expected"])
            item_idx = int(open_ol["n_items"])
            k = 0
            while k < n:
                ck = sents[k]["cue"]
                if ck.block != "ol":
                    break
                if ck.closes:
                    ol_map[k] = {"run": run, "item": item_idx, "marker": f"{item_idx + 1}.",
                                 "raw_marker": ck.marker_raw, "cue_words": ck.cue_words,
                                 "content": ck.content, "closes": True, "expected_after": expected}
                    k += 1
                    item_idx += 1
                    break
                if ck.subtype == "generic":
                    ol_map[k] = {"run": run, "item": item_idx, "marker": f"{item_idx + 1}.",
                                 "raw_marker": ck.marker_raw, "cue_words": ck.cue_words,
                                 "content": ck.content, "closes": False, "expected_after": expected + 1}
                    k += 1
                    expected += 1
                    item_idx += 1
                    continue
                if ck.value == expected:
                    ol_map[k] = {"run": run, "item": item_idx, "marker": f"{item_idx + 1}.",
                                 "raw_marker": ck.marker_raw, "cue_words": ck.cue_words,
                                 "content": ck.content, "closes": False, "expected_after": expected + 1}
                    k += 1
                    expected += 1
                    item_idx += 1
                    continue
                break
            i = k
        while i < n:
            s = sents[i]
            c = s["cue"]
            if c.block != "ol":
                i += 1
                continue
            can_start = False
            if c.closes or c.subtype == "generic":
                can_start = False
            elif c.needs_leadin:
                pl = prev_leadin(i)
                can_start = bool(pl and pl.get("kind") == "counted" and c.value == 1)
            else:
                can_start = (c.value == 1)
            if not can_start:
                i += 1
                continue
            recs = [(i, {"closes": False, "expected_after": 2})]
            k = i + 1
            expected = 2
            while k < n:
                ck = sents[k]["cue"]
                if ck.block != "ol":
                    break
                if ck.closes:
                    recs.append((k, {"closes": True, "expected_after": expected}))
                    k += 1
                    break
                if ck.subtype == "generic":
                    recs.append((k, {"closes": False, "expected_after": expected + 1}))
                    k += 1
                    expected += 1
                    continue
                if ck.value == expected:
                    recs.append((k, {"closes": False, "expected_after": expected + 1}))
                    k += 1
                    expected += 1
                    continue
                break
            if len(recs) >= max(2, cfg.min_cue_list_items):
                run = counters["ol"]
                counters["ol"] += 1
                for idx, (si, meta) in enumerate(recs):
                    ci = sents[si]["cue"]
                    ol_map[si] = {"run": run, "item": idx, "marker": f"{idx + 1}.",
                                  "raw_marker": ci.marker_raw, "cue_words": ci.cue_words,
                                  "content": ci.content, "closes": meta["closes"],
                                  "expected_after": meta["expected_after"]}
                diag["ordered_runs"] += 1
                i = k
                continue
            diag["rejected_ol_candidates"].append({"index": s["index"], "text": s["text"],
                                                   "reason": "no valid second item"})
            i += 1

    # 2. explicit bullet cues (single or consecutive; full sentence kept as item text)
    if cfg.enable_bullets:
        i = 0
        open_ul = ctx.get("open_ul")
        if open_ul is not None and open_ul.get("source") == "bullet":
            run = open_ul["run"]
            item_idx = int(open_ul["n_items"])
            k = 0
            while k < n and k not in ol_map and sents[k]["cue"].block == "ul":
                ul_map[k] = {"run": run, "item": item_idx, "marker": "-", "source": "bullet"}
                item_idx += 1
                k += 1
            i = k
        while i < n:
            if i in ol_map or sents[i]["cue"].block != "ul":
                i += 1
                continue
            run = counters["bullet"]
            counters["bullet"] += 1
            items = [i]
            k = i + 1
            while k < n and k not in ol_map and sents[k]["cue"].block == "ul":
                items.append(k)
                k += 1
            for idx, si in enumerate(items):
                ul_map[si] = {"run": run, "item": idx, "marker": "-", "source": "bullet"}
            diag["bullet_runs"] += 1
            i = k

    # 3. unmarked items after an explicit "several/following things" lead-in
    if cfg.enable_bullets and cfg.enable_unmarked_bullets:
        def start_unmarked(k0, run):
            items = []
            k = k0
            while k < n and k not in ol_map and k not in ul_map and _unmarked_qualifies(sents[k], cfg):
                items.append(k)
                k += 1
            if len(items) >= 2:
                for idx, si in enumerate(items):
                    ul_map[si] = {"run": run, "item": idx, "marker": "-", "source": "unmarked"}
                return True, k
            return False, k0

        i = 0
        open_ul = ctx.get("open_ul")
        if open_ul is not None and open_ul.get("source") == "unmarked":
            run = open_ul["run"]
            item_idx = int(open_ul["n_items"])
            k = 0
            while k < n and k not in ol_map and k not in ul_map and _unmarked_qualifies(sents[k], cfg):
                ul_map[k] = {"run": run, "item": item_idx, "marker": "-", "source": "unmarked"}
                item_idx += 1
                k += 1
            i = k
        # virtual lead-in immediately before the active slice (frozen previous sentence)
        if i == 0 and ctx.get("prev_leadin_open") and 0 not in ol_map and 0 not in ul_map:
            run = counters["unmarked"]
            ok, k = start_unmarked(0, run)
            if ok:
                counters["unmarked"] += 1
                diag["unmarked_runs"] += 1
                i = k
        while i < n:
            if i in ol_map or i in ul_map:
                i += 1
                continue
            lead = sents[i]["leadin"]
            if not lead or lead.get("kind") not in ("several", "following"):
                i += 1
                continue
            run = counters["unmarked"]
            ok, k = start_unmarked(i + 1, run)
            if ok:
                counters["unmarked"] += 1
                diag["unmarked_runs"] += 1
                i = k
                continue
            i += 1

    # 4. headings: explicit/label/topic cues
    if cfg.enable_headings:
        for si, s in enumerate(sents):
            if si in ol_map or si in ul_map:
                continue
            c = s["cue"]
            if c.block in ("h1", "h2"):
                heading_map[si] = {"level": c.block, "subtype": c.subtype}
        # 5. conservative short standalone title candidate:
        #    2..8 words, not pronoun/question/discourse, no finite verb, a real
        #    pause after it and structural support from the next sentence.
        for si, s in enumerate(sents):
            if si in heading_map or si in ol_map or si in ul_map:
                continue
            nxt = sents[si + 1] if si + 1 < n else None
            if nxt is None:
                continue
            if not _short_title_shape(s, cfg):
                continue
            support = ((si + 1) in ol_map or (si + 1) in ul_map
                       or nxt["cue"].block in ("h1", "h2")
                       or (nxt["leadin"] is not None
                           and nxt["leadin"].get("kind") in ("counted", "several", "following")))
            if not support:
                continue
            gap = s.get("gap_next_s")
            if gap is None or gap < cfg.pause_threshold_s:
                continue
            heading_map[si] = {"level": "h2", "subtype": "short_title"}
            diag["short_titles"].append({"index": s["index"], "text": s["text"], "gap_next_s": gap})
    return {"ol": ol_map, "ul": ul_map, "heading": heading_map}, diag, counters


def _earliest_pending_active(sents, cfg: StructureConfig, maps, prev_leadin) -> int:
    """Earliest active sentence whose final block classification could still change.

    Sentences before this index are safe to freeze as a monotonic stable prefix.
    Pending cases (at most the trailing 1-2 sentences):
      * ordered-list start cue at the last sentence (needs a second item);
      * first unmarked "several things" item right after its lead-in at the last sentence;
      * a short-title candidate with no next sentence yet, or whose next sentence
        is itself a still-unconfirmed ordered-list start.
    """
    n = len(sents)
    if n == 0:
        return 0
    ol_map, ul_map, heading_map = maps["ol"], maps["ul"], maps["heading"]
    last = n - 1
    pending = n

    def leadin_before(k):
        return sents[k - 1]["leadin"] if k > 0 else prev_leadin

    def ol_can_start(k):
        s = sents[k]
        c = s["cue"]
        if c.block != "ol" or c.closes or c.subtype == "generic":
            return False
        if c.needs_leadin:
            pl = leadin_before(k)
            return bool(pl and pl.get("kind") == "counted" and c.value == 1)
        return c.value == 1

    # 1. pending ordered-list first item at the end
    if last not in ol_map and ol_can_start(last):
        pending = min(pending, last)
    # 2. pending first unmarked bullet item after several/following lead-in
    if (cfg.enable_bullets and cfg.enable_unmarked_bullets
            and last not in ul_map and last not in ol_map and last not in heading_map):
        lead = leadin_before(last)
        if (lead and lead.get("kind") in ("several", "following")
                and _unmarked_qualifies(sents[last], cfg)):
            pending = min(pending, last)
    # 3. pending short-title candidate (needs next sentence / confirmation)
    if cfg.enable_headings:
        for i in range(max(0, n - 2), n):
            if i in heading_map or i in ol_map or i in ul_map:
                continue
            s = sents[i]
            if not _short_title_shape(s, cfg):
                continue
            if i + 1 >= n:
                pending = min(pending, i)
                continue
            gap = s.get("gap_next_s")
            if gap is None or gap < cfg.pause_threshold_s:
                continue
            nxt = sents[i + 1]
            support = ((i + 1) in ol_map or (i + 1) in ul_map
                       or nxt["cue"].block in ("h1", "h2")
                       or (nxt["leadin"] is not None
                           and nxt["leadin"].get("kind") in ("counted", "several", "following")))
            if support:
                continue
            if i + 1 == last and ol_can_start(last):
                pending = min(pending, i)
    return pending


# ---------------------------------------------------------------------------
# Block construction (incremental-friendly: appends into an existing list)
# ---------------------------------------------------------------------------
def _base_item(s, *, marker=None, raw_marker=None, cue_words=0, text=None):
    return {
        "id": f"s{s['index']}", "text": text if text is not None else s["text"],
        "raw_text": s["text"], "marker": marker, "raw_marker": raw_marker,
        "cue_words": cue_words, "sentence_indices": [s["index"]],
        "word_start": s["word_start"], "word_end": s["word_end"],
        "char_start": s["char_start"], "char_end": s["char_end"],
        "start_s": s.get("start_s"), "end_s": s.get("end_s"),
    }


def _refresh_block(block: dict) -> dict:
    items = block["items"]
    block["word_start"] = items[0]["word_start"]
    block["word_end"] = items[-1]["word_end"]
    block["start_s"] = items[0].get("start_s")
    block["end_s"] = items[-1].get("end_s")
    block["n_words"] = sum(len(it["text"].split()) for it in items)
    block["n_raw_words"] = sum(it["word_end"] - it["word_start"] for it in items)
    return block


def _make_block(btype, items):
    return _refresh_block({
        "type": btype, "items": items,
        "word_start": 0, "word_end": 0, "start_s": None, "end_s": None,
        "n_words": 0, "n_raw_words": 0,
    })


def _build_into(sents, front: int, cfg: StructureConfig, maps, blocks: list, ctx: dict,
                prev_gap_s: float | None = None) -> None:
    """Append blocks for active-sentence indices ``0..front-1`` into ``blocks``.

    ``blocks`` may already hold frozen blocks; ``ctx`` supplies open
    ``open_ol`` / ``open_ul`` / ``open_para`` targets so continuation runs and
    paragraphs extend the existing frozen block (blocks only ever grow by
    appending items / new blocks).
    """
    ol_map, ul_map, heading_map = maps["ol"], maps["ul"], maps["heading"]
    para_idx = ctx.get("open_para")
    if para_idx is not None and not (0 <= para_idx < len(blocks) and blocks[para_idx]["type"] == "para"):
        para_idx = None
    open_ol = ctx.get("open_ol")
    open_ul = ctx.get("open_ul")
    i = 0
    while i < front:
        s = sents[i]
        if i in heading_map:
            para_idx = None
            h = heading_map[i]
            it = _base_item(s, marker=("#" if h["level"] == "h1" else "##"))
            it["heading_subtype"] = h["subtype"]
            blocks.append(_make_block(h["level"], [it]))
            i += 1
            continue
        if i in ol_map:
            m0 = ol_map[i]
            run = m0["run"]
            cont = (open_ol is not None and run == open_ol["run"]
                    and 0 <= open_ol["block_idx"] < len(blocks)
                    and blocks[open_ol["block_idx"]]["type"] == "ol")
            if cont:
                b = blocks[open_ol["block_idx"]]
            else:
                if m0["item"] != 0:
                    i += 1
                    continue
                para_idx = None
                b = None
            new_items = []
            k = i
            while k < front and k in ol_map and ol_map[k]["run"] == run:
                mk = ol_map[k]
                it = _base_item(sents[k], marker=mk["marker"], raw_marker=mk["raw_marker"],
                                cue_words=mk["cue_words"], text=mk["content"])
                it["list_raw_cue"] = mk["raw_marker"]
                new_items.append(it)
                k += 1
            if cont:
                b["items"].extend(new_items)
                _refresh_block(b)
            else:
                blocks.append(_make_block("ol", new_items))
            i = k
            continue
        if i in ul_map:
            m0 = ul_map[i]
            run = m0["run"]
            cont = (open_ul is not None and run == open_ul["run"]
                    and 0 <= open_ul["block_idx"] < len(blocks)
                    and blocks[open_ul["block_idx"]]["type"] == "ul")
            if cont:
                b = blocks[open_ul["block_idx"]]
            else:
                if m0["item"] != 0:
                    i += 1
                    continue
                para_idx = None
                b = None
            new_items = []
            k = i
            while k < front and k in ul_map and ul_map[k]["run"] == run:
                mk = ul_map[k]
                it = _base_item(sents[k], marker="-")
                it["bullet_source"] = mk.get("source", "bullet")
                new_items.append(it)
                k += 1
            if cont:
                b["items"].extend(new_items)
                _refresh_block(b)
            else:
                blocks.append(_make_block("ul", new_items))
            i = k
            continue
        # plain paragraph sentence
        if para_idx is not None:
            gap = prev_gap_s if i == 0 else sents[i - 1].get("gap_next_s")
            pb = blocks[para_idx]
            brk = False
            if gap is not None and gap > cfg.pause_threshold_s:
                brk = True
            if len(pb["items"]) >= cfg.max_sentences_per_para:
                brk = True
            if pb["items"] and pb["n_words"] + s["n_words"] > cfg.max_words_per_para:
                brk = True
            if brk:
                para_idx = None
        if para_idx is None:
            blocks.append(_make_block("para", [_base_item(s)]))
            para_idx = len(blocks) - 1
        else:
            blocks[para_idx]["items"].append(_base_item(s))
            _refresh_block(blocks[para_idx])
        i += 1


def _gap(a, b):
    if a is None or b is None:
        return None
    return round(float(b) - float(a), 4)


def _classify_static(sents, cfg: StructureConfig):
    ctx = _new_ctx()
    maps, diag, counters = _classify_active(sents, cfg, ctx)
    return maps, diag, counters, ctx


def _filter_blocks_frontier(blocks, frontier_sentence: int):
    """Keep only items with sentence index < frontier; recompute block aggregates."""
    out = []
    for b in blocks:
        keep = [it for it in b["items"] if it["sentence_indices"][0] < frontier_sentence]
        if keep:
            nb = _make_block(b["type"], keep)
            if b["type"] in ("h1", "h2"):
                nb["items"][0]["heading_subtype"] = b["items"][0].get("heading_subtype", "")
            out.append(nb)
    return out


# ---------------------------------------------------------------------------
# Static entry points
# ---------------------------------------------------------------------------
def build_structure(raw: str, *, words=None, word_times=None, config: StructureConfig | None = None):
    """Static raw text (+ optional word/token timing) -> blocks list."""
    cfg = config or StructureConfig()
    if words is None:
        words = words_from_text(raw, word_times)
    rec = prepare_sentences(words, raw, final=True, config=cfg)
    sents = rec["sentences"]
    if not sents:
        return []
    maps, _diag, _counters, ctx = _classify_static(sents, cfg)
    blocks: list = []
    _build_into(sents, len(sents), cfg, maps, blocks, ctx, None)
    return blocks


def structure_from_tokens(tokens, config: StructureConfig | None = None, raw: str | None = None):
    words = group_token_words(tokens)
    if raw is None:
        raw = " ".join(w["text"] for w in words)
    return build_structure(raw, words=words, config=config)


def structure_with_diagnostics(raw: str, *, words=None, word_times=None, config=None):
    cfg = config or StructureConfig()
    if words is None:
        words = words_from_text(raw, word_times)
    rec = prepare_sentences(words, raw, final=True, config=cfg)
    sents = rec["sentences"]
    maps, diag, _counters, ctx = _classify_static(sents, cfg)
    blocks: list = []
    if sents:
        _build_into(sents, len(sents), cfg, maps, blocks, ctx, None)
    return blocks, {
        "diagnostics": diag, "sentences": sents,
        "cue_sentences": [{"index": s["index"], "cue": s["cue"].__dict__} for s in sents if s["cue"].block],
        "leadin_sentences": [{"index": s["index"], "leadin": s["leadin"]} for s in sents if s["leadin"]],
    }


# ---------------------------------------------------------------------------
# Stable prefix helpers (streaming)
# ---------------------------------------------------------------------------
def _item_sig(bi, b, it):
    return (bi, b["type"], it.get("id"), it.get("marker"), it.get("raw_marker"),
            it.get("cue_words"), it.get("text"), it.get("raw_text"),
            it.get("word_start"), it.get("word_end"))


def stable_signature(blocks):
    sig = []
    for bi, b in enumerate(blocks):
        for it in b["items"]:
            sig.append(_item_sig(bi, b, it))
    return sig


def is_stable_prefix(prev_blocks, cur_blocks) -> bool:
    """True if every previous block/item is unchanged at the same index/order;
    blocks may grow by appending items or new blocks."""
    a = stable_signature(prev_blocks)
    b = stable_signature(cur_blocks)
    return len(b) >= len(a) and b[:len(a)] == a


# ---------------------------------------------------------------------------
# Markdown / txt / JSON / SRT / VTT exports
# ---------------------------------------------------------------------------
def item_view_line(btype: str, it: dict, index: int = 0) -> str:
    if btype == "h1":
        return "# " + it["text"]
    if btype == "h2":
        return "## " + it["text"]
    if btype == "ol":
        return f"{it.get('marker') or (str(index + 1) + '.')} {it['text']}"
    if btype == "ul":
        return "- " + it["text"]
    return it["text"]


def blocks_to_markdown(blocks) -> str:
    lines = []
    for b in blocks:
        if b["type"] == "para":
            lines.append(" ".join(it["text"] for it in b["items"]))
        else:
            for k, it in enumerate(b["items"]):
                lines.append(item_view_line(b["type"], it, k))
        lines.append("")
    return "\n".join(lines).strip()


def blocks_to_txt(blocks) -> str:
    lines = []
    for b in blocks:
        if b["type"] == "para":
            lines.append(" ".join(it["text"] for it in b["items"]))
        elif b["type"] in ("h1", "h2"):
            lines.append(b["items"][0]["text"])
        elif b["type"] == "ol":
            for k, it in enumerate(b["items"]):
                lines.append(f"{it.get('marker') or (str(k + 1) + '.')} {it['text']}")
        elif b["type"] == "ul":
            for it in b["items"]:
                lines.append("- " + it["text"])
        lines.append("")
    return "\n".join(lines).strip()


def blocks_to_json(blocks):
    return blocks


def _iter_timed_cues(blocks):
    for b in blocks:
        for k, it in enumerate(b["items"]):
            st, en = it.get("start_s"), it.get("end_s")
            if st is None or en is None:
                continue
            en = max(float(en), float(st) + 0.2)
            text = item_view_line(b["type"], it, k)
            yield float(st), float(en), text


def _ts(t: float, sep: str) -> str:
    if t < 0:
        t = 0.0
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def blocks_to_srt(blocks) -> str:
    cues = list(_iter_timed_cues(blocks))
    return "\n".join(f"{i + 1}\n{_ts(st, ',')} --> {_ts(en, ',')}\n{text}\n"
                     for i, (st, en, text) in enumerate(cues))


def blocks_to_vtt(blocks) -> str:
    cues = list(_iter_timed_cues(blocks))
    out = ["WEBVTT\n"]
    for i, (st, en, text) in enumerate(cues, 1):
        out.append(f"{i}\n{_ts(st, '.')} --> {_ts(en, '.')}\n{text}\n")
    return "\n".join(out)


def exports_from_blocks(blocks) -> dict:
    """Convenience bundle: ``{'txt','md','srt','vtt','json'}`` (json = blocks)."""
    return {
        "txt": blocks_to_txt(blocks),
        "md": blocks_to_markdown(blocks),
        "srt": blocks_to_srt(blocks),
        "vtt": blocks_to_vtt(blocks),
        "json": blocks,
    }


# ---------------------------------------------------------------------------
# Validation: raw word preservation
# ---------------------------------------------------------------------------
def validate_structure(raw: str, blocks) -> dict:
    """Verify the structural view preserves the raw word sequence.

    Ordered-list cue words are the only raw words replaced in the view (by
    sequential list markers).  Checks:
      * every raw word belongs to exactly one item raw span, in order;
      * item.text equals raw span minus consumed cue (ol) or exact raw span;
      * raw_marker equals the raw cue words; markers are sequential 1..n;
      * plain content words (layout stripped) == raw words minus consumed cues;
      * restoring raw cue words at ordered items reproduces raw words exactly.
    """
    raw_words = (raw or "").split()
    errors = []
    cursor = 0
    restored = []
    plain = []
    expected_plain = []
    consumed_positions = set()
    per_block_marker = []
    for bi, b in enumerate(blocks):
        btype = b["type"]
        marker_seq = []
        for k, it in enumerate(b["items"]):
            ws, we = int(it["word_start"]), int(it["word_end"])
            if ws != cursor:
                errors.append(f"block {bi} item {k}: span gap/overlap at word {ws} (expected {cursor})")
            span = raw_words[ws:we]
            raw_text_words = it.get("raw_text", "").split()
            if span != raw_text_words:
                errors.append(f"block {bi} item {k}: raw span != raw_text")
            cw = int(it.get("cue_words", 0) or 0)
            if btype == "ol":
                cue_words = raw_words[ws:ws + cw]
                raw_marker_words = (it.get("raw_marker") or "").split()
                if cue_words != raw_marker_words:
                    errors.append(f"block {bi} item {k}: raw_marker mismatch {cue_words} vs {raw_marker_words}")
                content_words = raw_words[ws + cw:we]
                if content_words != it["text"].split():
                    errors.append(f"block {bi} item {k}: content words mismatch")
                for pos in range(ws, ws + cw):
                    consumed_positions.add(pos)
                expected_plain.extend(content_words)
                plain.extend(it["text"].split())
                restored.extend(cue_words)
                restored.extend(content_words)
                marker_seq.append(it.get("marker"))
                if it.get("marker") != f"{k + 1}.":
                    errors.append(f"block {bi} item {k}: marker {it.get('marker')} != {k + 1}.")
            else:
                if cw:
                    errors.append(f"block {bi} item {k}: non-ol item has cue_words={cw}")
                if span != it["text"].split():
                    errors.append(f"block {bi} item {k}: item text altered raw span")
                plain.extend(span)
                expected_plain.extend(span)
                restored.extend(span)
            cursor = we
        if btype == "ol":
            per_block_marker.append(marker_seq)
    if cursor != len(raw_words):
        errors.append(f"uncovered trailing raw words: cursor={cursor}, raw={len(raw_words)}")
    expected_from_raw = [w for i, w in enumerate(raw_words) if i not in consumed_positions]
    if plain != expected_from_raw:
        errors.append("plain content word sequence != raw words minus consumed cues")
    if restored != raw_words:
        errors.append("restored sequence != raw words")
    return {
        "ok": len(errors) == 0 and restored == raw_words and plain == expected_from_raw,
        "raw_word_count": len(raw_words),
        "view_content_word_count": len(plain),
        "consumed_cue_word_count": len(consumed_positions),
        "restored_word_count": len(restored),
        "raw_words_equal_restored": restored == raw_words,
        "plain_equals_raw_minus_cues": plain == expected_from_raw,
        "spans_cover_raw_in_order": cursor == len(raw_words) and not any("span" in e for e in errors),
        "added_words": 0 if len(plain) == len(expected_from_raw) else abs(len(plain) - len(expected_from_raw)),
        "marker_sequences": per_block_marker,
        "errors": errors,
    }


def accept_llm_structure(raw: str, llm_output, fallback_blocks):
    """Optional async LLM structural pass acceptance gate (no LLM is run here).

    ``llm_output`` must be either a blocks list or ``{"blocks": [...]}`` using
    the same schema as rule blocks (word_start/word_end spans into raw words;
    ordered items may replace their own raw enumerator cue via cue_words +
    raw_marker; all other items must keep the exact raw span as item.text).
    Any missing/added/reordered/altered word, bad marker, bad span or
    unsupported block type rejects the LLM output and returns fallback blocks.
    Returns ``(blocks, audit_dict)``.
    """
    blocks = llm_output.get("blocks") if isinstance(llm_output, dict) else llm_output
    allowed = {"h1", "h2", "para", "ol", "ul"}
    if not isinstance(blocks, list) or not blocks:
        return copy.deepcopy(fallback_blocks), {"accepted": False, "source": "rule_fallback",
                                                "reason": "missing_or_empty_blocks"}
    for bi, b in enumerate(blocks):
        if (not isinstance(b, dict) or b.get("type") not in allowed
                or not isinstance(b.get("items"), list) or not b["items"]):
            return copy.deepcopy(fallback_blocks), {"accepted": False, "source": "rule_fallback",
                                                    "reason": f"bad_block_{bi}"}
    try:
        v = validate_structure(raw, blocks)
    except Exception as e:  # noqa: BLE001 - malformed schema from LLM
        return copy.deepcopy(fallback_blocks), {"accepted": False, "source": "rule_fallback",
                                                "reason": f"schema_error:{type(e).__name__}:{e}"}
    if not v["ok"]:
        return copy.deepcopy(fallback_blocks), {"accepted": False, "source": "rule_fallback",
                                                "reason": "word_preservation_failed", "validation": v}
    return copy.deepcopy(blocks), {"accepted": True, "source": "llm", "validation": v}


# ---------------------------------------------------------------------------
# Streaming structural view (incremental cached stable blocks + raw tail)
# ---------------------------------------------------------------------------
def _copy_block(b: dict) -> dict:
    nb = {k: v for k, v in b.items() if k != "items"}
    items = []
    for it in b["items"]:
        ni = dict(it)
        si = ni.get("sentence_indices")
        if isinstance(si, list):
            ni["sentence_indices"] = list(si)
        items.append(ni)
    nb["items"] = items
    return nb


def _make_sentence(idx: int, words, w0: int, w1: int, char_offsets) -> dict:
    text = " ".join(w["text"] for w in words[w0:w1])
    char_start = char_offsets[w0]
    char_end = char_offsets[w1 - 1] + len(words[w1 - 1]["text"])
    return {
        "index": idx, "text": text, "char_start": char_start, "char_end": char_end,
        "word_start": w0, "word_end": w1, "words": [w["text"] for w in words[w0:w1]],
        "n_words": w1 - w0, "start_s": words[w0].get("start_s"), "end_s": words[w1 - 1].get("end_s"),
        "complete": True, "cue": parse_cue(text), "leadin": detect_leadin(text), "gap_next_s": None,
    }


class StreamingStructuredView:
    """Incremental raw words/tokens (+ timings) -> stable blocks + raw tail.

    Strategy: classify only the *active* (not yet frozen) complete sentences;
    sentences before the dynamic pending frontier are frozen into cached blocks
    and never re-examined.  The pending frontier holds back only the trailing
    1-2 sentences whose classification could still change when more sentences
    arrive (an unconfirmed ``First, ...`` list start, the first unmarked bullet
    after a ``several things`` lead-in, or a short-title heading candidate).
    Blocks therefore only ever grow by appending items / new blocks; the raw
    tail (pending sentences + incomplete trailing words) is available separately
    and ``finalize()`` emits the complete structure (== static
    ``build_structure`` on the same words/raw) with an empty tail.

    Cost: classification per append is O(new + pending sentences); snapshot
    materialization copies the current blocks (O(#blocks) dict copies, no regex
    or sentence re-splitting of frozen text).  Open continuation state (ordered
    run expected value, bullet run, open paragraph, previous lead-in) is carried
    in a small context so long lists/paragraphs append incrementally too.

    Token mode note: the trailing open SentencePiece word is held in the tail
    until the next word starts (or ``finalize()``) so a subword piece attaching
    after terminal punctuation can never mutate a frozen sentence.  Words/text
    mode words are atomic and complete immediately.

    Snapshots: ``{raw, blocks, markdown, tail_raw, version, finalized,
    n_complete_sentences, n_stable_sentences, n_pending_sentences}``.
    """

    def __init__(self, config: StructureConfig | None = None, *, raw: str | None = None):
        self.config = config or StructureConfig()
        self._mode: str | None = None
        self._finalized = False
        self._version = 0
        self._last_snapshot = None
        # -- incremental word/sentence state --
        self._words: list[dict] = []          # closed words
        self._raw = ""
        self._char_offsets: list[int] = []
        self._cur_word: dict | None = None    # token mode: open (incomplete) word
        self._tok_i = 0
        self._sentences: list[dict] = []      # complete sentence records (global index)
        self._sent_start = 0                  # first word index of the unfinished sentence
        # -- incremental structure engine state --
        self._F = 0                           # frozen (stable) complete sentence count
        self._blocks: list[dict] = []         # frozen blocks (internal, never exposed directly)
        self._ctx = _new_ctx()
        self._stable_word_end = 0
        if raw is not None:
            self.append_text(raw)

    # -- input --------------------------------------------------------------
    def _check_open(self):
        if self._finalized:
            raise RuntimeError("append after finalize(); create a new view")

    def handle_tokens(self, tokens) -> None:
        """Low-level: append token dicts without bumping version (internal/bulk)."""
        for raw_t in tokens:
            self._add_token(_tok_to_dict(raw_t))

    def _add_token(self, t: dict) -> None:
        piece = str(t.get("piece", ""))
        ts = t.get("t_s")
        frame = t.get("frame")
        chunk = t.get("chunk")
        ti = self._tok_i
        self._tok_i += 1
        cur = self._cur_word
        if piece.startswith(_SP) or cur is None:
            if cur is not None:
                self._close_cur_word()
            text = piece.replace(_SP, " ", 1) if piece.startswith(_SP) else piece
            self._cur_word = {
                "text": text, "tok0": ti, "tok1": ti + 1,
                "start_s": float(ts) if ts is not None else None,
                "end_s": float(ts) if ts is not None else None,
                "frame0": frame, "frame1": frame, "chunk0": chunk, "chunk1": chunk,
            }
        else:
            cur["text"] += piece
            cur["tok1"] = ti + 1
            if ts is not None:
                if cur["start_s"] is None:
                    cur["start_s"] = float(ts)
                cur["end_s"] = float(ts)
            cur["frame1"] = frame
            cur["chunk1"] = chunk

    def _close_cur_word(self) -> None:
        cur = self._cur_word
        if cur is None:
            return
        self._cur_word = None
        text = cur["text"].strip()
        if not text:
            return
        cur["text"] = text
        self._append_closed_word(cur)

    def _append_closed_word(self, w: dict) -> None:
        self._words.append(w)
        self._char_offsets.append(len(self._raw) + 1 if self._raw else 0)
        self._raw = (self._raw + " " + w["text"]) if self._raw else w["text"]
        if _word_ends_sentence(w["text"]):
            self._finish_sentence(len(self._words))

    def _finish_sentence(self, w1: int) -> None:
        w0 = self._sent_start
        if w1 <= w0:
            return
        s = _make_sentence(len(self._sentences), self._words, w0, w1, self._char_offsets)
        if self._sentences:
            prev = self._sentences[-1]
            prev["gap_next_s"] = _gap(prev.get("end_s"), s.get("start_s"))
        self._sentences.append(s)
        self._sent_start = w1

    def append_tokens(self, token_events):
        """Append newly committed token events (piece, t_s/frame/chunk)."""
        self._check_open()
        toks = list(token_events or [])
        if not toks:
            return self.snapshot()
        if self._mode == "words":
            raise RuntimeError("cannot mix append_words/append_text with append_tokens")
        self._mode = "tokens"
        for t in toks:
            self._add_token(_tok_to_dict(t))
        self._version += 1
        self._advance(final=False)
        return self.snapshot()

    def append_words(self, words):
        """Append complete word dicts ``{text, start_s?, end_s?}``."""
        self._check_open()
        ws = [dict(w) for w in (words or []) if str(w.get("text", "")).strip()]
        if not ws:
            return self.snapshot()
        if self._mode == "tokens":
            raise RuntimeError("cannot mix append_tokens with append_words")
        self._mode = "words"
        for w in ws:
            w["text"] = str(w["text"]).strip()
            self._append_closed_word(w)
        self._version += 1
        self._advance(final=False)
        return self.snapshot()

    def append_text(self, delta: str, word_times=None):
        """Append raw text delta (VAD commit chunk / synthetic); timings optional."""
        self._check_open()
        if not delta or not delta.strip():
            return self.snapshot()
        if self._mode == "tokens":
            raise RuntimeError("cannot mix append_tokens with append_text")
        self._mode = "words"
        for w in words_from_text(delta, word_times):
            self._append_closed_word(w)
        self._version += 1
        self._advance(final=False)
        return self.snapshot()

    def finalize(self):
        """Close the utterance: emit all remaining sentences, clear the tail (idempotent)."""
        if not self._finalized:
            if self._mode == "tokens" and self._cur_word is not None:
                self._close_cur_word()
            if self._sent_start < len(self._words):
                s = _make_sentence(len(self._sentences), self._words, self._sent_start,
                                   len(self._words), self._char_offsets)
                if self._sentences:
                    prev = self._sentences[-1]
                    prev["gap_next_s"] = _gap(prev.get("end_s"), s.get("start_s"))
                self._sentences.append(s)
                self._sent_start = len(self._words)
            self._finalized = True
            self._advance(final=True)
            self._version += 1
            self._last_snapshot = self.snapshot()
        return self._last_snapshot

    # -- incremental engine ---------------------------------------------------
    def _advance(self, final: bool) -> None:
        active = self._sentences[self._F:]
        if not active:
            return
        cfg = self.config
        ctx = self._ctx
        work_ctx = dict(ctx)
        maps, _diag, counters = _classify_active(active, cfg, work_ctx)
        if final:
            frontier = len(active)
        else:
            frontier = _earliest_pending_active(active, cfg, maps, ctx.get("prev_leadin"))
        if frontier <= 0:
            return
        prev_gap = None
        if self._F > 0:
            prev_gap = _gap(ctx.get("prev_end_s"), active[0].get("start_s"))
        blocks = self._blocks
        _build_into(active, frontier, cfg, maps, blocks, ctx, prev_gap)
        last_local = frontier - 1
        last_s = active[last_local]
        new_ctx = dict(ctx)
        new_ctx["next_ol_run"] = counters["ol"]
        new_ctx["next_bullet_run"] = counters["bullet"]
        new_ctx["next_unmarked_run"] = counters["unmarked"]
        new_ctx["prev_leadin"] = last_s["leadin"]
        new_ctx["prev_end_s"] = last_s.get("end_s")
        lead = last_s["leadin"]
        kind = lead.get("kind") if lead else None
        new_ctx["prev_leadin_open"] = bool(
            kind in ("several", "following")
            and last_local not in maps["ol"] and last_local not in maps["ul"])
        if blocks and blocks[-1]["type"] == "ol":
            e = maps["ol"].get(last_local)
            if e is not None and not e["closes"]:
                new_ctx["open_ol"] = {"run": e["run"], "expected": e["expected_after"],
                                      "n_items": e["item"] + 1, "block_idx": len(blocks) - 1}
            else:
                new_ctx["open_ol"] = None
        else:
            new_ctx["open_ol"] = None
        if blocks and blocks[-1]["type"] == "ul":
            u = maps["ul"].get(last_local)
            if u is not None:
                new_ctx["open_ul"] = {"run": u["run"], "source": u["source"],
                                      "n_items": u["item"] + 1, "block_idx": len(blocks) - 1}
            else:
                new_ctx["open_ul"] = None
        else:
            new_ctx["open_ul"] = None
        new_ctx["open_para"] = (len(blocks) - 1) if (blocks and blocks[-1]["type"] == "para") else None
        self._F += frontier
        self._ctx = new_ctx
        self._stable_word_end = last_s["word_end"]

    # -- state --------------------------------------------------------------
    def _cur_word_view(self):
        cur = self._cur_word
        if cur is None:
            return None
        text = cur["text"].strip()
        if not text:
            return None
        d = dict(cur)
        d["text"] = text
        return d

    # -- state --------------------------------------------------------------
    @property
    def version(self) -> int:
        """Monotonic version counter (bumped on every non-empty append and finalize)."""
        return self._version

    def _all_words(self) -> list[dict]:
        cur = self._cur_word_view()
        if cur is not None:
            return self._words + [cur]
        return list(self._words)

    def _raw_text(self) -> str:
        cur = self._cur_word_view()
        if cur is not None:
            return (self._raw + " " + cur["text"]) if self._raw else cur["text"]
        return self._raw

    def _tail_raw(self) -> str:
        if self._finalized:
            return ""
        words = self._all_words()
        return " ".join(w["text"] for w in words[self._stable_word_end:])

    def snapshot(self) -> dict:
        blocks = [_copy_block(b) for b in self._blocks]
        n_comp = len(self._sentences)
        return {
            "raw": self._raw_text(),
            "blocks": blocks,
            "markdown": blocks_to_markdown(blocks),
            "tail_raw": self._tail_raw(),
            "version": self._version,
            "finalized": self._finalized,
            "n_complete_sentences": n_comp,
            "n_stable_sentences": self._F,
            "n_pending_sentences": max(0, n_comp - self._F),
        }


__all__ = [
    "StructureConfig", "CueInfo", "StreamingStructuredView",
    "sentence_spans", "split_sentences", "group_token_words", "words_from_text",
    "parse_cue", "detect_leadin", "prepare_sentences",
    "build_structure", "structure_from_tokens", "structure_with_diagnostics",
    "stable_signature", "is_stable_prefix",
    "item_view_line", "blocks_to_markdown", "blocks_to_txt", "blocks_to_json",
    "blocks_to_srt", "blocks_to_vtt", "exports_from_blocks",
    "validate_structure", "accept_llm_structure",
]
