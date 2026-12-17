"""Core cue parsing + word/sentence preparation for structural view (TEMP)."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = Path(r'C:\Users\Keshav suthar\Desktop\frost-asr')
for _p in (str(_HERE), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from frost_format import sentence_spans  # noqa: E402

_SP = '\u2581'
LEAD_Q = "\"'“”‘([{"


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
    lookahead_sentences: int = 2   # streaming holdback complete sentences
    min_cue_list_items: int = 2


# ---------------------------------------------------------------------------
# Token grouping (SentencePiece pieces -> words with token timestamps)
# ---------------------------------------------------------------------------
def group_token_words(tokens):
    """Group token dicts {piece,t_s[,frame,chunk]} into words.

    A piece starting with '▁' opens a new word; subword/punctuation/apostrophe
    pieces attach to the current word.  word.start_s = first token t_s,
    word.end_s = last token t_s (frame end time).
    """
    words = []
    cur = None
    for ti, tok in enumerate(tokens):
        piece = tok.get('piece', '')
        ts = tok.get('t_s')
        if piece.startswith(_SP) or cur is None:
            if cur is not None:
                words.append(cur)
            text = piece.replace(_SP, ' ', 1) if piece.startswith(_SP) else piece
            cur = {'text': text, 'tok0': ti, 'tok1': ti + 1,
                   'start_s': float(ts) if ts is not None else None,
                   'end_s': float(ts) if ts is not None else None,
                   'frame0': tok.get('frame'), 'frame1': tok.get('frame'),
                   'chunk0': tok.get('chunk'), 'chunk1': tok.get('chunk')}
        else:
            cur['text'] += piece
            cur['tok1'] = ti + 1
            if ts is not None:
                if cur['start_s'] is None:
                    cur['start_s'] = float(ts)
                cur['end_s'] = float(ts)
            cur['frame1'] = tok.get('frame')
            cur['chunk1'] = tok.get('chunk')
    if cur is not None:
        words.append(cur)
    out = []
    for w in words:
        text = w['text'].strip()
        if text:
            w['text'] = text
            out.append(w)
    return out


# ---------------------------------------------------------------------------
# Word timings from plain text (for synthetic/simple callers)
# ---------------------------------------------------------------------------
def words_from_text(raw: str, word_times=None, default_start: float = 0.0,
                    default_step: float = 0.3):
    """Create word dicts from raw text and optional [[start,end],...] or
    [{'start_s','end_s'},...] timings; missing timings are evenly spaced."""
    toks = [t for t in (raw or '').split() if t]
    out = []
    t = default_start
    for i, text in enumerate(toks):
        st = en = None
        if word_times is not None and i < len(word_times):
            wt = word_times[i]
            if isinstance(wt, dict):
                st = wt.get('start_s', wt.get('t_s'))
                en = wt.get('end_s', st)
            elif isinstance(wt, (list, tuple)) and len(wt) >= 2:
                st, en = wt[0], wt[1]
            elif isinstance(wt, (int, float)):
                st = wt
                en = wt + 0.2
        out.append({'text': text, 'start_s': float(st) if st is not None else None,
                    'end_s': float(en) if en is not None else None})
    return out


# ---------------------------------------------------------------------------
# Cue parsing
# ---------------------------------------------------------------------------
_ORD_WORD_VALUE = {
    'first': 1, 'firstly': 1, 'second': 2, 'secondly': 2, 'third': 3, 'thirdly': 3,
    'fourth': 4, 'fourthly': 4, 'fifth': 5, 'fifthly': 5, 'sixth': 6, 'sixthly': 6,
    'seventh': 7, 'seventhly': 7, 'eighth': 8, 'eighthly': 8, 'ninth': 9,
    'ninthly': 9, 'tenth': 10, 'tenthly': 10,
}
_NUM_WORD = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
             'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
_ORD_PHRASES = [
    ('first and foremost', 1), ('first of all', 1), ('first off', 1),
    ('to begin with', 1), ('to start with', 1), ('to start', 1), ('to begin', 1),
    ('second of all', 2), ('third of all', 3),
    ('firstly', 1), ('first', 1), ('secondly', 2), ('second', 2), ('thirdly', 3),
    ('third', 3), ('fourthly', 4), ('fourth', 4), ('fifthly', 5), ('fifth', 5),
    ('sixthly', 6), ('sixth', 6), ('seventhly', 7), ('seventh', 7),
    ('eighthly', 8), ('eighth', 8), ('ninthly', 9), ('ninth', 9),
    ('tenthly', 10), ('tenth', 10),
]
_ORD_PHRASES.sort(key=lambda x: -len(x[0]))
_ORD_ALT = '|'.join(re.escape(p) for p, _ in _ORD_PHRASES)
_ORD_VALUE = {p: v for p, v in _ORD_PHRASES}
_LEAD = r"[\"'“”‘(\[]*"
_NUM_ALT = r'(?:one|two|three|four|five|six|seven|eight|nine|ten|1|2|3|4|5|6|7|8|9|10)'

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
_COUNT_NUM = r'(?:two|three|four|five|six|seven|eight|nine|ten|\d+)'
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
    subtype: str = ''                 # first/ordinal/next/close/number/bare/bullet/head_explicit/head_label/topic
    value: int | None = None
    closes: bool = False
    needs_leadin: bool = False
    marker_raw: str = ''              # raw prefix replaced for ol items
    cue_words: int = 0
    content: str = ''                 # sentence after consumed cue prefix
    heading_level: str = ''


def _strip_lead(s: str) -> str:
    return s.lstrip(LEAD_Q)


def _lead_len(s: str) -> int:
    return len(s) - len(_strip_lead(s))


def parse_cue(sentence: str) -> CueInfo:
    """Parse block-start cue at the beginning of one raw sentence."""
    s = (sentence or '').strip()
    if not s:
        return CueInfo()
    # headings first (explicit / label / topic)
    m = _HEAD_LABEL_RE.match(s)
    if m:
        label = m.group('marker').lower()
        lvl = 'h1' if label in ('title', 'heading') else 'h2'
        return CueInfo(block=lvl, subtype='head_label', heading_level=lvl)
    m = _HEAD_EXPLICIT_RE.match(s)
    if m:
        return CueInfo(block='h2', subtype='head_explicit', heading_level='h2')
    m = _TOPIC_RE.match(s)
    if m:
        return CueInfo(block='h2', subtype='topic', heading_level='h2')
    # bullets (item text kept intact; marker added)
    m = _BULLET_COMMA_RE.match(s)
    if m:
        return CueInfo(block='ul', subtype='bullet', marker_raw='', cue_words=0)
    m = _BULLET_ANOTHER_RE.match(s)
    if m:
        return CueInfo(block='ul', subtype='bullet', marker_raw='', cue_words=0)
    # ordered list cues with comma/colon/semicolon delimiter
    for rx, subtype, needs_leadin, closes in (
            (_OL_NUMBERED_RE, 'numbered', False, False),
            (_OL_ORD_RE, 'ordinal', False, False),
            (_OL_CLOSE_RE, 'close', False, True),
            (_OL_GENERIC_RE, 'generic', False, False),
            (_OL_BARE_RE, 'bare', True, False)):
        m = rx.match(s)
        if not m:
            continue
        marker_raw = s[:m.end()]
        content = s[m.end():].strip()
        if not content:
            continue
        val = None
        if subtype == 'ordinal':
            val = _ORD_VALUE.get(re.sub(r'\s+', ' ', m.group('marker').lower()))
        elif subtype in ('numbered', 'bare'):
            v = m.group('val').lower()
            val = int(v) if v.isdigit() else _NUM_WORD.get(v)
        cue_words = len(marker_raw.split())
        return CueInfo(block='ol', subtype=subtype, value=val, closes=closes,
                       needs_leadin=needs_leadin, marker_raw=marker_raw,
                       cue_words=cue_words, content=content)
    return CueInfo()


def detect_leadin(sentence: str) -> dict | None:
    """Detect list lead-in / count announcement in one sentence."""
    s = _strip_lead((sentence or '').strip())
    if not s:
        return None
    low = s.lower()
    # explicit counted lead-in: N <list noun>
    m = _LEADIN_COUNT_NUM_RE.search(low)
    if m:
        before = low[:m.start()]
        count = int(m.group('num')) if m.group('num').isdigit() else _NUM_WORD.get(m.group('num'))
        if (_LEADIN_VERB_RE.search(before) or m.start() <= 12
                or _LEADIN_COUNT_PREFIX_RE.match(low)):
            return {'kind': 'counted', 'count': count, 'raw': m.group(0)}
    if _LEADIN_SEVERAL_RE.match(low):
        return {'kind': 'several', 'count': None, 'raw': _LEADIN_SEVERAL_RE.match(low).group(0)}
    if _LEADIN_FOLLOW_RE.match(low):
        return {'kind': 'following', 'count': None, 'raw': _LEADIN_FOLLOW_RE.match(low).group(0)}
    return None


# ---------------------------------------------------------------------------
# Sentence preparation
# ---------------------------------------------------------------------------
_TERMINAL_RE = re.compile(r'[.!?]["\')\]}”’]*$')


def _word_offsets(raw: str, words):
    offs = []
    pos = 0
    for w in words:
        text = w.get('text', '')
        idx = raw.find(text, pos)
        if idx < 0:
            m = re.search(r'\S+', raw[pos:])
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

    Returns dict(raw, words, sentences) where each sentence has text,
    word_start/word_end (global word indices), start_s/end_s, complete flag,
    cue info, leadin info and timing gap to next sentence.
    Complete sentence = ends with [.!?] (abbrev/decimal guarded by
    sentence_spans); unpunctuated trailing fragment is incomplete unless final.
    """
    cfg = config or StructureConfig()
    raw = raw if raw is not None else ' '.join(w.get('text', '') for w in words)
    raw = raw.strip()
    offs = _word_offsets(raw, words) if raw else []
    rec = {'raw': raw, 'words': words, 'sentences': [], 'punct_only_tail': None}
    if not raw or not words or offs is None:
        return rec
    spans = sentence_spans(raw)
    sents = []
    for si, (a, b) in enumerate(spans):
        text = raw[a:b]
        idxs = [i for i, (s, e) in enumerate(offs) if s >= a and e <= b]
        if not idxs:
            continue
        i0, i1 = idxs[0], idxs[-1]
        complete = bool(_TERMINAL_RE.search(text)) or bool(final)
        st = words[i0].get('start_s')
        en = words[i1].get('end_s')
        cue = parse_cue(text)
        lead = detect_leadin(text)
        sents.append({
            'index': len(sents), 'text': text, 'char_start': a, 'char_end': b,
            'word_start': i0, 'word_end': i1 + 1, 'words': [words[j]['text'] for j in range(i0, i1 + 1)],
            'n_words': i1 + 1 - i0, 'start_s': st, 'end_s': en,
            'complete': complete, 'cue': cue, 'leadin': lead, 'gap_next_s': None,
        })
    for k in range(len(sents) - 1):
        a = sents[k].get('end_s'); b = sents[k + 1].get('start_s')
        if a is not None and b is not None:
            sents[k]['gap_next_s'] = round(float(b) - float(a), 4)
    rec['sentences'] = sents
    return rec
