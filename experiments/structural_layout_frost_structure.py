"""Structural view prototype: rule blocks + validation + exports (TEMP)."""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from structure_core import (StructureConfig, CueInfo, group_token_words, words_from_text,
                            prepare_sentences, parse_cue, detect_leadin, _strip_lead)

_PRONOUN_STARTS = {
    'this', 'that', 'these', 'those', 'it', "it's", 'its', 'i', "i'm", 'you', "you're",
    'we', "we're", 'they', "they're", 'he', "he's", 'she', "she's", 'there', "there's",
    'here', "here's", 'what', "what's", 'how', 'why', 'when', 'where', 'who', 'which',
    'hello', 'hi', 'okay', 'ok', 'well', 'yes', 'no', 'but', 'and', 'so', 'also', 'then',
    'now', 'just', 'very', 'good', 'right', 'sure', 'thanks', 'thank', 'listen', 'look',
    'wait', 'sorry', 'please', 'actually', 'basically', 'still', 'however', 'finally',
}
_UNMARKED_STOP_STARTS = {
    'but', 'so', 'however', 'therefore', 'thus', 'overall', 'then', 'now', 'finally',
    'lastly', 'for', 'you', 'i', "i'm", 'well', 'okay', 'alright', 'meanwhile', 'instead',
    'still', 'yet', 'actually', 'basically', 'which', 'that', "that's", 'this', 'these',
    'in', 'on', 'after', 'before', 'when', 'if', 'although', 'though', 'because',
}

_FINITE_WORDS = {
    'is', 'are', 'was', 'were', 'be', 'been', 'being', 'am', 'has', 'have', 'had',
    'do', 'does', 'did', 'will', 'would', 'can', 'could', 'should', 'may', 'might',
    'must', 'shall', "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't",
    "didn't", "won't", "can't", "couldn't", "shouldn't", "wouldn't", "it's", "that's",
    'takes', 'makes', 'gives', 'means', 'includes', 'works', 'helps', 'depends',
    'comes', 'goes', 'looks', 'seems', 'shows', 'covers', 'contains', 'needs',
    'runs', 'costs', 'saves', 'reduces', 'allows', 'lets', 'supports', 'offers',
}
_TERMINAL_Q_RE = re.compile(r'[!?]["\')\]}”’]*$')
_TERMINAL_RE = re.compile(r'[.!?]["\')\]}”’]*$')


def _first_word_low(text: str) -> str:
    x = _strip_lead(text).strip()
    if not x:
        return ''
    return re.sub(r"^[^\w']+|[^\w']+$", '', x.split()[0].lower())


def _terminator(text: str) -> str:
    t = text.rstrip()
    k = len(t) - 1
    while k >= 0 and t[k] in "\"')]}”’":
        k -= 1
    return t[k] if k >= 0 else ''


def _unmarked_qualifies(sk: dict, cfg: StructureConfig) -> bool:
    if sk['cue'].block is not None or sk['leadin'] is not None:
        return False
    if not (2 <= sk['n_words'] <= cfg.unmarked_item_max_words):
        return False
    if _TERMINAL_Q_RE.search(sk['text']):
        return False
    if _first_word_low(sk['text']) in _UNMARKED_STOP_STARTS:
        return False
    return True


def _ol_can_start(sents, i: int) -> bool:
    s = sents[i]; c = s['cue']
    if c.block != 'ol' or c.closes or c.subtype == 'generic':
        return False
    if c.needs_leadin:
        prev_lead = sents[i - 1]['leadin'] if i > 0 else None
        return bool(prev_lead and prev_lead.get('kind') == 'counted' and c.value == 1)
    return c.value == 1


def _short_title_shape(s: dict, cfg: StructureConfig) -> bool:
    words = s['text'].split()
    if not (2 <= len(words) <= cfg.short_heading_max_words):
        return False
    if _TERMINAL_Q_RE.search(s['text']):
        return False
    if _first_word_low(s['text']) in _PRONOUN_STARTS:
        return False
    if s['cue'].block is not None:
        return False
    low_words = [re.sub(r"^[^\w']+|[^\w']+$", '', w.lower()) for w in words]
    if any(w in _FINITE_WORDS for w in low_words):
        return False
    return True


def _earliest_pending(sents, cfg: StructureConfig, ol_map, ul_map, heading_map) -> int:
    """Earliest complete-sentence index whose final block classification could
    still change when more sentences arrive.  Sentences before this index are
    safe to emit as a monotonic stable prefix.

    Pending cases (at most the trailing 1-2 sentences):
      * ordered-list start cue at the last sentence (needs a second item);
      * first unmarked "several things" item right after its lead-in at the
        last sentence (needs a second item to confirm the bullet run);
      * a short-title candidate with no next sentence yet, or whose next
        sentence is itself a still-unconfirmed ordered-list start (which, if
        confirmed, would provide the structural support for the heading).
    Plain sentences, confirmed lists, explicit bullets/headings and topic
    cues are definitive immediately.
    """
    n = len(sents)
    if n == 0:
        return 0
    last = n - 1
    pending = n
    # 1. pending ordered-list first item at the end
    if last not in ol_map and _ol_can_start(sents, last):
        pending = min(pending, last)
    # 2. pending first unmarked bullet item after several/following lead-in
    if (cfg.enable_bullets and cfg.enable_unmarked_bullets and last >= 1
            and last not in ul_map and last not in ol_map and last not in heading_map):
        lead = sents[last - 1]['leadin']
        if (lead and lead.get('kind') in ('several', 'following')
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
                pending = min(pending, i)  # next sentence may be a structural cue after a pause
                continue
            gap = s.get('gap_next_s')
            if gap is None or gap < cfg.pause_threshold_s:
                continue  # no pause evidence -> definitively paragraph
            nxt = sents[i + 1]
            support = ((i + 1) in ol_map or (i + 1) in ul_map
                       or nxt['cue'].block in ('h1', 'h2')
                       or (nxt['leadin'] is not None and nxt['leadin'].get('kind') in ('counted', 'several', 'following')))
            if support:
                continue  # classified as heading in heading_map (or rejected earlier)
            if i + 1 == last and _ol_can_start(sents, last):
                pending = min(pending, i)  # next sentence's list status is still pending
    return pending


# ---------------------------------------------------------------------------
# Sentence classification (ordered lists, bullets, headings)
# ---------------------------------------------------------------------------
def _classify(sents, cfg: StructureConfig):
    n = len(sents)
    ol_map, ul_map, heading_map = {}, {}, {}
    diag = {'rejected_ol_candidates': [], 'bullet_runs': 0, 'unmarked_runs': 0,
            'short_titles': [], 'ordered_runs': 0}
    # 1. ordered lists (confirmed >= 2 items, sequence breaks end list)
    if cfg.enable_lists:
        i = 0; run_id = 0
        while i < n:
            s = sents[i]; c = s['cue']
            if c.block != 'ol':
                i += 1; continue
            prev_lead = sents[i - 1]['leadin'] if i > 0 else None
            can_start = False
            if c.closes or c.subtype == 'generic':
                can_start = False
            elif c.needs_leadin:
                can_start = bool(prev_lead and prev_lead.get('kind') == 'counted' and c.value == 1)
            else:
                can_start = (c.value == 1)
            if not can_start:
                i += 1; continue
            items = [i]; k = i + 1; expected = 2; closed = False
            while k < n:
                ck = sents[k]['cue']
                if ck.block != 'ol':
                    break
                if ck.closes:
                    items.append(k); k += 1; closed = True; break
                if ck.subtype == 'generic':
                    items.append(k); k += 1; expected += 1; continue
                if ck.value == expected:
                    items.append(k); k += 1; expected += 1; continue
                break
            if len(items) >= max(2, cfg.min_cue_list_items):
                for idx, si in enumerate(items):
                    ci = sents[si]['cue']
                    ol_map[si] = {'run': run_id, 'item': idx, 'marker': f'{idx + 1}.',
                                  'raw_marker': ci.marker_raw, 'cue_words': ci.cue_words,
                                  'content': ci.content, 'closes': ci.closes}
                run_id += 1; diag['ordered_runs'] += 1
                i = k; continue
            diag['rejected_ol_candidates'].append({'index': i, 'text': s['text'],
                                                   'reason': 'no valid second item'})
            i += 1
    # 2. explicit bullet cues (single or consecutive; full sentence kept as item text)
    if cfg.enable_bullets:
        i = 0; run_id = 0
        while i < n:
            if i in ol_map or sents[i]['cue'].block != 'ul':
                i += 1; continue
            items = [i]; k = i + 1
            while k < n and k not in ol_map and sents[k]['cue'].block == 'ul':
                items.append(k); k += 1
            for idx, si in enumerate(items):
                ul_map[si] = {'run': 1000 + run_id, 'item': idx, 'marker': '-',
                              'source': 'bullet'}
            run_id += 1; diag['bullet_runs'] += 1
            i = k
    # 3. unmarked items after an explicit "several/following things" lead-in
    if cfg.enable_bullets and cfg.enable_unmarked_bullets:
        i = 0; run_id = 0
        while i < n:
            if i in ol_map or i in ul_map:
                i += 1; continue
            lead = sents[i]['leadin']
            if not lead or lead.get('kind') not in ('several', 'following'):
                i += 1; continue
            items = []; k = i + 1
            while k < n and k not in ol_map and k not in ul_map:
                if not _unmarked_qualifies(sents[k], cfg):
                    break
                items.append(k); k += 1
            if len(items) >= 2:
                for idx, si in enumerate(items):
                    ul_map[si] = {'run': 2000 + run_id, 'item': idx, 'marker': '-',
                                  'source': 'unmarked'}
                run_id += 1; diag['unmarked_runs'] += 1
                i = k; continue
            i += 1
    # 4. headings: explicit/label/topic cues
    if cfg.enable_headings:
        for si, s in enumerate(sents):
            if si in ol_map or si in ul_map:
                continue
            c = s['cue']
            if c.block in ('h1', 'h2'):
                heading_map[si] = {'level': c.block, 'subtype': c.subtype}
        # 5. conservative short standalone title candidate:
        #    2..8 words, not pronoun/question/discourse, before pause (if timing),
        #    and followed by a structural cue / lead-in (otherwise paragraph).
        for si, s in enumerate(sents):
            if si in heading_map or si in ol_map or si in ul_map:
                continue
            nxt = sents[si + 1] if si + 1 < n else None
            if nxt is None:
                continue
            words = s['text'].split()
            if not (2 <= len(words) <= cfg.short_heading_max_words):
                continue
            if _TERMINAL_Q_RE.search(s['text']):
                continue
            if _first_word_low(s['text']) in _PRONOUN_STARTS:
                continue
            if s['cue'].block is not None:
                continue
            support = ((si + 1) in ol_map or (si + 1) in ul_map
                       or nxt['cue'].block in ('h1', 'h2')
                       or (nxt['leadin'] is not None and nxt['leadin'].get('kind') in ('counted', 'several', 'following')))
            if not support:
                continue
            gap = s.get('gap_next_s')
            if gap is None or gap < cfg.pause_threshold_s:
                # auto short-title headings require a real pause after them;
                # without timing evidence default to paragraph (no over-formatting).
                continue
            low_words = [re.sub(r"^[^\w']+|[^\w']+$", '', w.lower()) for w in words]
            if any(w in _FINITE_WORDS for w in low_words):
                continue  # clause-like sentence, not a title
            heading_map[si] = {'level': 'h2', 'subtype': 'short_title'}
            diag['short_titles'].append({'index': si, 'text': s['text'], 'gap_next_s': gap})
    return ol_map, ul_map, heading_map, diag


# ---------------------------------------------------------------------------
# Block construction
# ---------------------------------------------------------------------------
def _base_item(s, si, *, marker=None, raw_marker=None, cue_words=0, text=None):
    return {
        'id': f's{si}', 'text': text if text is not None else s['text'],
        'raw_text': s['text'], 'marker': marker, 'raw_marker': raw_marker,
        'cue_words': cue_words, 'sentence_indices': [si],
        'word_start': s['word_start'], 'word_end': s['word_end'],
        'char_start': s['char_start'], 'char_end': s['char_end'],
        'start_s': s.get('start_s'), 'end_s': s.get('end_s'),
    }


def _make_block(btype, items):
    return {
        'type': btype, 'items': items,
        'word_start': items[0]['word_start'], 'word_end': items[-1]['word_end'],
        'start_s': items[0].get('start_s'), 'end_s': items[-1].get('end_s'),
        'n_words': sum(len(it['text'].split()) for it in items),
        'n_raw_words': sum(it['word_end'] - it['word_start'] for it in items),
    }


def _blocks_from_classified(sents, cfg, ol_map, ul_map, heading_map):
    n = len(sents)
    blocks = []
    open_items = None
    open_words = 0

    def flush():
        nonlocal open_items, open_words
        if open_items:
            blocks.append(_make_block('para', open_items))
        open_items = None; open_words = 0

    i = 0
    while i < n:
        s = sents[i]
        # heading
        if i in heading_map:
            flush()
            h = heading_map[i]
            it = _base_item(s, i, marker=('#' if h['level'] == 'h1' else '##'))
            it['heading_subtype'] = h['subtype']
            blocks.append(_make_block(h['level'], [it]))
            i += 1; continue
        # ordered list run
        if i in ol_map:
            if ol_map[i]['item'] != 0:
                # should not happen (run start handled earlier); fall back safety
                i += 1; continue
            flush()
            items = []; k = i
            while k < n and k in ol_map:
                m = ol_map[k]
                it = _base_item(sents[k], k, marker=m['marker'], raw_marker=m['raw_marker'],
                                cue_words=m['cue_words'], text=m['content'])
                it['list_raw_cue'] = m['raw_marker']
                items.append(it); k += 1
            blocks.append(_make_block('ol', items))
            i = k; continue
        # bullet run
        if i in ul_map:
            if ul_map[i]['item'] != 0:
                i += 1; continue
            flush()
            items = []; k = i
            while k < n and k in ul_map:
                m = ul_map[k]
                it = _base_item(sents[k], k, marker='-')
                it['bullet_source'] = m.get('source', 'bullet')
                items.append(it); k += 1
            blocks.append(_make_block('ul', items))
            i = k; continue
        # plain paragraph sentence
        cur_words = s['n_words']
        if open_items is not None:
            gap = sents[i - 1].get('gap_next_s') if i > 0 else None
            brk = False
            if gap is not None and gap > cfg.pause_threshold_s:
                brk = True
            if len(open_items) >= cfg.max_sentences_per_para:
                brk = True
            if open_items and open_words + cur_words > cfg.max_words_per_para:
                brk = True
            if brk:
                flush()
        if open_items is None:
            open_items = []; open_words = 0
        open_items.append(_base_item(s, i)); open_words += cur_words
        i += 1
    flush()
    return blocks


def build_structure(raw: str, *, words=None, word_times=None, config: StructureConfig | None = None):
    """Static raw text (+ optional word/token timing) -> blocks list."""
    cfg = config or StructureConfig()
    if words is None:
        words = words_from_text(raw, word_times)
    rec = prepare_sentences(words, raw, final=True, config=cfg)
    sents = rec['sentences']
    ol_map, ul_map, heading_map, diag = _classify(sents, cfg)
    return _blocks_from_classified(sents, cfg, ol_map, ul_map, heading_map)


def structure_from_tokens(tokens, config: StructureConfig | None = None, raw: str | None = None):
    words = group_token_words(tokens)
    if raw is None:
        raw = ' '.join(w['text'] for w in words)
    return build_structure(raw, words=words, config=config)


def structure_with_diagnostics(raw: str, *, words=None, word_times=None, config=None):
    cfg = config or StructureConfig()
    if words is None:
        words = words_from_text(raw, word_times)
    rec = prepare_sentences(words, raw, final=True, config=cfg)
    sents = rec['sentences']
    ol_map, ul_map, heading_map, diag = _classify(sents, cfg)
    blocks = _blocks_from_classified(sents, cfg, ol_map, ul_map, heading_map)
    return blocks, {'diagnostics': diag, 'sentences': sents,
                    'cue_sentences': [{'index': s['index'], 'cue': s['cue'].__dict__} for s in sents if s['cue'].block],
                    'leadin_sentences': [{'index': s['index'], 'leadin': s['leadin']} for s in sents if s['leadin']]}


# ---------------------------------------------------------------------------
# Stable prefix helpers (streaming)
# ---------------------------------------------------------------------------
def _item_sig(bi, b, it):
    return (bi, b['type'], it.get('id'), it.get('marker'), it.get('raw_marker'),
            it.get('cue_words'), it.get('text'), it.get('raw_text'),
            it.get('word_start'), it.get('word_end'))


def stable_signature(blocks):
    sig = []
    for bi, b in enumerate(blocks):
        for it in b['items']:
            sig.append(_item_sig(bi, b, it))
    return sig


def is_stable_prefix(prev_blocks, cur_blocks) -> bool:
    """True if every previous block/item is unchanged at the same index/order;
    blocks may grow by appending items or new blocks."""
    a = stable_signature(prev_blocks); b = stable_signature(cur_blocks)
    return len(b) >= len(a) and b[:len(a)] == a


def _filter_blocks_frontier(blocks, frontier_sentence: int):
    """Keep only items with sentence index < frontier; recompute block aggregates."""
    out = []
    for b in blocks:
        keep = [it for it in b['items'] if it['sentence_indices'][0] < frontier_sentence]
        if keep:
            nb = _make_block(b['type'], keep)
            if b['type'] in ('h1', 'h2'):
                nb['items'][0]['heading_subtype'] = b['items'][0].get('heading_subtype', '')
            out.append(nb)
    return out


# ---------------------------------------------------------------------------
# Markdown / txt / JSON / SRT / VTT exports
# ---------------------------------------------------------------------------
def item_view_line(btype: str, it: dict, index: int = 0) -> str:
    if btype == 'h1':
        return '# ' + it['text']
    if btype == 'h2':
        return '## ' + it['text']
    if btype == 'ol':
        return f"{it.get('marker') or (str(index + 1) + '.')} {it['text']}"
    if btype == 'ul':
        return '- ' + it['text']
    return it['text']


def blocks_to_markdown(blocks) -> str:
    lines = []
    for b in blocks:
        if b['type'] == 'para':
            lines.append(' '.join(it['text'] for it in b['items']))
        else:
            for k, it in enumerate(b['items']):
                lines.append(item_view_line(b['type'], it, k))
        lines.append('')
    return '\n'.join(lines).strip()


def blocks_to_txt(blocks) -> str:
    lines = []
    for b in blocks:
        if b['type'] == 'para':
            lines.append(' '.join(it['text'] for it in b['items']))
        elif b['type'] in ('h1', 'h2'):
            lines.append(b['items'][0]['text'])
        elif b['type'] == 'ol':
            for k, it in enumerate(b['items']):
                lines.append(f"{it.get('marker') or (str(k + 1) + '.')} {it['text']}")
        elif b['type'] == 'ul':
            for it in b['items']:
                lines.append('- ' + it['text'])
        lines.append('')
    return '\n'.join(lines).strip()


def blocks_to_json(blocks):
    return blocks


def _iter_timed_cues(blocks):
    for b in blocks:
        for k, it in enumerate(b['items']):
            st, en = it.get('start_s'), it.get('end_s')
            if st is None or en is None:
                continue
            en = max(float(en), float(st) + 0.2)
            text = item_view_line(b['type'], it, k)
            yield float(st), float(en), text


def _ts(t: float, sep: str) -> str:
    if t < 0:
        t = 0.0
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000); m, ms = divmod(ms, 60_000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def blocks_to_srt(blocks) -> str:
    cues = list(_iter_timed_cues(blocks))
    return '\n'.join(f"{i + 1}\n{_ts(st, ',')} --> {_ts(en, ',')}\n{text}\n"
                     for i, (st, en, text) in enumerate(cues))


def blocks_to_vtt(blocks) -> str:
    cues = list(_iter_timed_cues(blocks))
    out = ['WEBVTT\n']
    for i, (st, en, text) in enumerate(cues, 1):
        out.append(f"{i}\n{_ts(st, '.')} --> {_ts(en, '.')}\n{text}\n")
    return '\n'.join(out)


# ---------------------------------------------------------------------------
# Validation: raw word preservation
# ---------------------------------------------------------------------------
def validate_structure(raw: str, blocks) -> dict:
    """Verify structural view preserves the raw word sequence.

    Ordered-list cue words are the only raw words replaced in the view (by
    sequential list markers).  Checks:
      * every raw word belongs to exactly one item raw span, in order;
      * item.text equals raw span minus consumed cue (ol) or exact raw span;
      * raw_marker equals the raw cue words; markers are sequential 1..n;
      * plain content words (layout stripped) == raw words minus consumed cues;
      * restoring raw cue words at ordered items reproduces raw words exactly.
    Extra words are impossible unless item.text mismatches its span/content.
    """
    raw_words = (raw or '').split()
    errors = []
    cursor = 0
    restored = []
    plain = []
    expected_plain = []
    consumed_positions = set()
    per_block_marker = []
    for bi, b in enumerate(blocks):
        btype = b['type']
        marker_seq = []
        for k, it in enumerate(b['items']):
            ws, we = int(it['word_start']), int(it['word_end'])
            if ws != cursor:
                errors.append(f'block {bi} item {k}: span gap/overlap at word {ws} (expected {cursor})')
            span = raw_words[ws:we]
            raw_text_words = it.get('raw_text', '').split()
            if span != raw_text_words:
                errors.append(f'block {bi} item {k}: raw span != raw_text')
            cw = int(it.get('cue_words', 0) or 0)
            if btype == 'ol':
                cue_words = raw_words[ws:ws + cw]
                raw_marker_words = (it.get('raw_marker') or '').split()
                if cue_words != raw_marker_words:
                    errors.append(f'block {bi} item {k}: raw_marker mismatch {cue_words} vs {raw_marker_words}')
                content_words = raw_words[ws + cw:we]
                if content_words != it['text'].split():
                    errors.append(f'block {bi} item {k}: content words mismatch')
                for pos in range(ws, ws + cw):
                    consumed_positions.add(pos)
                expected_plain.extend(content_words)
                plain.extend(it['text'].split())
                restored.extend(cue_words); restored.extend(content_words)
                marker_seq.append(it.get('marker'))
                if it.get('marker') != f'{k + 1}.':
                    errors.append(f'block {bi} item {k}: marker {it.get("marker")} != {k + 1}.')
            else:
                if cw:
                    errors.append(f'block {bi} item {k}: non-ol item has cue_words={cw}')
                if span != it['text'].split():
                    errors.append(f'block {bi} item {k}: item text altered raw span')
                plain.extend(span); expected_plain.extend(span); restored.extend(span)
            cursor = we
        if btype == 'ol':
            per_block_marker.append(marker_seq)
    if cursor != len(raw_words):
        errors.append(f'uncovered trailing raw words: cursor={cursor}, raw={len(raw_words)}')
    expected_from_raw = [w for i, w in enumerate(raw_words) if i not in consumed_positions]
    if plain != expected_from_raw:
        errors.append('plain content word sequence != raw words minus consumed cues')
    if restored != raw_words:
        errors.append('restored sequence != raw words')
    return {
        'ok': len(errors) == 0 and restored == raw_words and plain == expected_from_raw,
        'raw_word_count': len(raw_words),
        'view_content_word_count': len(plain),
        'consumed_cue_word_count': len(consumed_positions),
        'restored_word_count': len(restored),
        'raw_words_equal_restored': restored == raw_words,
        'plain_equals_raw_minus_cues': plain == expected_from_raw,
        'spans_cover_raw_in_order': cursor == len(raw_words) and not any('span' in e for e in errors),
        'added_words': 0 if len(plain) == len(expected_from_raw) else abs(len(plain) - len(expected_from_raw)),
        'marker_sequences': per_block_marker,
        'errors': errors,
    }


def accept_llm_structure(raw: str, llm_output, fallback_blocks):
    """Optional async LLM structural pass acceptance gate.

    ``llm_output`` must be either a blocks list or {"blocks": [...]} using the
    same schema as rule blocks (word_start/word_end spans into raw words;
    ordered items may replace their own raw enumerator cue via cue_words +
    raw_marker; all other items must keep the exact raw span as item.text).
    Any missing/added/reordered/altered word, bad marker, bad span or
    unsupported block type rejects the LLM output and returns fallback blocks.
    Returns (blocks, audit_dict).
    """
    blocks = llm_output.get('blocks') if isinstance(llm_output, dict) else llm_output
    allowed = {'h1', 'h2', 'para', 'ol', 'ul'}
    if not isinstance(blocks, list) or not blocks:
        return copy.deepcopy(fallback_blocks), {'accepted': False, 'source': 'rule_fallback',
                                                'reason': 'missing_or_empty_blocks'}
    for bi, b in enumerate(blocks):
        if not isinstance(b, dict) or b.get('type') not in allowed or not isinstance(b.get('items'), list) or not b['items']:
            return copy.deepcopy(fallback_blocks), {'accepted': False, 'source': 'rule_fallback',
                                                    'reason': f'bad_block_{bi}'}
    try:
        v = validate_structure(raw, blocks)
    except Exception as e:  # malformed schema from LLM
        return copy.deepcopy(fallback_blocks), {'accepted': False, 'source': 'rule_fallback',
                                                'reason': f'schema_error:{type(e).__name__}:{e}'}
    if not v['ok']:
        return copy.deepcopy(fallback_blocks), {'accepted': False, 'source': 'rule_fallback',
                                                'reason': 'word_preservation_failed', 'validation': v}
    return copy.deepcopy(blocks), {'accepted': True, 'source': 'llm', 'validation': v}


# ---------------------------------------------------------------------------
# Streaming structural view (stable monotonic prefix + raw tail)
# ---------------------------------------------------------------------------
class StreamingStructuredView:
    """Incremental raw words/tokens (+ timings) -> stable blocks + raw tail.

    Strategy: recompute the static rule structure over all complete sentences
    received so far, then expose only blocks/items for sentences older than
    ``config.lookahead_sentences`` (default 2).  The holdback supplies the
    one-sentence lookahead needed to confirm ordered lists, unmarked bullet
    runs and short headings, and guarantees that a previously emitted block or
    item never changes: blocks may only grow by appending items/new blocks.
    Everything younger (held-back sentences + incomplete trailing words) stays
    in ``tail_raw``.  ``finalize()`` emits the full structure (== static
    ``build_structure`` on the same words/raw) and clears the tail.
    """

    def __init__(self, config: StructureConfig | None = None, *, raw: str | None = None):
        self.config = config or StructureConfig()
        self._tokens: list[dict] = []
        self._words: list[dict] = []
        self._mode: str | None = None
        self._raw_override = raw
        self._finalized = False
        self._version = 0
        self._last_snapshot = None
        if raw is not None:
            self.append_text(raw)

    # -- input --------------------------------------------------------------
    def _check_open(self):
        if self._finalized:
            raise RuntimeError('append after finalize(); create a new view')

    def append_tokens(self, token_events):
        """Append newly committed token events (piece, t_s/frame/chunk)."""
        self._check_open()
        if not token_events:
            return self.snapshot()
        if self._mode == 'words':
            raise RuntimeError('cannot mix append_words/append_text with append_tokens')
        self._mode = 'tokens'
        self._tokens.extend(dict(t) for t in token_events)
        self._raw_override = None
        self._version += 1
        return self.snapshot()

    def append_words(self, words):
        """Append complete word dicts {text,start_s?,end_s?}."""
        self._check_open()
        if not words:
            return self.snapshot()
        if self._mode == 'tokens':
            raise RuntimeError('cannot mix append_tokens with append_words')
        if self._mode is None and self._raw_override is not None:
            # first append after raw=... constructor: replace words, keep raw
            pass
        self._mode = 'words'
        self._words.extend(dict(w) for w in words if str(w.get('text', '')).strip())
        self._version += 1
        return self.snapshot()

    def append_text(self, delta: str, word_times=None):
        """Append raw text delta (VAD commit chunk / synthetic); timings optional."""
        self._check_open()
        if not delta or not delta.strip():
            return self.snapshot()
        if self._mode == 'tokens':
            raise RuntimeError('cannot mix append_tokens with append_text')
        if self._mode is None and self._raw_override is not None:
            self._words = []
            self._raw_override = None
        self._mode = 'words'
        self._words.extend(words_from_text(delta, word_times))
        self._version += 1
        return self.snapshot()

    def finalize(self):
        if not self._finalized:
            self._finalized = True
            self._version += 1
            snap = self.snapshot()
            self._last_snapshot = snap
        return self._last_snapshot or self.snapshot()

    # -- state --------------------------------------------------------------
    def _current_words(self):
        if self._mode == 'tokens':
            return group_token_words(self._tokens)
        return [dict(w) for w in self._words]

    def _compute(self, final: bool):
        cfg = self.config
        words = self._current_words()
        if self._mode != 'tokens' and self._mode is not None and self._raw_override is not None:
            words = words_from_text(self._raw_override)
        raw = self._raw_override if (self._mode is None and self._raw_override is not None) else ' '.join(w.get('text', '') for w in words)
        raw = raw.strip()
        if not raw or not words:
            return {'raw': raw, 'words': words, 'blocks_stable': [], 'tail_raw': raw,
                    'n_complete': 0, 'frontier': 0, 'complete': [], 'blocks_all': []}
        rec = prepare_sentences(words, raw, final=final, config=cfg)
        sents_all = rec['sentences']
        if final:
            complete = sents_all
        else:
            complete = [s for s in sents_all if s.get('complete')]
            # reindex complete sentences contiguously (they are a prefix)
            for k, s in enumerate(complete):
                s['index'] = k
            for k in range(len(complete) - 1):
                a = complete[k].get('end_s'); b = complete[k + 1].get('start_s')
                complete[k]['gap_next_s'] = round(float(b) - float(a), 4) if (a is not None and b is not None) else None
            if complete:
                complete[-1]['gap_next_s'] = None
        if complete:
            ol_map, ul_map, heading_map, diag = _classify(complete, cfg)
            blocks_all = _blocks_from_classified(complete, cfg, ol_map, ul_map, heading_map)
        else:
            ol_map, ul_map, heading_map, blocks_all = {}, {}, {}, []
        n_comp = len(complete)
        if final:
            frontier = n_comp
        else:
            frontier = _earliest_pending(complete, cfg, ol_map, ul_map, heading_map) if complete else 0
        stable = _filter_blocks_frontier(blocks_all, frontier)
        stable_word_end = max((it['word_end'] for b in stable for it in b['items']), default=0)
        if final:
            tail_raw = ''
        else:
            tail_raw = ' '.join(w.get('text', '') for w in words[stable_word_end:])
        return {'raw': raw, 'words': words, 'blocks_stable': stable, 'tail_raw': tail_raw,
                'n_complete': n_comp, 'frontier': frontier, 'complete': complete, 'blocks_all': blocks_all,
                'n_pending': max(0, n_comp - frontier)}

    def snapshot(self):
        final = self._finalized
        st = self._compute(final)
        blocks = copy.deepcopy(st['blocks_stable'])
        snap = {
            'raw': st['raw'], 'blocks': blocks, 'markdown': blocks_to_markdown(blocks),
            'tail_raw': st['tail_raw'], 'version': self._version, 'finalized': final,
            'n_complete_sentences': st['n_complete'], 'n_stable_sentences': st['frontier'],
            'n_pending_sentences': st['n_pending'],
        }
        return snap
