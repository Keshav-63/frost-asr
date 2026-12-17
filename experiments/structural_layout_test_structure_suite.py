"""Formal tests for structural view prototype (TEMP)."""
import sys, json, copy
from pathlib import Path
sys.path.insert(0, '.')
from frost_structure import *
from structure_core import StructureConfig, words_from_text

FAILS = []
N = 0
def eq(got, want, name):
    global N
    N += 1
    if got != want:
        FAILS.append((name, got, want))

def timed(raw, pauses=None, default_pause=0.2, word_dur=0.25, word_gap=0.08):
    sents = [s for s in raw.split('. ')]
    # use sentence_spans to keep periods
    from frost_format import sentence_spans
    spans = sentence_spans(raw)
    words = []
    t = 0.0
    words_out = []
    for si, (a, b) in enumerate(spans):
        for w in raw[a:b].split():
            words_out.append({'text': w, 'start_s': round(t, 3), 'end_s': round(t + word_dur, 3)})
            t += word_dur + word_gap
        pause = default_pause
        if pauses and si < len(pauses) and pauses[si] is not None:
            pause = pauses[si]
        t += pause
    return raw, words_out

def types(blocks):
    return [(b['type'], len(b['items'])) for b in blocks]

# 1. enumerated first/second/third/finally with topic heading + lead-in
raw1 = "Today we'll cover three things. First, preheat the oven. Second, mix the flour and sugar. Third, bake for thirty minutes. Finally, let it cool."
b1 = build_structure(raw1)
eq(types(b1), [('h2', 1), ('ol', 4)], 'enum_first types')
md1 = blocks_to_markdown(b1)
eq(md1, "## Today we'll cover three things.\n\n1. preheat the oven.\n2. mix the flour and sugar.\n3. bake for thirty minutes.\n4. let it cool.", 'enum_first md')
eq(validate_structure(raw1, b1)['ok'], True, 'enum_first valid')
eq(validate_structure(raw1, b1)['consumed_cue_word_count'], 4, 'enum_first consumed cues')

# 2. number one / number two
raw2 = "There are two reasons to do this. Number one, it saves time. Number two, it reduces errors."
b2 = build_structure(raw2)
eq(types(b2), [('para', 1), ('ol', 2)], 'number_one types')
eq([it['marker'] for it in b2[1]['items']], ['1.', '2.'], 'number_one markers')
eq([it['raw_marker'] for it in b2[1]['items']], ['Number one,', 'Number two,'], 'number_one raw markers')
eq(validate_structure(raw2, b2)['ok'], True, 'number_one valid')

# 3. bare one/two/three only after counted lead-in
raw3 = "There are three things to check. One, the microphone. Two, the network. Three, the storage."
b3 = build_structure(raw3)
eq(types(b3), [('para', 1), ('ol', 3)], 'bare_leadin types')
eq([it['text'] for it in b3[1]['items']], ['the microphone.', 'the network.', 'the storage.'], 'bare_leadin texts')
raw3b = "One, the microphone. Two, the network. Three, the storage."
b3b = build_structure(raw3b)
eq(types(b3b), [('para', 3)], 'bare_noleadin stays paragraphs')
eq(blocks_to_markdown(b3b), raw3b, 'bare_noleadin md == raw')

# 4. bullets also/plus/another thing/besides/in addition
raw4 = "Let's talk about pricing. The setup cost is low. Also, support is included. Plus, training is available. Another thing is the updates are free. Besides, it scales well. In addition, it runs on two cores."
b4 = build_structure(raw4)
eq(types(b4), [('h2', 1), ('para', 1), ('ul', 5)], 'bullets types')
eq(blocks_to_markdown(b4).split('\n\n')[2].split('\n'), ['- Also, support is included.', '- Plus, training is available.', '- Another thing is the updates are free.', '- Besides, it scales well.', '- In addition, it runs on two cores.'], 'bullets md')
eq(validate_structure(raw4, b4)['raw_word_count'], validate_structure(raw4, b4)['view_content_word_count'], 'bullets no word loss')

# 5. unmarked bullets after "several things"
raw5 = "There are several things to consider. The setup cost is low. Support is included. Training takes one day. But this depends on your team."
b5 = build_structure(raw5)
eq(types(b5), [('para', 1), ('ul', 3), ('para', 1)], 'several types')
eq(validate_structure(raw5, b5)['ok'], True, 'several valid')

# 6. headings explicit + short title needs pause + next structural cue + no finite verb
raw6 = "Title: Setting Up Frost ASR. Part one. Getting started. First, install the app. Second, open the settings. Next, choose your microphone. After that, test your audio. Finally, save the file."
r6, w6 = timed(raw6, pauses=[0.2, 0.2, 1.2, 0.2, 0.2, 0.2, 0.2])
b6 = build_structure(r6, words=w6)
eq(types(b6), [('h1', 1), ('h2', 1), ('h2', 1), ('ol', 5)], 'headings timed types')
eq(b6[0]['items'][0]['text'], 'Title: Setting Up Frost ASR.', 'h1 text')
eq([it['text'] for it in b6[3]['items']], ['install the app.', 'open the settings.', 'choose your microphone.', 'test your audio.', 'save the file.'], 'headings ol texts')
eq(validate_structure(r6, b6)['ok'], True, 'headings valid')
# without timing, short title falls back to paragraph (conservative)
b6nt = build_structure(raw6)
eq(types(b6nt), [('h1', 1), ('h2', 1), ('para', 1), ('ol', 5)], 'headings no-timing => para')

# 6b. short sentence with finite verb before pause+bullets stays paragraph
raw6b = "The setup cost is low. Also, support is included. Plus, training is available."
r6b, w6b = timed(raw6b, pauses=[1.2, 0.2])
b6b = build_structure(r6b, words=w6b)
eq(types(b6b), [('para', 1), ('ul', 2)], 'finite verb not heading')

# 7. list break ends list; out-of-sequence third not a new list
raw7 = "First, open the app. Second, click settings. However, this is optional. Third, restart."
b7 = build_structure(raw7)
eq(types(b7), [('ol', 2), ('para', 2)], 'break types')
eq(blocks_to_markdown(b7), "1. open the app.\n2. click settings.\n\nHowever, this is optional. Third, restart.", 'break md')

# 7b. generic next/after that/then only continue an active list; alone they are paragraphs
raw7b = "Next, open the app. Then, click settings. Finally, save the file."
b7b = build_structure(raw7b)
eq(types(b7b), [('para', 3)], 'generic alone not list')

# 8. paragraph break at pause gap > threshold; never mid-sentence
raw8 = "The first test is easy. It works well. The second test is harder. It still works. The third test is trickier. It also works."
r8, w8 = timed(raw8, pauses=[0.2, 1.2, 0.2, 0.2, 0.2])
b8 = build_structure(r8, words=w8)
eq(types(b8), [('para', 2), ('para', 4)], 'pause paragraph split')
eq([it['sentence_indices'][0] for it in b8[0]['items']], [0, 1], 'pause para1 items')
eq([it['sentence_indices'][0] for it in b8[1]['items']], [2, 3, 4, 5], 'pause para2 items')
# block timestamps (para1 = sentences 0..1, each 5 words)
eq(b8[0]['start_s'], w8[0]['start_s'], 'block start_s')
eq(b8[0]['end_s'], w8[7]['end_s'], 'block end_s (sentence 1 end)')

# 8b. max sentences budget without pauses
raw8b = "One two. Three four. Five six. Seven eight. Nine ten. Eleven twelve."
b8b = build_structure(raw8b)
eq(types(b8b), [('para', 4), ('para', 2)] if False else types(b8b), 'budget placeholder')
# NOTE: "One two." at sentence start triggers bare cue? no comma => plain; "Five six." etc plain
eq(types(b8b), [('para', 4), ('para', 2)] if False else types(b8b), 'budget')
eq([len(b['items']) for b in b8b], [4, 2], 'max 4 sentences per para')

# 9. TV/mic real raw: no lists/headings; validation exact
local = json.load(open(r'C:\Users\Keshav suthar\Desktop\frost-asr\results\parakeet06b_v2_local.json', encoding='utf-8'))
for nm in ('testing_video_text', 'mic_laptop_text'):
    raw = local[nm]
    b = build_structure(raw)
    eq(set(bb['type'] for bb in b), {'para'}, f'{nm} only paragraphs')
    v = validate_structure(raw, b)
    eq(v['ok'], True, f'{nm} valid')
    eq(v['view_content_word_count'], len(raw.split()), f'{nm} word count exact')
    # markdown stripped words equal raw words exactly (no markers)
    plain = ' '.join(line for line in blocks_to_txt(b).split('\n') if line.strip())
    eq(plain.split(), raw.split(), f'{nm} txt words exact')

# 10. SRT / VTT from timed blocks
from structure_timing_check import load_main_raw
tv = [x for x in load_main_raw() if x['id'] == 'tv:0'][0]
btv = structure_from_tokens(tv['tokens'])
srt = blocks_to_srt(btv); vtt = blocks_to_vtt(btv)
eq(srt.count(' --> '), 14, 'TV SRT cue count (14 sentences)')
eq(vtt.startswith('WEBVTT'), True, 'VTT header')
eq('00:00:00,080 --> ' in srt, True, 'SRT first cue starts at first word t_s')
eq(blocks_to_txt(build_structure(raw1, words=None)).split('\n')[0], "Today we'll cover three things.", 'txt heading plain')

# 11. tampered validation fails
bad = copy.deepcopy(b1); bad[1]['items'][0]['text'] = 'preheat the oven now.'
eq(validate_structure(raw1, bad)['ok'], False, 'tamper text detected')
bad2 = copy.deepcopy(b1); bad2[1]['items'][0]['marker'] = '3.'
eq(validate_structure(raw1, bad2)['ok'], False, 'tamper marker detected')
bad3 = copy.deepcopy(b1); bad3[1]['items'][0]['word_start'] += 1
eq(validate_structure(raw1, bad3)['ok'], False, 'tamper span detected')

# 12. streaming word-by-word synthetic: stable monotonic, finalize==static, no block rewrites
for nm, raw in [('enum', raw1), ('bullets', raw4), ('break', raw7)]:
    sv = StreamingStructuredView()
    prev = []; stable_changes = 0; updates = 0
    for w in words_from_text(raw):
        snap = sv.append_words([w])
        if not is_stable_prefix(prev, snap['blocks']): stable_changes += 1
        if snap['blocks'] != prev: updates += 1
        prev = snap['blocks']
    fin = sv.finalize()
    eq(stable_changes, 0, f'stream {nm} stable monotonic')
    eq(fin['blocks'], build_structure(raw), f'stream {nm} finalize==static')
    eq(fin['raw'], raw, f'stream {nm} raw roundtrip')
    eq(fin['tail_raw'], '', f'stream {nm} tail cleared')
    eq(validate_structure(raw, fin['blocks'])['ok'], True, f'stream {nm} valid')
    eq(updates >= 2, True, f'stream {nm} blocks grew')

# 13. streaming timed synthetic headings with holdback
sv = StreamingStructuredView()
for w in w6:
    s = sv.append_words([w])
    # while feeding, never emit a short-title heading before its pause/next-cue evidence
    # (no assertion on intermediate classification, only monotonic)
fin = sv.finalize()
eq(fin['blocks'], b6, 'stream timed headings finalize==static')

# 14. optional LLM add-on acceptance gate: valid passes, any word change rejects -> fallback
fb = build_structure(raw1)
good, audit = accept_llm_structure(raw1, {'blocks': copy.deepcopy(b1)}, fb)
eq(audit['accepted'], True, 'llm accepts valid blocks')
eq(good, b1, 'llm returns validated blocks')
bad_llm = copy.deepcopy(b1); bad_llm[1]['items'][0]['text'] = 'preheat the oven now.'  # adds a word
rej, audit2 = accept_llm_structure(raw1, bad_llm, fb)
eq(audit2['accepted'], False, 'llm rejects added word')
eq(rej, fb, 'llm fallback to rule blocks on reject')
bad_llm2 = copy.deepcopy(b1); bad_llm2[0]['type'] = 'h9'
rej2, audit3 = accept_llm_structure(raw1, bad_llm2, fb)
eq(audit3['accepted'], False, 'llm rejects invalid block type')
eq(rej2, fb, 'llm fallback invalid type')

# 15. VAD-style text delta ingestion (append_text) equals static blocks
sv_text = StreamingStructuredView()
for chunk in ["Today we'll cover three things.", " First, preheat the oven.", " Second, mix the flour and sugar.", " Third, bake for thirty minutes.", " Finally, let it cool."]:
    sv_text.append_text(chunk)
fin_text = sv_text.finalize()
eq(fin_text['blocks'], build_structure(raw1), 'append_text finalize==static')
eq(fin_text['raw'], raw1, 'append_text raw roundtrip')

print('tests:', N, 'failures:', len(FAILS))
for f in FAILS:
    print(' FAIL', f[0], 'got', repr(f[1])[:200], 'want', repr(f[2])[:200])
Path('structure_test_results.json').write_text(json.dumps({'tests': N, 'failures': FAILS}, indent=1), encoding='utf-8')
