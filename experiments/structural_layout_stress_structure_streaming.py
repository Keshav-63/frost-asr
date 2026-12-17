import sys, random
sys.path.insert(0, '.')
from frost_structure import *
from structure_core import StructureConfig, words_from_text

SENTS = [
 "Today we'll cover three things.", "There are two reasons to do this.", "There are three things to check.",
 "There are several things to consider.", "Let's talk about pricing.", "Part one.", "Getting started.", "Key features.",
 "First, preheat the oven.", "Second, mix the flour and sugar.", "Third, bake for thirty minutes.", "Finally, let it cool.",
 "Number one, it saves time.", "Number two, it reduces errors.", "Next, open the app.", "After that, test your audio.",
 "One, the microphone.", "Two, the network.", "Three, the storage.",
 "Also, support is included.", "Plus, training is available.", "Another thing is the updates are free.", "Besides, it scales well.",
 "The setup cost is low.", "Support is included.", "Training takes one day.", "But this depends on your team.",
 "However, this is optional.", "The microphone should be close to your mouth.", "It works well.", "You know what?",
 "Drop your biggest TV problems and I'll tell you if this fixes that.", "This is called the Lumio Vision 9.",
]
FAIL = []
for seed in range(300):
    rng = random.Random(seed)
    raw = ' '.join(rng.choice(SENTS) for _ in range(rng.randint(1, 12)))
    # random pauses/timings to test short heading path: every sentence gets timing
    from frost_format import sentence_spans
    spans = sentence_spans(raw)
    words = []; t = 0.0
    for si, (a, b) in enumerate(spans):
        for w in raw[a:b].split():
            words.append({'text': w, 'start_s': round(t, 3), 'end_s': round(t + 0.25, 3)})
            t += 0.33
        t += rng.choice([0.1, 0.2, 0.5, 1.0, 1.2])
    static = build_structure(raw, words=words)
    sv = StreamingStructuredView(); prev = []; changes = 0; updates = 0
    # feed 1-3 words at a time
    i = 0
    while i < len(words):
        step = rng.randint(1, 3)
        snap = sv.append_words(words[i:i+step]); i += step
        if not is_stable_prefix(prev, snap['blocks']): changes += 1
        if snap['blocks'] != prev: updates += 1
        prev = snap['blocks']
    fin = sv.finalize()
    if changes or fin['blocks'] != static or fin['raw'] != raw or not validate_structure(raw, static)['ok']:
        FAIL.append((seed, changes, fin['blocks'] == static, raw[:160]))
        if len(FAIL) >= 5: break
print('stress seeds 300 failures', len(FAIL))
for f in FAIL[:3]: print(f)
import json
open('structure_stress_results.json','w').write(json.dumps({'seeds': 300, 'failures': len(FAIL), 'examples': FAIL[:5]}, indent=1))
