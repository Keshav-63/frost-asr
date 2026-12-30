# Latency sweep: stateful streaming Parakeet-0.6B-v2 encoder (temp-only research)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Generated 2026-12-17 22:21:06 in `%LOCALAPPDATA%\Temp\opencode\latency_sweep\` (no repo edits; no large ONNX written; models built in memory; shared `heavy_eval.lock`; threads=2, arena on; one encoder ORT session at a time; dynamic DQL).

All numbers use `frost.stream.stateful_encoder` (Q=core frames, A=attention lookahead, L=128 chunk_full left window, W=128 bounded KV slice), utterance-normalized mel (`mel_frontend(audio)` fed via `feed_mel` in live cadence blocks), incremental greedy TDT, `frost.wer` normalizer (marks kept). Libri subset = clean 60 + other 30 stride sample. Long set = known-7 clips + 20 out-of-set long clips from `stateful_harden/probe_long.json`.

## 1. Baseline reproduction

- Libri 60+30 U24 fresh: clean WER/CER **2.63% / 1.10%**, other **3.13% / 1.08%** (stored `verify_fixed_u24_final.json`: 2.63% / 1.10% and 3.13% / 1.08%).
- Per-utterance exact transcript matches vs stored U24 reference: **90/90**; geometry (tokens/chunks/frames) exact: **90/90**.
- Long set U24 vs `probe_long.json`: 27/27 transcripts, 27/27 token counts, 27/27 chunk-token vectors, 27/27 WERs identical.
- Fresh U24 timing (Libri 90, threads=2): enc RTF **0.2028**, chunk ORT ms mean/p50/p95/max **237.1 / 258.6 / 322.2 / 671.4**, token window lag p50/p95 **2.25 / 3.05 s**, first-token p50 **3.46 s** continuous. Historical baseline enc RTF ~0.22-0.25 and chunk mean ~250-285 / p95 ~340-415 ms; timing depends on host load (contention spikes hit some runs, see spike-trimmed table).

## 2. Headline table (Libri 60+30 + long set)

| Config | Q | A | E | clean WER/CER | other WER/CER | transcript diffs vs U24 (utts / word edits) | long-clip collapses (new vs U24) | enc RTF | chunk ms mean / p95 | token lag p50 / p95 (window intrinsic, s) | first-token p50 cont / burst (s) | notes |
|---|---:|---:|---:|---|---|---|---|---:|---|---|---|---|
| **U24 baseline** | 16 | 24 | 40 | 2.63% / 1.10% | 3.13% / 1.08% | 0/90 / 0 | 2 total, 0 new | 0.2028 | 237.1 / 322.2 | 2.25 / 3.05 | 3.46 / 4.10 | baseline; reproduces reference exactly; E/Q=2.50; cadence 1.28s |
| **Q16 A20** | 16 | 20 | 36 | 2.89% / 1.20% | 3.95% / 1.74% | 18/90 / 10 | 1 total, 0 new | 0.2334 | 272.9 / 402.0 | 1.99 / 2.73 | 3.16 / 4.12 | E/Q=2.25; cadence 1.28s; dWER clean/other +0.26/+0.82 pp; rescues test-clean_long:1790; host contention: 3 chunk(s) >1s; trimmed enc RTF 0.2263 |
| **Q16 A22** | 16 | 22 | 38 | 2.63% / 1.11% | 3.30% / 1.18% | 17/90 / 7 | 1 total, 1 new | 0.2890 | 338.0 / 640.1 | 2.09 / 2.89 | 3.33 / 4.14 | E/Q=2.38; cadence 1.28s; dWER clean/other +0.00/+0.16 pp; NEW collapses: known:1533; rescues test-clean_long:1790; host contention: 11 chunk(s) >1s; trimmed enc RTF 0.2564 |
| **Q12 A24** | 12 | 24 | 36 | 2.89% / 1.16% | 3.79% / 1.41% | 16/90 / 7 | 1 total, 0 new | 0.3154 | 282.8 / 430.4 | 2.17 / 2.73 | 3.16 / 3.16 | E/Q=3.00; cadence 0.96s; dWER clean/other +0.26/+0.66 pp; host contention: 3 chunk(s) >1s; trimmed enc RTF 0.3084 |
| **Q8 A24** | 8 | 24 | 32 | 2.80% / 0.83% | 3.79% / 1.51% | 29/90 / 20 | 5 total, 3 new | 0.4278 | 260.9 / 468.3 | 2.09 / 2.49 | 2.80 / 2.80 | E/Q=4.00; cadence 0.64s; dWER clean/other +0.18/+0.66 pp; NEW collapses: known:567, known:1533, test-other_long:2285; host contention: 9 chunk(s) >1s; trimmed enc RTF 0.4094 |
| **Q8 A20** | 8 | 20 | 28 | 6.22% / 5.18% | 4.94% / 2.72% | 37/90 / 62 | 5 total, 4 new | 0.3977 | 242.5 / 402.6 | 1.77 / 2.17 | 2.45 / 2.77 | E/Q=3.50; cadence 0.64s; dWER clean/other +3.59/+1.81 pp; NEW collapses: test-other_long:173, test-other_long:354, test-other_long:1406, test-other_long:2285; rescues known:1455; host contention: 9 chunk(s) >1s; trimmed enc RTF 0.3733 |

Note: transcript-diff denominator is 90 Libri utts (60 clean + 30 other). Long-set baseline U24 itself collapses on `known:1455` and `test-clean_long:1790` (known residual fragility); `new vs U24` counts only clips that were non-collapsed under U24 and collapse under the candidate.

## 3. Libri 60+30 accuracy vs U24

| Config | clean WER | clean CER | dWER clean (95% paired-bootstrap CI) | other WER | other CER | dWER other (95% CI) | clean diff utts/edits | other diff utts/edits | total diff utts/edits |
|---|---:|---:|---|---:|---:|---|---|---|---|
| U24 baseline | 2.63% | 1.10% | +0.00 pp [+0.00, +0.00] | 3.13% | 1.08% | +0.00 pp [+0.00, +0.00] | 0 / 0 | 0 / 0 | 0 / 0 |
| Q16 A20 | 2.89% | 1.20% | +0.26 pp [+0.00, +0.59] | 3.95% | 1.74% | +0.82 pp [-0.16, +2.16] | 9 / 3 | 9 / 7 | 18 / 10 |
| Q16 A22 | 2.63% | 1.11% | +0.00 pp [-0.26, +0.26] | 3.30% | 1.18% | +0.16 pp [-0.41, +0.66] | 10 / 2 | 7 / 5 | 17 / 7 |
| Q12 A24 | 2.89% | 1.16% | +0.26 pp [+0.00, +0.59] | 3.79% | 1.41% | +0.66 pp [+0.17, +1.24] | 9 / 3 | 7 / 4 | 16 / 7 |
| Q8 A24 | 2.80% | 0.83% | +0.18 pp [-0.26, +0.61] | 3.79% | 1.51% | +0.66 pp [+0.00, +1.46] | 17 / 13 | 12 / 7 | 29 / 20 |
| Q8 A20 | 6.22% | 5.18% | +3.59 pp [+0.25, +8.27] | 4.94% | 2.72% | +1.81 pp [+0.42, +3.75] | 23 / 50 | 14 / 12 | 37 / 62 |

Paired-bootstrap CI (1500 resamples over utterances, paired with U24 edits on the same resampled utts) indicates whether the WER shift is distinguishable from zero at n=60/30.

### Q16 A20 transcript differences vs U24 (18 utts, 10 word edits: 8 utts with word edits, 10 punctuation/case-only)
- `test-clean:1333` (1 word edits vs U24; utt WER 0.00% -> 4.17%):
  - U24: But Thel is like a faint cloud Kindled at the rising sun. I vanish from my pearly throne, And who shall find my place?
  - Q16 A20: But the is like a faint cloud Kindled at the rising sun. I vanish from my pearly throne, And who shall find my place?
- `test-clean:1376` (1 word edits vs U24; utt WER 0.00% -> 5.26%):
  - U24: I love thee with the passion put to use In my old griefs, and with my childhood's faith
  - Q16 A20: I love thee with the passion put to use and my old griefs, and with my childhood's faith.
- `test-clean:2279` (1 word edits vs U24; utt WER 0.00% -> 5.88%):
  - U24: His tones rang pleasantly on Warrenton's ears, and forthwith a good fellowship was heralded between them.
  - Q16 A20: His tones rang pleasantly on Warrenton's ears, and forthwith the good fellowship was heralded between them.
- `test-other:582` (1 word edits vs U24; utt WER 10.53% -> 5.26%):
  - U24: The place by Hermann's side, which Althea had chosen for herself, would then be given up to Arseno.
  - Q16 A20: The place by Hermon's side, which Althea had chosen for herself, would then be given up to Arseno.
- `test-other:776` (1 word edits vs U24; utt WER 0.00% -> 5.88%):
  - U24: But tell me, should you wish your sons to be like mister Huntingdon, or even like yourself?
  - Q16 A20: But tell me, should you wish your sons to be like Mr Huntingdon, or even like yourself?
- `test-other:1455` (1 word edits vs U24; utt WER 3.41% -> 4.55%):
  - U24: Sancho got up with pain enough in his bones and went after the innkeeper in the dark, and meeting the officer, who was looking to see what had become of his enemy, he said to him, Senor, whoever you are, do us the favor and kindness to give us a little rosemary, oil, salt, and white, for it is wanted to cure one of our best knights errant on earth, who lies on yonder bed, wounded by the hands of the enchanted moor that is in this inn.
  - Q16 A20: Sancho got up with pain enough in his bones and went after the innkeeper in the dark, and meeting the officer, who was looking to see what had become of his enemy, he said to him, Senor, whoever you are, do us the favor and kindness to give us a little rosemary, oil, salt, and white, for it is wontered to cure one of our best knights errant on earth, who lies on yonder bed, wounded by the hands of the enchanted moor that is in this inn.
- `test-other:1940` (1 word edits vs U24; utt WER 0.00% -> 2.78%):
  - U24: Marius sent back the thirty louis to his aunt, with a respectful letter, in which he stated that he had sufficient means of subsistence and that he should be able thenceforth to supply all his needs.
  - Q16 A20: Mario sent back the thirty louis to his aunt, with a respectful letter, in which he stated that he had sufficient means of subsistence and that he should be able thenceforth to supply all his needs.
- `test-other:2037` (3 word edits vs U24; utt WER 0.00% -> 18.75%):
  - U24: Perhaps she may have a relation who might suit us and be glad of our place.
  - Q16 A20: Perhaps a relation who might suit us and be glad of our place.

*(Full list including punctuation/case-only string diffs in `latency_sweep_summary.json` → `configs.Q16_A20`.)*

### Q16 A22 transcript differences vs U24 (17 utts, 7 word edits: 7 utts with word edits, 10 punctuation/case-only)
- `test-clean:1376` (1 word edits vs U24; utt WER 0.00% -> 5.26%):
  - U24: I love thee with the passion put to use In my old griefs, and with my childhood's faith
  - Q16 A22: I love thee with the passion put to use And my old griefs, and with my childhood's faith
- `test-clean:1849` (1 word edits vs U24; utt WER 9.30% -> 6.98%):
  - U24: In December 1888, mister W. J. Jencks read an interesting paper before the American Institute of Electrical Engineers on the six years of practical experience had up to that time with the meter, then more generally in use than any other.
  - Q16 A22: In December 1888, mister W. J. Jenks read an interesting paper before the American Institute of Electrical Engineers on the six years of practical experience had up to that time with the meter, then more generally in use than any other.
- `test-other:388` (1 word edits vs U24; utt WER 14.29% -> 9.52%):
  - U24: Then Mr. Lilburn, waking from his first sleep in a stateroom nearby, thought he would break it up once more.
  - Q16 A22: Then mister Lilburn, waking from his first sleep in a stateroom nearby, thought he would break it up once more.
- `test-other:582` (1 word edits vs U24; utt WER 10.53% -> 10.53%):
  - U24: The place by Hermann's side, which Althea had chosen for herself, would then be given up to Arseno.
  - Q16 A22: The place by Hermond's side, which Althea had chosen for herself, would then be given up to Arseno.
- `test-other:776` (1 word edits vs U24; utt WER 0.00% -> 5.88%):
  - U24: But tell me, should you wish your sons to be like mister Huntingdon, or even like yourself?
  - Q16 A22: But tell me, should you wish your sons to be like Mr. Huntingdon, or even like yourself?
- `test-other:1455` (1 word edits vs U24; utt WER 3.41% -> 4.55%):
  - U24: Sancho got up with pain enough in his bones and went after the innkeeper in the dark, and meeting the officer, who was looking to see what had become of his enemy, he said to him, Senor, whoever you are, do us the favor and kindness to give us a little rosemary, oil, salt, and white, for it is wanted to cure one of our best knights errant on earth, who lies on yonder bed, wounded by the hands of the enchanted moor that is in this inn.
  - Q16 A22: Sancho got up with pain enough in his bones and went after the innkeeper in the dark, and meeting the officer, who was looking to see what had become of his enemy, he said to him, Senor, whoever you are, do us the favor and kindness to give us a little rosemary, oil, salt, and white, for it is wontered to cure one of our best knights errant on earth, who lies on yonder bed, wounded by the hands of the enchanted moor that is in this inn.
- `test-other:2813` (1 word edits vs U24; utt WER 4.35% -> 4.35%):
  - U24: The case of Lord Montnorris, of all those which were collected with so much industry, is the most flagrant and the least excusable.
  - Q16 A22: The case of Lord Montnoris, of all those which were collected with so much industry, is the most flagrant and the least excusable.

*(Full list including punctuation/case-only string diffs in `latency_sweep_summary.json` → `configs.Q16_A22`.)*

### Q12 A24 transcript differences vs U24 (16 utts, 7 word edits: 7 utts with word edits, 9 punctuation/case-only)
- `test-clean:946` (1 word edits vs U24; utt WER 8.33% -> 16.67%):
  - U24: By the hammer of Thor shouted Grim, there is no stingy coward.
  - Q12 A24: By the hammer of Thor, shouted Grimm, there is no stingy coward.
- `test-clean:1333` (1 word edits vs U24; utt WER 0.00% -> 4.17%):
  - U24: But Thel is like a faint cloud Kindled at the rising sun. I vanish from my pearly throne, And who shall find my place?
  - Q12 A24: But the is like a faint cloud Kindled at the rising sun. I vanish from my pearly throne, And who shall find my place?
- `test-clean:1376` (1 word edits vs U24; utt WER 0.00% -> 5.26%):
  - U24: I love thee with the passion put to use In my old griefs, and with my childhood's faith
  - Q12 A24: I love thee with the passion put to use and my old griefs, and with my childhood's faith.
- `test-other:776` (1 word edits vs U24; utt WER 0.00% -> 5.88%):
  - U24: But tell me, should you wish your sons to be like mister Huntingdon, or even like yourself?
  - Q12 A24: But tell me, should you wish your sons to be like Mr Huntingdon, or even like yourself?
- `test-other:1455` (1 word edits vs U24; utt WER 3.41% -> 4.55%):
  - U24: Sancho got up with pain enough in his bones and went after the innkeeper in the dark, and meeting the officer, who was looking to see what had become of his enemy, he said to him, Senor, whoever you are, do us the favor and kindness to give us a little rosemary, oil, salt, and white, for it is wanted to cure one of our best knights errant on earth, who lies on yonder bed, wounded by the hands of the enchanted moor that is in this inn.
  - Q12 A24: Sancho got up with pain enough in his bones and went after the innkeeper in the dark, in meeting the officer, who was looking to see what had become of his enemy, he said to him, Senor, whoever you are, do us the favor and kindness to give us a little rosemary, oil, salt, and white, for it is wanted to cure one of our best knights errant on earth, who lies on yonder bed, wounded by the hands of the enchanted moor that is in this inn.
- `test-other:1940` (1 word edits vs U24; utt WER 0.00% -> 2.78%):
  - U24: Marius sent back the thirty louis to his aunt, with a respectful letter, in which he stated that he had sufficient means of subsistence and that he should be able thenceforth to supply all his needs.
  - Q12 A24: Mario sent back the thirty louis to his aunt, with a respectful letter, in which he stated that he had sufficient means of subsistence and that he should be able thenceforth to supply all his needs.
- `test-other:2231` (1 word edits vs U24; utt WER 8.70% -> 13.04%):
  - U24: The residue of the material after digestion was hydrochloric acid and potassium chlorate may have to be examined for silver, lead and baryon.
  - Q12 A24: The residue of the material after digestion was hydrochloric acid and potassium chloride may have to be examined for silver, lead and baryon.

*(Full list including punctuation/case-only string diffs in `latency_sweep_summary.json` → `configs.Q12_A24`.)*

### Q8 A24 transcript differences vs U24 (29 utts, 20 word edits: 15 utts with word edits, 14 punctuation/case-only)
- `test-clean:688` (2 word edits vs U24; utt WER 50.00% -> 37.50%):
  - U24: Lady Larksborough started suddenly and turned toward him.
  - Q8 A24: Lady Larksburgh started suddenly and turns toward him.
- `test-clean:1075` (1 word edits vs U24; utt WER 0.00% -> 4.76%):
  - U24: We look for that reward which eye hath not seen, nor ear heard, neither hath entered into the heart of man.
  - Q8 A24: We look for that reward which I hath not seen, nor ear heard, neither hath entered into the heart of man.
- `test-clean:1333` (1 word edits vs U24; utt WER 0.00% -> 4.17%):
  - U24: But Thel is like a faint cloud Kindled at the rising sun. I vanish from my pearly throne, And who shall find my place?
  - Q8 A24: But thou is like a faint cloud Kindled at the rising sun. I vanish from my pearly throne, And who shall find my place?
- `test-clean:1376` (1 word edits vs U24; utt WER 0.00% -> 5.26%):
  - U24: I love thee with the passion put to use In my old griefs, and with my childhood's faith
  - Q8 A24: I love thee with the passion put to use and my old griefs and with my childhood's faith.
- `test-clean:1849` (5 word edits vs U24; utt WER 9.30% -> 6.98%):
  - U24: In December 1888, mister W. J. Jencks read an interesting paper before the American Institute of Electrical Engineers on the six years of practical experience had up to that time with the meter, then more generally in use than any other.
  - Q8 A24: In december eighteen eighty eight, mister WJ Jencks read an interesting paper before the American Institute of Electrical Engineers on the six years of practical experience had up to that time with the meter, then more generally in use than any other.
- `test-clean:2064` (1 word edits vs U24; utt WER 33.33% -> 33.33%):
  - U24: E study medicine
  - Q8 A24: B. Study medicine
- `test-clean:2279` (1 word edits vs U24; utt WER 0.00% -> 5.88%):
  - U24: His tones rang pleasantly on Warrenton's ears, and forthwith a good fellowship was heralded between them.
  - Q8 A24: His tones rang pleasantly on Warrington's ears, and forthwith a good fellowship was heralded between them.
- `test-clean:2322` (1 word edits vs U24; utt WER 14.81% -> 14.81%):
  - U24: I couldn't shiver much, being bound so tight but when I'm loose I mean to have jest one good shiver to relieve my feelings.
  - Q8 A24: I couldn't shiver much being bound so tight, but when I'm loose I mean to have just one good shiver to relieve my feelings.
- `test-other:582` (1 word edits vs U24; utt WER 10.53% -> 5.26%):
  - U24: The place by Hermann's side, which Althea had chosen for herself, would then be given up to Arseno.
  - Q8 A24: The place by Hermon's side, which Althea had chosen for herself, would then be given up to Arseno.
- `test-other:776` (1 word edits vs U24; utt WER 0.00% -> 5.88%):
  - U24: But tell me, should you wish your sons to be like mister Huntingdon, or even like yourself?
  - Q8 A24: But tell me, should you wish your sons to be like Mr Huntingdon, or even like yourself?
- `test-other:1358` (1 word edits vs U24; utt WER 0.00% -> 12.50%):
  - U24: Cost em more, but they'd be respectable.
  - Q8 A24: Cost them more, but they'd be respectable.
- `test-other:1455` (1 word edits vs U24; utt WER 3.41% -> 4.55%):
  - U24: Sancho got up with pain enough in his bones and went after the innkeeper in the dark, and meeting the officer, who was looking to see what had become of his enemy, he said to him, Senor, whoever you are, do us the favor and kindness to give us a little rosemary, oil, salt, and white, for it is wanted to cure one of our best knights errant on earth, who lies on yonder bed, wounded by the hands of the enchanted moor that is in this inn.
  - Q8 A24: Sancho got up with pain enough in his bones and went after the innkeeper in the dark, in meeting the officer, who was looking to see what had become of his enemy, he said to him, Senor, whoever you are, do us the favor and kindness to give us a little rosemary, oil, salt, and white, for it is wanted to cure one of our best knights errant on earth, who lies on yonder bed, wounded by the hands of the enchanted moor that is in this inn.
- `test-other:2231` (1 word edits vs U24; utt WER 8.70% -> 13.04%):
  - U24: The residue of the material after digestion was hydrochloric acid and potassium chlorate may have to be examined for silver, lead and baryon.
  - Q8 A24: The residue of the material after digestion was hydrochloric acid and potassium chloride may have to be examined for silver, lead and baryon.
- `test-other:2425` (1 word edits vs U24; utt WER 5.00% -> 10.00%):
  - U24: The captain behaved perfectly well in this critical instant, commanding a dead silence in the closest attention to his orders.
  - Q8 A24: The captain behaved perfectly well in this critical incident, commanding a dead silence in the closest attention to his orders.
- `test-other:2813` (1 word edits vs U24; utt WER 4.35% -> 4.35%):
  - U24: The case of Lord Montnorris, of all those which were collected with so much industry, is the most flagrant and the least excusable.
  - Q8 A24: The case of Lord Montnoris, of all those which were collected with so much industry, is the most flagrant and the least excusable.

*(Full list including punctuation/case-only string diffs in `latency_sweep_summary.json` → `configs.Q8_A24`.)*

### Q8 A20 transcript differences vs U24 (37 utts, 62 word edits: 17 utts with word edits, 20 punctuation/case-only)
- `test-clean:172` (8 word edits vs U24; utt WER 5.77% -> 15.38%):
  - U24: She reflected how near she stood to the crisis which was to determine whether she was to be blessed or unhappy forever, and racked by the intensity of her emotions, she suddenly changed colour, her head dropped, and she fell forward in a swoon into the arms of the dismayed Estaphania.
  - Q8 A20: She reflected how near she stood to the crisis which was to determine whether she was to be blessed or unhappy for ever emotions, she suddenly changed colour, her head dropped and she fell forward in a swoon into the arms of the dismayed Estaphania.
- `test-clean:688` (2 word edits vs U24; utt WER 50.00% -> 37.50%):
  - U24: Lady Larksborough started suddenly and turned toward him.
  - Q8 A20: Lady Larksburgh started suddenly and turns toward him.
- `test-clean:1075` (1 word edits vs U24; utt WER 0.00% -> 4.76%):
  - U24: We look for that reward which eye hath not seen, nor ear heard, neither hath entered into the heart of man.
  - Q8 A20: We look for that reward which I hath not seen, nor ear heard, neither hath entered into the heart of man.
- `test-clean:1290` (12 word edits vs U24; utt WER 0.00% -> 52.17%):
  - U24: She screamed and shouted, too, with a terrific volume of sound, which, doubtless, caused the hearts of the fugitives to quake within them.
  - Q8 A20: She screamed and shouted too with a terrific volume of sound,
- `test-clean:1333` (1 word edits vs U24; utt WER 0.00% -> 4.17%):
  - U24: But Thel is like a faint cloud Kindled at the rising sun. I vanish from my pearly throne, And who shall find my place?
  - Q8 A20: But thou is like a faint cloud Kindled at the rising sun. I vanish from my pearly throne, And who shall find my place?
- `test-clean:1720` (1 word edits vs U24; utt WER 0.00% -> 2.22%):
  - U24: Idle and embittering finally to argue against his own dispassionate certitude that the commandment of love bade us not to love our neighbour as ourselves with the same amount and intensity of love, but to love him as ourselves with the same kind of love.
  - Q8 A20: Idle and embittering finally to argue against his own dispassionate certitude that the commandment of love bade us not to love our neighbor as ourselves with the same amount and intensity of love, but to love him as ourselves with the same kind of love.
- `test-clean:1849` (22 word edits vs U24; utt WER 9.30% -> 58.14%):
  - U24: In December 1888, mister W. J. Jencks read an interesting paper before the American Institute of Electrical Engineers on the six years of practical experience had up to that time with the meter, then more generally in use than any other.
  - Q8 A20: In December 1888, had up to that time with the meter, then more generally in use than any other.
- `test-clean:2064` (1 word edits vs U24; utt WER 33.33% -> 33.33%):
  - U24: E study medicine
  - Q8 A20: B. Study Medicine.
- `test-clean:2279` (1 word edits vs U24; utt WER 0.00% -> 5.88%):
  - U24: His tones rang pleasantly on Warrenton's ears, and forthwith a good fellowship was heralded between them.
  - Q8 A20: His tones rang pleasantly on Warrington's ears, and forthwith a good fellowship was heralded between them.
- `test-clean:2322` (1 word edits vs U24; utt WER 14.81% -> 14.81%):
  - U24: I couldn't shiver much, being bound so tight but when I'm loose I mean to have jest one good shiver to relieve my feelings.
  - Q8 A20: I couldn't shiver much being bound so tight, but when I'm loose I mean to have just one good shiver to relieve my feelings.
- `test-other:776` (1 word edits vs U24; utt WER 0.00% -> 5.88%):
  - U24: But tell me, should you wish your sons to be like mister Huntingdon, or even like yourself?
  - Q8 A20: But tell me, should you wish your sons to be like Mr Huntingdon, or even like yourself?
- `test-other:1455` (1 word edits vs U24; utt WER 3.41% -> 4.55%):
  - U24: Sancho got up with pain enough in his bones and went after the innkeeper in the dark, and meeting the officer, who was looking to see what had become of his enemy, he said to him, Senor, whoever you are, do us the favor and kindness to give us a little rosemary, oil, salt, and white, for it is wanted to cure one of our best knights errant on earth, who lies on yonder bed, wounded by the hands of the enchanted moor that is in this inn.
  - Q8 A20: Sancho got up with pain enough in his bones and went after the innkeeper in the dark, and meeting the officer, who was looking to see what had become of his enemy, he said to him, Senor, whoever you are, do us the favor and kindness to give us a little rosemary, oil, salt, and white, for it is wontered to cure one of our best knights errant on earth, who lies on yonder bed, wounded by the hands of the enchanted moor that is in this inn.
- `test-other:1649` (4 word edits vs U24; utt WER 0.00% -> 44.44%):
  - U24: When it was the seven hundred and eighteenth night,
  - Q8 A20: When it was the 71th night,
- `test-other:1940` (1 word edits vs U24; utt WER 0.00% -> 2.78%):
  - U24: Marius sent back the thirty louis to his aunt, with a respectful letter, in which he stated that he had sufficient means of subsistence and that he should be able thenceforth to supply all his needs.
  - Q8 A20: Maria sent back the thirty louis to his aunt, with a respectful letter, in which he stated that he had sufficient means of subsistence and that he should be able thenceforth to supply all his needs.
- `test-other:2231` (1 word edits vs U24; utt WER 8.70% -> 13.04%):
  - U24: The residue of the material after digestion was hydrochloric acid and potassium chlorate may have to be examined for silver, lead and baryon.
  - Q8 A20: The residue of the material after digestion was hydrochloric acid and potassium chloride may have to be examined for silver, lead and baryon.
- `test-other:2425` (3 word edits vs U24; utt WER 5.00% -> 20.00%):
  - U24: The captain behaved perfectly well in this critical instant, commanding a dead silence in the closest attention to his orders.
  - Q8 A20: The captain behavedly well in this critical incident, commanding a dead silence in the closest attention to his orders.
- `test-other:2813` (1 word edits vs U24; utt WER 4.35% -> 4.35%):
  - U24: The case of Lord Montnorris, of all those which were collected with so much industry, is the most flagrant and the least excusable.
  - Q8 A20: The case of Lord Montnoris, of all those which were collected with so much industry, is the most flagrant and the least excusable.

*(Full list including punctuation/case-only string diffs in `latency_sweep_summary.json` → `configs.Q8_A20`.)*

## 4. Long-clip robustness (known-7 + 20 out-of-set long clips)

| Config | collapsed | truncated | degraded (non-collapsed WER>=20%) | new collapses vs U24 | clean rescues vs U24 | still collapsed (both) | clean transcript diffs vs U24 |
|---|---:|---:|---|---|---|---|---:|
| U24 baseline | 2/27 | 2/27 | 0 (none) | none | none | known:1455, test-clean_long:1790 | 0 |
| Q16 A20 | 1/27 | 1/27 | 0 (none) | none | test-clean_long:1790 | known:1455 | 10 |
| Q16 A22 | 1/27 | 0/27 | 1 (known:1455) | known:1533 | test-clean_long:1790 | none | 9 |
| Q12 A24 | 1/27 | 1/27 | 1 (test-clean_long:1790) | none | none | known:1455 | 12 |
| Q8 A24 | 5/27 | 5/27 | 0 (none) | known:567, known:1533, test-other_long:2285 | none | known:1455, test-clean_long:1790 | 8 |
| Q8 A20 | 5/27 | 5/27 | 0 (none) | test-other_long:173, test-other_long:354, test-other_long:1406, test-other_long:2285 | known:1455 | test-clean_long:1790 | 7 |

Collapse rule (offline, no detector/fallback active): >=2 trailing speech-active zero-token chunks, or Z_K2 online pattern (2 consecutive speech-active zero-token chunks after >=3 tokens), or utt WER >=30% (when whole-file WER <20%) / >=50%. `truncated` = zero-token speech-active run condition only. `degraded` = not collapsed but WER >=20% while whole-file WER <15% (e.g. insertion-loop partial recoveries); a clean rescue requires non-collapsed, non-degraded. `still collapsed (both)` includes baseline U24's known collapses; `new collapses` is the key robustness metric.

### Per-clip long results (all 27 clips)

| Clip | dur s | U24 WER | Q16 A20 WER (collapse) | Q16 A22 WER (collapse) | Q12 A24 WER (collapse) | Q8 A24 WER (collapse) | Q8 A20 WER (collapse) |
|---|---|---|---|---|---|---|---|
| `known:258` | 16.04 | 0.0% | 0.0% [99] | 0.0% [101] | 0.0% [99] | 0.0% [99] | 0.0% [99] |
| `known:567` | 20.00 | 0.0% | 0.0% [117] | 5.9% [114] | 0.0% [116] | 29.4% **NEW** [83] | 0.0% [117] |
| `known:1008` | 15.06 | 2.3% | 2.3% [69] | 2.3% [69] | 2.3% [69] | 2.3% [69] | 2.3% [67] |
| `known:1029` | 10.81 | 16.7% | 16.7% [64] | 16.7% [64] | 16.7% [64] | 16.7% [64] | 16.7% [64] |
| `known:1455` | 21.25 | 63.3% COLL | 55.1% COLL [52] | 20.4% DEG [118] | 55.1% COLL [52] | 22.4% COLL [80] | 2.0% RESCUE [105] |
| `known:1533` | 10.25 | 0.0% | 0.0% [46] | 33.3% **NEW** [30] | 0.0% [46] | 29.2% **NEW** [32] | 4.2% [47] |
| `known:1701` | 10.89 | 0.0% | 0.0% [57] | 0.0% [58] | 0.0% [57] | 0.0% [58] | 0.0% [57] |
| `test-clean_long:1` | 14.22 | 0.0% | 0.0% [88] | 0.0% [88] | 0.0% [88] | 0.0% [88] | 0.0% [88] |
| `test-clean_long:130` | 10.20 | 0.0% | 0.0% [58] | 0.0% [58] | 0.0% [58] | 0.0% [58] | 0.0% [58] |
| `test-clean_long:245` | 11.39 | 10.0% | 10.0% [60] | 10.0% [60] | 10.0% [63] | 6.7% [64] | 10.0% [60] |
| `test-clean_long:319` | 16.26 | 5.6% | 5.6% [86] | 5.6% [86] | 5.6% [80] | 5.6% [85] | 5.6% [80] |
| `test-clean_long:464` | 11.26 | 0.0% | 0.0% [68] | 0.0% [68] | 0.0% [67] | 0.0% [67] | 0.0% [68] |
| `test-clean_long:550` | 21.50 | 3.0% | 3.0% [133] | 3.0% [135] | 3.0% [131] | 3.0% [134] | 3.0% [134] |
| `test-clean_long:686` | 15.74 | 1.9% | 1.9% [105] | 1.9% [105] | 1.9% [104] | 1.9% [105] | 1.9% [105] |
| `test-clean_long:1286` | 20.56 | 0.0% | 0.0% [111] | 0.0% [111] | 0.0% [111] | 0.0% [111] | 0.0% [111] |
| `test-clean_long:1705` | 20.38 | 0.0% | 0.0% [110] | 0.0% [110] | 0.0% [110] | 0.0% [110] | 0.0% [110] |
| `test-clean_long:1790` | 13.93 | 65.6% COLL | 0.0% RESCUE [75] | 0.0% RESCUE [75] | 28.1% DEG [92] | 0.0% COLL [74] | 65.6% COLL [32] |
| `test-other_long:8` | 14.73 | 2.0% | 2.0% [103] | 2.0% [103] | 2.0% [103] | 2.0% [103] | 2.0% [103] |
| `test-other_long:173` | 15.15 | 0.0% | 0.0% [74] | 0.0% [74] | 0.0% [71] | 0.0% [74] | 19.5% **NEW** [63] |
| `test-other_long:284` | 9.79 | 0.0% | 0.0% [41] | 0.0% [41] | 0.0% [42] | 0.0% [42] | 0.0% [41] |
| `test-other_long:354` | 13.53 | 10.0% | 5.0% [78] | 5.0% [79] | 5.0% [78] | 5.0% [83] | 5.0% **NEW** [78] |
| `test-other_long:509` | 18.30 | 2.1% | 2.1% [98] | 2.1% [98] | 2.1% [98] | 0.0% [98] | 2.1% [98] |
| `test-other_long:595` | 13.86 | 2.2% | 2.2% [87] | 4.4% [87] | 2.2% [88] | 2.2% [88] | 2.2% [88] |
| `test-other_long:678` | 18.33 | 5.1% | 5.1% [83] | 5.1% [82] | 5.1% [83] | 5.1% [83] | 5.1% [82] |
| `test-other_long:1406` | 16.46 | 0.0% | 0.0% [89] | 0.0% [89] | 0.0% [89] | 2.1% [89] | 19.1% **NEW** [71] |
| `test-other_long:1586` | 29.52 | 3.7% | 3.7% [192] | 3.7% [193] | 3.7% [193] | 3.7% [193] | 4.9% [193] |
| `test-other_long:2285` | 12.31 | 10.3% | 6.9% [63] | 6.9% [64] | 13.8% [64] | 20.7% **NEW** [58] | 20.7% **NEW** [57] |

### Long transcript changes (non-collapsed clips)
**Q16 A20**: 10 clean-clip transcript diffs vs U24, 1 collapsed, 0 new collapses, 1 rescues.
- `known:1701` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-clean_long:130` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-clean_long:550` (0 word edits; utt WER 2.99% -> 2.99%)
- `test-other_long:173` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-other_long:284` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-other_long:354` (2 word edits; utt WER 10.00% -> 5.00%)
- `test-other_long:595` (0 word edits; utt WER 2.22% -> 2.22%)
- `test-other_long:678` (0 word edits; utt WER 5.13% -> 5.13%)
- `test-other_long:1586` (0 word edits; utt WER 3.70% -> 3.70%)
- `test-other_long:2285` (1 word edits; utt WER 10.34% -> 6.90%)
- RESCUE `test-clean_long:1790`: WER 0.0%, tokens 75, chunks [7, 7, 8, 9, 1, 7, 8, 8, 9, 6, 5]

**Q16 A22**: 9 clean-clip transcript diffs vs U24, 1 collapsed, 1 new collapses, 1 rescues.
- `known:258` (0 word edits; utt WER 0.00% -> 0.00%)
- `known:567` (3 word edits; utt WER 0.00% -> 5.88%)
- `test-clean_long:130` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-clean_long:550` (0 word edits; utt WER 2.99% -> 2.99%)
- `test-other_long:284` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-other_long:354` (2 word edits; utt WER 10.00% -> 5.00%)
- `test-other_long:595` (1 word edits; utt WER 2.22% -> 4.44%)
- `test-other_long:678` (0 word edits; utt WER 5.13% -> 5.13%)
- `test-other_long:2285` (2 word edits; utt WER 10.34% -> 6.90%)
- NEW COLLAPSE `known:1533`: WER 33.3%, tokens 30, chunks [4, 1, 0, 4, 8, 3, 5, 5, 0], reasons ['WER=0.333']
- DEGRADED `known:1455`: WER 20.4%, tokens 118, chunks [8, 3, 9, 3, 7, 8, 17, 7, 7, 6, 6, 8, 7, 8, 5, 7, 2], reasons ['DEGRADED_WER=0.204']
- RESCUE `test-clean_long:1790`: WER 0.0%, tokens 75, chunks [7, 7, 8, 8, 2, 7, 8, 8, 9, 6, 5]

**Q12 A24**: 12 clean-clip transcript diffs vs U24, 1 collapsed, 0 new collapses, 0 rescues.
- `known:567` (0 word edits; utt WER 0.00% -> 0.00%)
- `known:1701` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-clean_long:130` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-clean_long:245` (0 word edits; utt WER 10.00% -> 10.00%)
- `test-clean_long:319` (1 word edits; utt WER 5.56% -> 5.56%)
- `test-clean_long:464` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-clean_long:550` (0 word edits; utt WER 2.99% -> 2.99%)
- `test-clean_long:686` (0 word edits; utt WER 1.89% -> 1.89%)
- `test-other_long:173` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-other_long:354` (2 word edits; utt WER 10.00% -> 5.00%)
- `test-other_long:678` (0 word edits; utt WER 5.13% -> 5.13%)
- `test-other_long:2285` (1 word edits; utt WER 10.34% -> 13.79%)
- DEGRADED `test-clean_long:1790`: WER 28.1%, tokens 92, chunks [5, 5, 6, 6, 7, 2, 19, 6, 6, 7, 5, 7, 6, 5, 0], reasons ['DEGRADED_WER=0.281']

**Q8 A24**: 8 clean-clip transcript diffs vs U24, 5 collapsed, 3 new collapses, 0 rescues.
- `known:258` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-clean_long:245` (1 word edits; utt WER 10.00% -> 6.67%)
- `test-clean_long:319` (1 word edits; utt WER 5.56% -> 5.56%)
- `test-clean_long:464` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-other_long:354` (2 word edits; utt WER 10.00% -> 5.00%)
- `test-other_long:509` (1 word edits; utt WER 2.08% -> 0.00%)
- `test-other_long:678` (0 word edits; utt WER 5.13% -> 5.13%)
- `test-other_long:1406` (1 word edits; utt WER 0.00% -> 2.13%)
- NEW COLLAPSE `known:567`: WER 29.4%, tokens 83, chunks [2, 3, 5, 4, 4, 3, 4, 4, 5, 4, 4, 3, 5, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 4, 3, 4, 5, 4, 4, 5, 0], reasons ['Z_K2_speech_zero_pair']
- NEW COLLAPSE `known:1533`: WER 29.2%, tokens 32, chunks [1, 3, 2, 3, 4, 5, 3, 0, 0, 0, 0, 1, 4, 1, 3, 2, 0], reasons ['Z_K2_speech_zero_pair']
- NEW COLLAPSE `test-other_long:2285`: WER 20.7%, tokens 58, chunks [2, 2, 6, 5, 5, 1, 3, 5, 4, 2, 3, 4, 5, 3, 4, 3, 1, 0, 0, 0], reasons ['trailing_speech_zero_run=3', 'Z_K2_speech_zero_pair']

**Q8 A20**: 7 clean-clip transcript diffs vs U24, 5 collapsed, 4 new collapses, 1 rescues.
- `known:1008` (0 word edits; utt WER 2.33% -> 2.33%)
- `known:1533` (1 word edits; utt WER 0.00% -> 4.17%)
- `known:1701` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-clean_long:319` (1 word edits; utt WER 5.56% -> 5.56%)
- `test-other_long:284` (0 word edits; utt WER 0.00% -> 0.00%)
- `test-other_long:678` (0 word edits; utt WER 5.13% -> 5.13%)
- `test-other_long:1586` (1 word edits; utt WER 3.70% -> 4.94%)
- NEW COLLAPSE `test-other_long:173`: WER 19.5%, tokens 63, chunks [1, 3, 3, 4, 4, 5, 2, 4, 3, 3, 3, 5, 3, 4, 4, 3, 3, 3, 3, 0, 0, 0, 0, 0], reasons ['Z_K2_speech_zero_pair']
- NEW COLLAPSE `test-other_long:354`: WER 5.0%, tokens 78, chunks [2, 5, 3, 4, 5, 3, 6, 4, 4, 3, 0, 0, 5, 4, 4, 5, 5, 5, 5, 4, 2, 0], reasons ['Z_K2_speech_zero_pair']
- NEW COLLAPSE `test-other_long:1406`: WER 19.1%, tokens 71, chunks [1, 5, 5, 6, 3, 4, 4, 5, 2, 4, 4, 2, 4, 3, 3, 2, 3, 3, 4, 3, 1, 0, 0, 0, 0, 0], reasons ['Z_K2_speech_zero_pair']
- NEW COLLAPSE `test-other_long:2285`: WER 20.7%, tokens 57, chunks [1, 3, 7, 4, 5, 1, 3, 4, 4, 2, 3, 4, 5, 3, 4, 3, 1, 0, 0, 0], reasons ['trailing_speech_zero_run=3', 'Z_K2_speech_zero_pair']
- RESCUE `known:1455`: WER 2.0%, tokens 105, chunks [2, 6, 1, 2, 4, 4, 3, 1, 3, 4, 4, 4, 2, 2, 4, 3, 5, 2, 2, 4, 2, 4, 4, 4, 5, 2, 3, 5, 3, 2, 4, 3, 2, 0]

## 5. Latency, pacing and throughput

Theoretical token lag range (window end minus frame end) is `[A*0.08, (A+Q-1)*0.08]` s + processing; first-token audio wait is `(Q+A)*0.08` s (continuous arrival) or `Q*0.08*ceil((Q+A)/Q)` s (burst blocks of Q frames). Fresh measured enc_ms uses ORT session.run only. Paced lag/first-token simulation uses per-chunk wall time (enc + TDT decode + Python KV/mel-buffer overhead) under continuous 1x arrival and under burst arrivals every Q frames (8Q mel frames per burst), sequential processing (no parallel chunk execution), no backlog drops.

| Config | cadence s | E/Q | enc RTF | e2e RTF | chunk ms mean / p50 / p95 / max | ORT enc ms mean | py ms mean | TDT dec ms mean | window lag p50 / p95 | paced cont lag p50 / p95 (mean) | paced burst lag p50 / p95 | first-token cont p50 / mean / p95 | first-token burst p50 / mean | worst burst backlog s |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|---|---|---:|
| U24 baseline | 1.28 | 2.50 | 0.2028 | 0.2111 | 237.1 / 258.6 / 322.2 / 671.4 | 237.1 | 5.0 | 4.65 | 2.25 / 3.05 | 2.52 / 3.33 (2.40) | 3.21 / 3.98 | 3.46 / 3.30 / 3.53 | 4.10 / 3.95 | 1.17 |
| Q16 A20 | 1.28 | 2.25 | 0.2334 | 0.2433 | 272.9 / 271.9 / 402.0 / 2086.8 | 272.9 | 5.5 | 6.10 | 1.99 / 2.73 | 2.29 / 3.06 (2.22) | 3.24 / 4.03 | 3.16 / 3.07 / 3.28 | 4.12 / 3.97 | 2.18 |
| Q16 A22 | 1.28 | 2.38 | 0.2890 | 0.2995 | 338.0 / 293.8 / 640.1 / 4258.7 | 338.0 | 4.6 | 7.52 | 2.09 / 2.89 | 2.50 / 3.38 (2.46) | 3.32 / 4.20 | 3.33 / 3.28 / 3.52 | 4.14 / 4.05 | 7.74 |
| Q12 A24 | 0.96 | 3.00 | 0.3154 | 0.3256 | 282.8 / 279.8 / 430.4 / 1549.8 | 282.8 | 4.1 | 5.07 | 2.17 / 2.73 | 2.49 / 3.10 (2.38) | 2.57 / 3.11 | 3.16 / 3.08 / 3.31 | 3.16 / 3.15 | 2.14 |
| Q8 A24 | 0.64 | 4.00 | 0.4278 | 0.4410 | 260.9 / 242.9 / 468.3 / 1491.5 | 260.9 | 4.2 | 3.74 | 2.09 / 2.49 | 2.38 / 2.86 (2.30) | 2.40 / 2.87 | 2.80 / 2.79 / 2.97 | 2.80 / 2.83 | 4.79 |
| Q8 A20 | 0.64 | 3.50 | 0.3977 | 0.4102 | 242.5 / 217.7 / 402.6 / 2756.7 | 242.5 | 3.7 | 3.86 | 1.77 / 2.17 | 2.05 / 2.72 (2.04) | 2.38 / 3.04 | 2.45 / 2.50 / 2.69 | 2.77 / 2.82 | 3.44 |

First-token mean includes short utterances whose audio ends before the full lookahead window is available, so those commit their first token earlier; p50 is the representative steady-state first-token latency. Window-lag p50/p95 is the intrinsic commit lag (`audio_ready_s - t_s`); paced columns add real processing time and arrival grid.

| Config | theory lag range s | theory first audio wait s | window lag mean / max | diff vs U24 enc RTF | diff vs U24 chunk mean ms | chunk count (Libri90) |
|---|---|---:|---|---:|---:|---:|
| U24 baseline | [1.92, 3.12] | 3.20 | 2.25 / 3.05 (p50/p95) | +0.0000 (+0%) | +0.0 ms (+0%) | 536 |
| Q16 A20 | [1.60, 2.80] | 2.88 | 1.99 / 2.73 (p50/p95) | +0.0306 (+15%) | +35.8 ms (+15%) | 536 |
| Q16 A22 | [1.76, 2.96] | 3.04 | 2.09 / 2.89 (p50/p95) | +0.0862 (+43%) | +100.9 ms (+43%) | 536 |
| Q12 A24 | [1.92, 2.80] | 2.88 | 2.17 / 2.73 (p50/p95) | +0.1126 (+56%) | +45.7 ms (+19%) | 699 |
| Q8 A24 | [1.92, 2.48] | 2.56 | 2.09 / 2.49 (p50/p95) | +0.2250 (+111%) | +23.7 ms (+10%) | 1028 |
| Q8 A20 | [1.60, 2.16] | 2.24 | 1.77 / 2.17 (p50/p95) | +0.1949 (+96%) | +5.4 ms (+2%) | 1028 |

### Host contention and spike-trimmed timing (Libri 90)

The host showed contention spikes during some runs (chunk ORT time >1 s). Raw values are in the main table; the table below excludes chunks with ORT enc_ms > 1000 ms from the RTF/mean/p95 so compute scaling is comparable. p50 is naturally robust to spikes.

| Config | raw enc RTF | trimmed enc RTF (<=1s chunks) | raw chunk mean / p95 ms | trimmed chunk mean / p50 / p95 ms | spikes >1s (of chunks) |
|---|---:|---:|---|---|---:|
| U24 baseline | 0.2028 | 0.2028 | 237.1 / 322.2 | 237.1 / 258.6 / 322.2 | 0 / 536 |
| Q16 A20 | 0.2334 | 0.2263 | 272.9 / 402.0 | 266.1 / 271.6 / 397.8 | 3 / 536 |
| Q16 A22 | 0.2890 | 0.2564 | 338.0 / 640.1 | 306.1 / 292.6 / 559.5 | 11 / 536 |
| Q12 A24 | 0.3154 | 0.3084 | 282.8 / 430.4 | 277.7 / 279.4 / 425.7 | 3 / 699 |
| Q8 A24 | 0.4278 | 0.4094 | 260.9 / 468.3 | 251.8 / 242.6 / 438.5 | 9 / 1028 |
| Q8 A20 | 0.3977 | 0.3733 | 242.5 / 402.6 | 229.6 / 216.8 / 387.7 | 9 / 1028 |

## 6. Relative compute timing matrix (interleaved, 2 fixed long clips)

Clips: test-clean:258 (16.04s), test-other:1586 (29.52s) (2 interleaved passes per Q group, same encoder session per Q). Unlike the long Libri runs, configs within each Q group are measured back-to-back in one session so relative ORT cost is comparable; Q groups are built/measured sequentially so absolute host load can still drift.

| Config | Q | A | E | pass RTFs | mean enc RTF | vs U24 | enc ms/chunk mean | mean e2e RTF | chunks |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| U24 baseline | 16 | 24 | 40 | 0.2628 (p50 331ms), 0.2599 (p50 324ms) | 0.2613 | +0.0% | 321.9 | 0.2673 | 37 |
| Q16 A20 | 16 | 20 | 36 | 0.4135 (p50 345ms), 0.4608 (p50 408ms) | 0.4371 | +67.3% | 538.4 | 0.4466 | 37 |
| Q16 A22 | 16 | 22 | 38 | 0.2772 (p50 324ms), 0.2453 (p50 304ms) | 0.2612 | -0.0% | 321.8 | 0.2666 | 37 |
| Q12 A24 | 12 | 24 | 36 | 0.3371 (p50 304ms), 0.3494 (p50 284ms) | 0.3432 | +31.3% | 325.9 | 0.3491 | 48 |
| Q8 A24 | 8 | 24 | 32 | 0.6427 (p50 351ms), 0.5731 (p50 327ms) | 0.6079 | +132.6% | 379.4 | 0.6174 | 73 |
| Q8 A20 | 8 | 20 | 28 | 0.5213 (p50 310ms), 0.5935 (p50 318ms) | 0.5574 | +113.3% | 347.9 | 0.5665 | 73 |

Interpretation: host contention contaminated the Q16 A20 passes (mean 509/567 ms per chunk, p50 345/409 ms vs U24 p50 324-331 ms), so the +67% RTF there is not a real algorithmic cost; on the 27-clip long run its spike-trimmed RTF was 0.247 vs U24 0.256 (~-3%). Q16 A22 tracked U24 in this matrix (passes 0.277/0.245 vs 0.263/0.260; p50 304-324 vs 324-331 ms). For fixed Q=16, trimming A from 24 to 22/20 reduces E from 40 to 38/36, so the expected ORT saving at equal chunk count is only ~5%/~10% (and shape-specific ORT behavior can eat into it; E=36 chunks did not run noticeably faster than E=40 chunks in the Libri runs). Q12 (48 vs 37 chunks, +31% RTF) and Q8 (73 chunks, +113% to +133% RTF) are genuinely more expensive per audio-second because more chunks/recompute (E/Q 3.0 / 4.0, i.e. at least ~20%/~60% more ORT work before host-load inflation) outweigh the smaller E; their relative Q12-vs-Q8 ordering is noisy under host load.

## 7. Libri 180 confirmation (optional)

Stored fixed-U24 reference (`stateful_fix/fixed_eval_l128.json` P4_libri180): clean **2.46% / 0.96%**, other **3.31% / 1.54%**. Transcript diffs below are against the fresh U24 baseline if present in the run, else against stored P4 U24 transcripts.

| Config | clean WER/CER | other WER/CER | dWER clean/other vs U24 | diff utts clean+other (word edits) | enc RTF | chunk ms mean / p95 | window lag p50/p95 | first-token p50 cont / burst |
|---|---|---|---|---|---:|---|---|---|
| Q16 A20 | 2.72% / 1.03% | 3.97% / 2.20% | +0.26 / +0.66 pp | 64 (41) | 0.2495 | 293.1 / 534.5 | 1.93/2.73 | 3.16 / 4.13 |

- Q16 A20 breakdown vs U24: clean 39 string diffs / 21 word edits (11 word-edit utts of 120); other 25 string diffs / 20 word edits (12 word-edit utts of 60).

**Q16 A20 Libri 180 transcript differences vs U24 (64 utts, 41 word edits: 23 utts with word edits, 41 punctuation/case-only):**
- `test-clean:168` (5 word edits; utt WER 0.00% -> 5.95%):
  - U24: So persuasive were her entreaties, and so strong her assurances that no harm whatever could result to them from the information she sought, they were induced to confess that one summer's night, the same she had mentioned, themselves and another friend being out on a stroll with Rodolfo, they had been concerned in the abduction of a girl whom Rodolfo carried off, whilst the rest of them detained her family, who made a great outcry and would have defended her if they could.
  - Q16 A20: So persuasive were her entreaties, that no harm whatever could result to them from the information she sought, they were induced to confess that one summer's night, the same she had mentioned, themselves and another friend being out on a stroll with Rodolfo, they had been concerned in the abduction of a girl whom Rodolfo carried off, whilst the rest of them detained her family, who made a great outcry and would have defended her if they could.
- `test-other:1200` (5 word edits; utt WER 2.50% -> 15.00%):
  - U24: and look at Charles Second, and Louis fourteen, and Louis fifteen, and James Second, and Edward Second, and Richard Third, and forty more, besides all them Saxon heptarchies that used to rip around so in old times and raise cane.
  - Q16 A20: And look at Charles II, and Louis XIV, and Louis 15, and James II, and Edward II, and Richard Third, and forty more, besides all them Saxon heptarchies that used to rip around so in old times and raise cane.
- `test-clean:1449` (4 word edits; utt WER 2.78% -> 13.89%):
  - U24: If any still retained rancour against him in his present condition, they passed in silence, while his well-wishers, more generous than prudent, accompanied his march with tears, with acclamations, and with prayers for his safety.
  - Q16 A20: If any still retained rancour against him in his present condition, they passed in silence, and the family was well-wishers, more generous than prudent, accompanied his march with tears, with acclamations, and with prayers for his safety.
- `test-clean:378` (3 word edits; utt WER 22.22% -> 5.56%):
  - U24: January and February of 1837 had passed away, and still there was no reply from the Southey.
  - Q16 A20: January and February of eighteen thirty seven had passed away, and still there was no reply from the Southey.
- `test-other:240` (3 word edits; utt WER 11.11% -> 33.33%):
  - U24: O Lacrima Christi it is of the best grape
  - Q16 A20: Oh, Lacqurima Christie It is of the best grape.
- `test-clean:1470` (2 word edits; utt WER 20.00% -> 15.00%):
  - U24: It engenders a whole world La Pigre, for which red theft, and a hell la Pegrine for which red hunger,
  - Q16 A20: It engenders a whole world La Pegre, for which red theft and a hell la Pagrine for which red hunger
- `test-other:1776` (2 word edits; utt WER 10.00% -> 5.00%):
  - U24: A Fauchon, whatever his anguish, offered a drink, but he did not explain himself on one point who was to pay?
  - Q16 A20: Afauchuvant, whatever his anguish, offered a drink, but he did not explain himself on one point who was to pay?
- `test-other:2400` (2 word edits; utt WER 5.26% -> 15.79%):
  - U24: Moses in the home of the Mindian priest was brought into direct and constant contact with the Jehovah worship.
  - Q16 A20: Hose is in the home of the Mindian priest, was brought into direct and constant contact with the Jehovah worship.
- `test-clean:357` (1 word edits; utt WER 5.26% -> 10.53%):
  - U24: No, sir, he isn't. He's gone to Rossiter to see mister West, the factor, about the wool.
  - Q16 A20: No, sir, he isn't. He's gone to Rossiter to see Mr. West, the factor, about the wool.
- `test-clean:735` (1 word edits; utt WER 8.33% -> 4.17%):
  - U24: The Honorable Charles Smith, Miss Sarah's brother, was walking swiftly uptown from Mr. Easterly's Wall Street office and his face was pale.
  - Q16 A20: The Hon. Charles Smith, Miss Sarah's brother, was walking swiftly uptown from Mr. Easterly's Wall Street office and his face was pale.
- `test-clean:966` (1 word edits; utt WER 6.25% -> 12.50%):
  - U24: So I lived, and now I am your tooth thrall. Well, it is the luck of war.
  - Q16 A20: So I lived, and now I'm your tooth thrall. Well, it is the luck of war.
- `test-clean:1386` (1 word edits; utt WER 4.76% -> 9.52%):
  - U24: Now Delia contrived to obtain a great influence and ascendancy over the minds of the children by means of these dolls.
  - Q16 A20: Now Gelia contrived to obtain a great influence and ascendancy over the minds of the children by means of these dolls.
- `test-clean:1512` (1 word edits; utt WER 0.00% -> 10.00%):
  - U24: The earth is not devoid of resemblance to a jail.
  - Q16 A20: The earth is not devoid of resemblance to a jaol.
- `test-clean:1953` (1 word edits; utt WER 7.14% -> 0.00%):
  - U24: I had to read it over, as the text must be absolutely correct.
  - Q16 A20: I had to read it over carefully, as the text must be absolutely correct.
- `test-clean:2331` (1 word edits; utt WER 14.29% -> 10.71%):
  - U24: Now then, let's enter the city and enjoy the great feast that's being cooked. I'm nearly starving myself, for this conquering kingdoms is hard work.
  - Q16 A20: Now then, let's enter the city and enjoy the great feast that's being cooked. I'm nearly starved myself, for this conquering kingdoms is hard work.
- `test-other:432` (1 word edits; utt WER 6.67% -> 0.00%):
  - U24: A man, wishing to go to a certain place, come to where the road divides.
  - Q16 A20: A man wishing to go to a certain place comes to where the road divides.
- `test-other:1152` (1 word edits; utt WER 14.29% -> 9.52%):
  - U24: They give a glance at one another, and nodded their heads as much as to say Would da tell you?
  - Q16 A20: They give a glance at one another, and nodded their heads as much as to say What da tell you?
- `test-other:1488` (1 word edits; utt WER 0.00% -> 3.57%):
  - U24: So far it has been used mostly for garnishment of other dishes, and it is only recently that the Hof Brau has been making a specialty of them.
  - Q16 A20: So far it has been used mostly for garnishment of other dishes, and it is only recently that the Hulf Brau has been making a specialty of them.
- `test-other:1536` (1 word edits; utt WER 11.11% -> 0.00%):
  - U24: And now, inquired the fool, seest thou nothing now?
  - Q16 A20: And now, inquired the foal, seest thou nothing now?
- `test-other:1968` (1 word edits; utt WER 0.00% -> 14.29%):
  - U24: Improvident and self indulgent were his words.
  - Q16 A20: Improvent and self-indulgent were his words.
- ... plus 3 more word-edit utts in `latency_sweep_summary.json` / `libri180_results.json`.


## 8. Profile: where the chunk time goes (U24 baseline, threads=2)

Profile clips: test-clean:0, test-clean:258, test-clean:1008, test-clean:1455, test-other:0, test-other:2813; 54 chunks total (42 full chunks with live KV replica timing).

| Component | ms/chunk mean | p50 | p95 | share of wall |
|---|---:|---:|---:|---:|
| ORT session.run (`enc_s`) | 287.60 | 289.43 | 365.83 | 94.8% |
| TDT decode (`dec_s`, dec+joiner ORT) | 4.80 | 4.11 | 9.73 | 1.6% |
| Python overhead total (outer wall - enc - dec) | 10.96 | 10.44 | 25.05 | 3.6% |
|   of which KV slice + ascontiguousarray (live replica, coarse 10 ms bins) | 6.19 | 10.00 | 10.00 | 2.0% |
| Total chunk wall (enc + dec + Python) | 303.36 | 305.21 | 377.39 | 100.0% |

KV cache output volume (24 layers, K+V float32):
- Graph outputs `present_key/value` for `T_total = past + E` (up to 168 frames): mean **21.69 MB/chunk** over all profile chunks, **22.09 MB** at steady state (max 33.03 MB at T_total=168).
- Runner slice+`np.ascontiguousarray` copy (last W=128 of past+core): mean **16.78 MB/chunk** all chunks, **16.48 MB** on full chunks (25.17 MB at W=128). Lookahead KV beyond core and old cached KV beyond W are dropped without copying.
- Live KV replica on the real chunk outputs: **6.19 ms/chunk mean** (p50 10.00, p95 10.00); this is ~2.0% of chunk wall time.

KV copy cost model from synthetic microbenchmark (rows with T_total>=144 actually copy 128 frames = 25.17 MB; the T_total<=128 rows are full-slice no-copy controls): **0.283 ms per copied MB** → **7.12 ms** per full W=128 copy (measured 6.42-8.63 ms). Live replica on the profile chunks (full chunks ~10 ms, mean 6.19 ms including early smaller chunks) agrees.

Synthetic KV copy microbenchmark table (T_total<=128 rows: keep=T_total, slice is whole array → no copy; T_total>=144 rows: keep W=128, real copy):

| T_total (frames) | K+V output MB | copied MB (W=128) | copy ms median |
|---:|---:|---:|---:|
| 32 | 6.29 | 6.29 | 0.04 |
| 48 | 9.44 | 9.44 | 0.03 |
| 64 | 12.58 | 12.58 | 0.02 |
| 80 | 15.73 | 15.73 | 0.02 |
| 96 | 18.87 | 18.87 | 0.02 |
| 112 | 22.02 | 22.02 | 0.02 |
| 128 | 25.17 | 25.17 | 0.04 |
| 144 | 28.31 | 25.17 | 6.62 |
| 152 | 29.88 | 25.17 | 6.42 |
| 156 | 30.67 | 25.17 | 6.52 |
| 160 | 31.46 | 25.17 | 6.53 |
| 164 | 32.24 | 25.17 | 7.12 |
| 166 | 32.64 | 25.17 | 7.97 |
| 168 | 33.03 | 25.17 | 8.63 |

| Config | chunks (Libri90) | KV output MB/chunk | KV copied MB/chunk | total KV copied MB | est. KV copy s (RTF) | in-graph bounded-W output would save |
|---|---:|---:|---:|---:|---|---|
| U24 baseline | 536 | 16.36 | 12.67 | 6790 | 1.92s (0.0031) | eliminate 1.92s copy (0.0031 RTF), 22.6% of KV output bytes |
| Q16 A20 | 536 | 15.88 | 12.67 | 6790 | 1.92s (0.0031) | eliminate 1.92s copy (0.0031 RTF), 20.3% of KV output bytes |
| Q16 A22 | 536 | 16.12 | 12.67 | 6790 | 1.92s (0.0031) | eliminate 1.92s copy (0.0031 RTF), 21.4% of KV output bytes |
| Q12 A24 | 699 | 16.11 | 12.32 | 8610 | 2.43s (0.0039) | eliminate 2.43s copy (0.0039 RTF), 23.5% of KV output bytes |
| Q8 A24 | 1028 | 15.82 | 11.94 | 12279 | 3.47s (0.0055) | eliminate 3.47s copy (0.0055 RTF), 24.5% of KV output bytes |
| Q8 A20 | 1028 | 15.29 | 11.94 | 12279 | 3.47s (0.0055) | eliminate 3.47s copy (0.0055 RTF), 21.9% of KV output bytes |

Interpretation: ORT session.run dominates (~94-96% of chunk wall; ~96% with TDT decode). Python overhead is ~2-4% of wall time; the KV slice+`ascontiguousarray` copy is the largest Python-side component (~6 ms/chunk mean incl. early small chunks, ~7-10 ms on full W=128 chunks), and it grows with chunk count per audio-second (Q=8 roughly doubles copies: 6.8 GB copied on Libri90 for U24 vs 12.3 GB for Q8_A24; Q=12 8.6 GB). Moving the W-bound slice into the graph (bounded output = last W frames of past+core) would remove that Python copy (~1.9 s total / 0.003 RTF on Libri90 for U24; ~3.5 s / 0.0055 RTF for Q8) and cut KV output bytes by ~20-25% (8.8→6.8 GB U24; 16.3→12.3 GB Q8), i.e. a few ms per chunk, but ORT attention/FFN compute remains the dominant cost. The bool attention mask input is tiny (<0.1 MB/chunk); masking itself is negligible.

Mel frontend / normalization (CPU, same clips):

| Clip | dur s | offline raw_logmel ms | norm_pop ms | raw+norm ms per 1.28s chunk | streaming mel+running_norm ms | streaming ms per 1.28s chunk |
|---|---:|---:|---:|---:|---:|---:|
| `test-clean:0` | 3.50 | 6.65 | 0.591 | 2.64 | 23.14 | 8.45 |
| `test-clean:258` | 16.04 | 54.97 | 2.014 | 4.55 | 107.46 | 8.58 |
| `test-clean:1008` | 15.06 | 55.47 | 1.572 | 4.85 | 89.30 | 7.59 |
| `test-clean:1455` | 21.25 | 53.83 | 3.765 | 3.47 | 150.82 | 9.08 |
| `test-other:0` | 2.10 | 3.67 | 0.336 | 2.45 | 12.37 | 7.56 |
| `test-other:2813` | 8.55 | 19.93 | 0.575 | 3.07 | 47.27 | 7.07 |

Median mel+utterance norm cost ≈ **3.27 ms per 1.28 s audio** (so per chunk: U24/Q16 1.28 s ≈ 3.27 ms; Q12 0.96 s ≈ 2.45 ms; Q8 0.64 s ≈ 1.64 ms); incremental streaming mel + running norm ≈ **8.02 ms per 1.28 s audio** (~6.01 ms per Q12 chunk, ~4.01 ms per Q8 chunk). Small compared with encoder ORT time (~230-270 ms/chunk) and not included in `enc_s`; streaming per-block mel is ~2.3x slower than batched offline raw_logmel+norm.

## 9. Verdict

**Bottom line.** Only U24 (Q=16, A=24) reproduces the committed baseline exactly (90/90 Libri 60+30 transcripts and 27/27 long transcripts identical to reference). No tested latency variant is both exactly transcript-identical and free of new long-clip collapses. **Q16_A20 is the only latency-reducing config with zero new collapses/truncations on the 27-clip long set** (and it cleanly rescues the baseline 1790 collapse), at the price of a small, statistically borderline WER/CER drift. Q16_A22 is accuracy-closest on Libri 60+30 (clean WER unchanged, other +0.16 pp) but introduces a new collapse on known:1533. Q12_A24 / Q8_A24 buy larger latency cuts with higher encoder compute and real accuracy/robustness regressions; Q8_A20 is rejected outright.

### Accuracy (Libri 60+30 vs fresh U24 baseline; Libri 180 confirmation for Q16_A20)
- **Exactness**: none of Q16_A22, Q16_A20, Q12_A24, Q8_A24, Q8_A20 is string-identical to U24; only U24 itself is (90/90 exact, WER/CER 2.63/1.10% clean, 3.13/1.08% other). Every variant changes at least some punctuation/casing, and most change a handful of words.
- **Q16_A22**: clean WER 2.63% (unchanged; 95% CI [-0.26, +0.26] pp), other 3.30% (+0.16 pp; CI [-0.41, +0.66]); CER 1.11% / 1.18% (vs 1.10 / 1.08); 17 string diffs / 7 word edits (2 clean + 5 other). Statistically within noise and closest to U24 accuracy, but it fails long-clip robustness (below).
- **Q16_A20**: clean 2.89% (+0.26 pp; CI [0.00, +0.59]), other 3.95% (+0.82 pp; CI [-0.16, +2.16]); CER 1.20% / 1.74%; 18 string diffs / 10 word edits (3 clean + 7 other). Libri 180 (vs stored fixed-U24 P4): clean 2.72%/1.03% vs 2.46%/0.96%, other 3.97%/2.20% vs 3.31%/1.54%; 64 string diffs / 41 word edits (23 word-edit utts; 41 punctuation/case-only), no truncation pattern. Small/borderline drift: acceptable only if a ~0.3-0.8 pp WER shift is acceptable.
- **Q12_A24**: clean +0.26 pp (CI [0.00, +0.59]), other +0.66 pp (CI [+0.17, +1.24], excludes 0); CER 1.16% / 1.41%; 16 string diffs / 7 word edits (3 clean + 4 other). Not accuracy-neutral.
- **Q8_A24**: clean +0.18 pp (CI [-0.26, +0.61]), other +0.66 pp (CI [0.00, +1.46]); CER clean 0.83% (spelling differences help CER) but other 1.51% vs 1.08%; 29 string diffs / 20 word edits (13 clean + 7 other). Not accuracy-neutral.
- **Q8_A20**: reject on accuracy alone: clean WER 6.22% / CER 5.18%, other 4.94% / 2.72%; mid-stream collapses on Libri90 clean 1849 (WER 58.1%, 32 vs 83 tokens) and 1290 (52.2%, 25 vs 57 tokens).

### Long-clip robustness (known-7 + 20 out-of-set long clips = 27)
- **U24 baseline**: 2 collapses, both known residual fragility: `known:1455` and `test-clean_long:1790`.
- **Q16_A20**: 1 collapse (`known:1455`, same clip), **0 new collapses**, **clean rescue of 1790** (WER 0.0%, 75 tokens vs 32-token collapse), no degraded clips. Only config strictly non-worse than U24 on robustness here.
- **Q16_A22**: **new collapse on `known:1533`** (WER 33.3%, 30 vs 46 tokens; drops 'when the snow lay glittering on the ground'); 1790 clean rescue; 1455 degraded (WER 20.4%, insertion loop 'of the family, and the family of the city of'). Reject for robustness-critical use.
- **Q12_A24**: 0 new collapses (1455 still collapses), but 1790 is degraded rather than cleanly rescued: WER 28.1%, 92 tokens with inserted phrase 'and the family of the colours of the colours'. The two problem clips stay the same two known ones, but 1790 becomes an insertion hallucination instead of the baseline truncation.
- **Q8_A24**: 5/27 collapse, 3 new (`known:567` 29.4%, `known:1533` 29.2%, `test-other_long:2285` 20.7%); 1790 also has a transient zero-token run (final WER 0.0% but detector-flagged). Reject.
- **Q8_A20**: 5/27 collapse, 4 new (`test-other_long:173,354,1406,2285`) plus Libri90 collapses. Reject.

### Latency and compute
- **Q16_A20 (only non-regressing candidate)**: continuous first-token p50 3.46→3.16 s (-0.30 s); intrinsic token window lag p50/p95 2.25/3.05→1.99/2.73 s (-0.26/-0.32 s); theoretical range [1.60, 2.80] vs [1.92, 3.12] s. Burst first-token p50 is unchanged (~4.1 s) because 36 or 40 frames both span 3 bursts of 16 frames (3.84 s arrival); paced burst lag p50/p95 3.24/4.03 s vs 3.21/3.98 s (host contention inflated). E 40→36 at the same 1.28 s cadence: expected ORT saving up to ~10%; measured saving was noisy (long-run spike-trimmed enc RTF 0.247 vs U24 0.256, ~-3%; timing-matrix passes were polluted by host spikes), so treat compute saving as ~0-10% until re-timed on a quiet host.
- **Q16_A22**: continuous first-token -0.14 s; intrinsic window lag 2.09/2.89 s; burst first-token unchanged; expected ORT saving ~5%; rejected due to the new `known:1533` collapse.
- **Q12_A24**: continuous/burst first-token p50 3.16/3.16 s (burst -0.94 s); intrinsic window lag p50/p95 2.17/2.73 s (p95 -0.32 s); paced burst lag p50/p95 2.57/3.11 s vs 3.21/3.98 s (-0.64/-0.87 s). Cost: 699 chunks vs 536 (+30%); timing-matrix enc RTF +31% (0.343 vs 0.261); E/Q 3.0. Not compute-efficient vs Q16_A20 and not accuracy-neutral.
- **Q8_A24**: continuous/burst first-token p50 2.80/2.80 s (-0.66/-1.30 s); intrinsic lag p50/p95 2.09/2.49 s (-0.16/-0.56 s); paced burst lag p50/p95 2.40/2.87 s (-0.81/-1.11 s). Cost: 1028 chunks (1.92x), timing-matrix enc RTF +133% (0.608 vs 0.261), E/Q 4.0; accuracy/robustness regress. Too expensive for the gain.
- **Q8_A20**: first-token p50 2.45/2.77 s cont/burst, intrinsic lag 1.77/2.17 s, enc RTF +113% in the matrix, and collapses; reject.

### Profile findings (U24, 6 clips, 54 chunks; live cadence feed)
- **ORT session.run dominates**: mean 287.6 ms/chunk = 94.8% of the 303.4 ms chunk wall on the contended profile run (on the quiet Libri baseline: 237.1 ms mean / 258.6 p50 / 322.2 p95, ~95.9% of enc+dec+py).
- **TDT decode**: mean 4.80 ms/chunk (~1.6%).
- **Python overhead**: mean 10.96 ms/chunk (3.6%). Largest piece is KV slice + `np.ascontiguousarray`: live replica 6.19 ms mean (coarse 10 ms bins, ~10 ms on full chunks); synthetic copy of 25.17 MB = 6.42-8.63 ms (0.283 ms/MB; ~7.12 ms per full W=128 copy). Masking/feeds are negligible (<0.1 MB bool mask).
- **KV volume per chunk**: graph outputs `present_key/value` for T_total=past+E up to 168: 33.03 MB at steady state, 16.36 MB mean over Libri90 (many short clips never fill W); the runner copies the last W=128 of past+core: 25.17 MB full, 12.67 MB mean/chunk, 6.79 GB total for 626.8 s audio (U24); output total 8.8 GB with 2.0 GB (22.6%) dropped. Q12 copies 8.61 GB (699 chunks); Q8 12.28 GB (1028 chunks).
- **In-graph bounded-W KV output** (graph outputs only the last W frames of past+core): would eliminate the Python copy (est. 1.92 s / 626.8 s = 0.0031 RTF for U24; 2.43 s / 0.0039 for Q12; 3.47 s / 0.0055 for Q8) and cut KV output bytes by ~20-25% (8.8→6.8 GB U24; 16.3→12.3 GB Q8; steady chunk 33.0→25.2 MB), i.e. ~3-7 ms/chunk / ~1-3% of chunk wall. A free speedup for U24 with zero accuracy change, but it does not reduce algorithmic token lag; ORT attention/FFN compute remains dominant.
- **Mel/norm**: median offline raw_logmel + utterance norm 3.27 ms per 1.28 s audio (~0.5% of chunk); incremental streaming mel + running norm 8.02 ms per 1.28 s audio (~2.3x slower than batched offline; ~4 ms per Q8 chunk). Small compared with encoder ORT (~237-288 ms/chunk).

### Recommendation
1. **If exact committed accuracy is required: keep U24 (Q=16, A=24).** No tested latency variant is exactly safe. Move the W=128 KV slice into the graph for a small (~1-3% chunk time) latency/compute win with zero accuracy change; do not change Q/A.
2. **If a small, statistically borderline WER drift is acceptable and long-clip robustness is paramount: Q16_A20 is the only candidate** (0 new collapses, rescues 1790; continuous first-token -0.30 s; p95 intrinsic token lag -0.32 s; same chunk cadence, compute equal or slightly less). It is not free: +0.26 pp clean / +0.82 pp other WER on 60+30 (+0.26/+0.66 pp on 180, 41 word edits), and its compute benefit needs a quiet-host re-timing. Burst-delivery (1.28 s blocks) first-token latency and paced burst lag do not materially improve.
3. **Do not adopt Q16_A22 for robustness-critical use** despite its accuracy closeness (new collapse on known:1533 and 1455 degraded). **Do not adopt Q12_A24, Q8_A24, or Q8_A20**: they trade real accuracy/robustness for latency; Q12/Q8 measured 30-130% more encoder RTF under host load (at least ~20%/60% more ORT work from E/Q alone).

