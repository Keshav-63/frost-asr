# LLM-Style Document Structure for Frost-ASR Transcripts

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Spoken-structure cue audit, structural view prototype, streaming/word-preservation validation, latency, and optional LLM add-on contract**

- **Date:** 2026-12-17
- **Scope:** Temp-only extension; **no repo edits** (working dir `%LOCALAPPDATA%\Temp\opencode\formatting_view\`; deliverables `REPORT_STRUCTURE.md`, `structure_report.json`). Builds on the previous formatting-view work (`frost_format.py`, `REPORT.md`) without changing it.
- **Focus:** Document structure only — paragraphs, headings (`h1`/`h2`), ordered lists (`1. 2. 3.`), bullets (`-`). Punctuation, casing and ITN are **not** rewritten by this structural pass.
- **Model loads:** none. Pure Python prototype + Node v23 mirror benchmark; no ONNX/ORT/encoder load.
- **Data audited:** `results/parakeet06b_v2_local.json` (TV 158w, mic 154w), `results/stateful_harden_probe_long.json` (65 non-empty stream texts), `results/combined_stream_eval_sweep_q16.json` config U24 (90 hyps) = **157 transcripts / 4,090 words / 268 sentences**; plus **real token-timestamp traces**: `temp/provisional_display/main_raw.json` baseline `tv:0` (43.37 s, 310 tokens, 153 words, 14 sentences) and `results/latency_sweep_libri90_results.json` `U24_baseline` (90 utts, 109 sentences, 19 sentence boundaries, 536 chunks, token pieces + `t_s`).

---

## TL;DR

1. **Existing raw transcripts contain almost no explicit spoken document structure.** Across 157 real transcripts (4,090 words, 268 sentences): **0 true enumerations, 0 bullets, 0 heading cues**. All rule-view outputs on real data are **paragraphs only** (157/157 validation OK; 0 enumerator cue words consumed).
   - False-positive traps are plentiful: 3 bare-number sentence starts (`One drop…`, `One afternoon…`, `Five hundred men…`), 1 weak `Then he kissed…`, 1 strong-comma narrative `Then, she suddenly remarked,`, 2 weak sweep transitions (`Then Mr. Lilburn…`, `After that story came out…`), and mid-sentence `finally` (`is finally fixing`) / `also` (`I also have to use this`).
   - **94/268 (35.1%) real sentences are ≤8 words** (TV 5/14, mic 23/28, probe 26/107, sweep 40/114) → naive short-heading heuristics would badly over-format. Conservative headings yield **0** on real data.
2. **No audio is needed for paragraph cues beyond token `t_s` gaps.** Real gaps: TV intra-word max 0.32 s; TV sentence boundaries mostly 0.08–0.32 s with one **1.60 s** pause after the opening sentence. libri90 sentence boundaries ≤0.64 s (p50 0.32 s; 4/19 >0.4 s, 3/19 >0.56 s, **0/19 >0.8 s**). Recommended **0.8 s pause threshold** + fallback every **4 sentences / 80 words**; never split mid-sentence.
3. **Prototype structural view works and preserves raw words exactly.** `structure_core.py` + `frost_structure.py`: raw words/tokens + optional timings → `blocks = [{type: h1|h2|para|ol|ul, items: [{text, raw_text, marker, raw_marker, cue_words, sentence_indices, word_start, word_end, start_s, end_s}]}]`. **76 assertions, 0 failures**; 300-seed random streaming stress, 0 failures.
4. **Synthetic spoken-style fixtures exercise every structure rule** (enumerations `First…Second…Third…Finally`, `Number one…Number two`, bare `One…Two…Three` only after counted lead-in, bullets, unmarked bullets after “several things”, `Part one`/`Title:`/topic/short-title headings, list break). Examples below.
5. **Streaming is flicker-free in the stable prefix.** Dynamic pending frontier holds only unconfirmed list starts / heading candidates; blocks may grow by appending items, never change. TV 34 real chunks → 12 block-growth updates, **0 stable changes**, finalize == static, raw roundtrip; libri90 536 chunks → 88 updates, **0 stable changes**, 90/90 finalize == static / raw roundtrip; 7 synthetic word-by-word fixtures → 0 stable changes.
6. **Cost is sub-millisecond and off the ASR path.** Python static p50: TV 158w **482 µs**, mic 154w **754 µs**, typical utterance **40–60 µs**; markdown/txt export **~3 µs**, SRT/VTT **~45 µs**, validation **~42 µs**; streaming p50 **388 µs** per TV chunk / **65 µs** per libri90 chunk. JS mirror p50: TV **80 µs**, mic **93 µs**, 20–40w chunks **8–9 µs**, markdown **1.8 µs**.
7. **Optional LLM structural pass** (not run): async after Stop/export or debounced background idle only; returns blocks/annotations with **word spans only**; deterministic `accept_llm_structure()` gate verifies raw words are reproduced exactly (except allowed ordered cue→marker replacement, restorable), else rejects and keeps rule blocks. Zero ASR latency by construction.

---

## 1. Spoken Structure Cue Audit

### 1.1 Method

- `structure_cue_audit.py` splits each raw transcript with abbreviation-aware `sentence_spans` (same splitter as formatting view) and checks sentence-start cues, lead-ins, transitions, topic/explicit-heading phrases, bullets, and short-sentence candidates.
- `structure_word_stats.py` counts structural words **anywhere vs only at sentence start** to expose mid-sentence false positives.
- Real transcripts are unchanged raw Parakeet output (native punctuation/casing); no normalization or rewriting at audit time.

### 1.2 Cue counts on 157 real transcripts

| Corpus | Sents | Sentence-start ordinal/first/numbered | Strong enumerators | Sentence-start generic (`next/then/finally/after that`) | Bullet cues | Explicit/topic headings | Lead-in counted | Bare numbers at start | Short ≤8w |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| testing_video | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 (35.7%) |
| mic_laptop | 28 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 23 (82.1%) |
| probe_stream (65) | 107 | 0 | 0 | 1 weak (`Then he kissed…`) | 0 | 0 | 0 | 3 weak (`One drop…`, `One afternoon…`, `Five hundred men…`) | 26 (24.3%) |
| sweep U24 (90) | 114 | 0 | **0 true** (1 false positive: `Then, she suddenly remarked,`) | 3 total: 1 delimited + 2 weak | 0 | 0 | 0 | 0 | 40 (35.1%) |
| **All real (157)** | **268** | **0** | **0 true / 1 strong false positive** | **4** (1 delimited, 3 weak) | **0** | **0** | **0** | **3** | **94 (35.1%)** |

Additional lead-in hit: probe `“many kinds of which…”` matched the audit's unanchored “several/many + noun” regex once (false positive mid-sentence). The prototype's anchored `detect_leadin` returns **0** for it. Probe `“Another case, said John Wesley…”` starts with “Another” but is not a bullet cue (bullets require `another thing/reason/point/...`). Probe `“Another case…”` is also a good reminder that narrative “Another X” is not a list item.

### 1.3 False-positive evidence (why cues must be strict)

| Dataset | Evidence / example | Why it would break a naive formatter |
|---|---|---|
| testing_video | `This one brand is finally fixing…` | `finally` mid-sentence is not an enumerator. |
| testing_video | `The lag.` / `You know what?` / `But that's not the crazy part.` | 2–6-word standalone sentences are emphasis/discourse, not headings. |
| testing_video | 2× `But…`, 2× `So…`, 2× `And…` sentence starts | Discourse transitions, not list cues. |
| mic_laptop | `I also have to use this.` | Mid-sentence `also`, not a bullet start; 23/28 sentences are ≤8 words (`Hello.`, `Listen.`, `Happy.`) → naive heading would turn half the transcript into headings. |
| probe_stream | `One drop of nicotine…`, `One afternoon…`, `Five hundred men…` | Sentence-start bare numbers with **no counted lead-in**; must stay paragraphs. |
| probe_stream | `Then he kissed the eunuch's head…` | Weak `Then` narrative transition, no active list. |
| probe_stream | `many kinds of which…` | Mid-sentence “many + noun”, not a list lead-in. |
| sweep_U24 | `Then, she suddenly remarked,` | Comma-delimited `Then` (looks strong) but it is narrative dialogue, no list. |
| sweep_U24 | `Then Mr. Lilburn…`, `After that story came out…` | `After that` modifies “story” (no delimiter); neither is a list continuation. |
| sweep_U24 | `first sleep`, `then more generally`, `finally to argue`, `not in another` | Mid-sentence occurrences; never cues. |

### 1.4 Transitions and lead-ins

- Sentence-start transitions counted (first 3 words): TV `but 2, and 2, so 2, you know 1`; mic `and 1`; probe `but 7, and 4, another 1, then 1, now 1`; sweep `but 7, and 3, then 1, after that 1`. These are discourse flow, not document structure.
- Lead-in patterns (`there are/here are + N + things/reasons/steps/ways/points/...`, `the following`, `as follows`) occur **0 times** as true list announcements in the 157 real transcripts. `There are others.` (probe short:1981) and `There are two classes` (sweep test-clean:2451, no following one/two/three cues) do not produce lists.
- **Libri enumeration conclusion:** none of the 65 probe or 90 sweep U24 Libri outputs contain sentence-start `First/Second/Third`, `Number one/two`, `Point one/two`, or bare `One/Two/Three` after a lead-in. Synthetic spoken-style fixtures are therefore used to validate the list/bullet/heading logic.

---

## 2. Pause-Gap Analysis (Token Timestamps, No Audio Needed)

### 2.1 Method

- Token dicts (`piece`, `t_s`, `frame`, `chunk`) are grouped into words on leading `▁`; punctuation/apostrophe/subword pieces attach to the current word (verified grouped words == raw text **96/96 traces**: 6 `main_raw` + 90 `libri90`).
- Word `start_s` = first token `t_s`; word `end_s` = last token `t_s` (`t_s = (frame+1)*0.08 s`). Sentence start/end = first/last word. Boundary gap = `next_sentence.first_t_s − prev_sentence.last_t_s`.
- TV trace source: `temp/provisional_display/main_raw.json` baseline `tv:0` (43.37 s, 310 tokens, 153 words, 14 sentences; this streaming baseline differs slightly from local `parakeet06b_v2_local.json`, e.g. no `The lag.` and `MediaTech` — both raw outputs are audited).
- Libri trace source: `results/latency_sweep_libri90_results.json` `U24_baseline` (90 utts, 109 sentences, 19 sentence boundaries, 536 chunks). `main_raw` Libri 5 are single-sentence short clips (0 boundaries).

### 2.2 Gap distributions (seconds)

| Statistic | TV intra-word (139 pairs) | TV sentence boundary (13) | libri90 intra-word (1,613) | libri90 sentence boundary (19) |
|---|---:|---:|---:|---:|
| p50 | 0.16 | 0.16 | 0.16 | 0.32 |
| p75 | 0.16 | 0.24 | 0.24 | 0.36 |
| p90 | 0.24 | 0.304 | 0.32 | 0.576 |
| p95 | 0.24 | 0.832 | 0.32 | 0.64 |
| p99 | 0.32 | 1.446 | 0.48 | 0.64 |
| max | 0.32 | **1.60** | 0.96 | **0.64** |

TV boundary-gap histogram: `0.08×4, 0.16×5, 0.24×2, 0.32×1, 1.60×1`. libri90 boundary values: `0.24×3, 0.32×11, 0.40×1, 0.56×2, ~0.64×2` (floating point makes two at ~0.64 register just above 0.64; max 0.64). Negative gaps: 0.

### 2.3 Threshold sweep

| Threshold | TV boundaries > thr | libri90 boundaries > thr | Note |
|---:|---:|---:|---|
| 0.40 s | 1/13 (7.7%) | 4/19 (21.1%) | TV = 1.6 s opening pause; Libri catches all 0.56–0.64 pauses but also 0.4 s. |
| 0.56 s | 1/13 | 3/19 (15.8%) | Libri boundaries at 0.56–0.64. |
| 0.80 s | **1/13** | **0/19** | **Recommended default**: TV opening pause only; read-aloud Libri has no >0.8 s sentence pause. |
| 1.00 s | 1/13 | 0/19 | Same as 0.8 on these traces. |
| 1.50 s | 1/13 | 0/19 | TV 1.6 s still caught. |
| 2.00 s | 0/13 | 0/19 | Misses TV 1.6 s pause. |

**Interpretation:** token `t_s` gaps are frame-quantized (80 ms) but clearly separate long discourse pauses from ordinary sentence transitions in TV. In smooth read Libri speech, sentence pauses stay ≤0.64 s, so relying on pause alone would create no paragraph breaks there — the **sentence/word budget fallback** is required. Intra-sentence gaps (TV max 0.32 s; libri90 max 0.96 s) never cause mid-sentence splits because the builder only considers breaks **between sentences**. Threshold is configurable (`pause_threshold_s`, default 0.8, sensible 0.6–1.2).

---

## 3. Structural View Prototype

**Files:** `structure_core.py` (config, token→word grouping, cue/lead-in regexes, sentence preparation), `frost_structure.py` (classification, blocks, exports, validation, streaming view, LLM gate), `structure_view.js` (JS latency mirror), `test_structure_suite.py` (76 assertions, 0 failures).

### 3.1 Block/item schema

```json
{
  "type": "h1 | h2 | para | ol | ul",
  "items": [{
    "id": "s3",
    "text": "view text (raw sentence, or ordered-item content after cue)",
    "raw_text": "exact raw sentence",
    "marker": "# | ## | 1. | 2. | -",
    "raw_marker": "First, | Number one, | ... (ordered items only)",
    "cue_words": 1,
    "sentence_indices": [3],
    "word_start": 24, "word_end": 29,
    "char_start": 118, "char_end": 150,
    "start_s": 6.48, "end_s": 8.00
  }],
  "word_start": 24, "word_end": 29,
  "start_s": 6.48, "end_s": 8.00,
  "n_words": 5, "n_raw_words": 5
}
```
`start_s`/`end_s` are present when token/word timings exist (TV trace, libri90, synthetic timed fixtures) and `null` otherwise. Paragraph blocks contain sentence items; list blocks contain list items; headings contain one item.

### 3.2 Rules implemented

| Structure | Rules | Guards |
|---|---|---|
| **Ordered lists** | `First/Firstly/First of all/First off/First and foremost/To begin with/To start with` → 1; `Second/Secondly` → 2; `Third…Tenth` → n; `next/then/after that/afterwards` continue an active list; `finally/lastly/last but not least/last` close it; `number/point/step/item one|two|…` → n; `number one` etc. | Cue must be followed by `,` `:` `;` and non-empty content. `First` alone (or single matching sentence) is **not** a list until a second valid item arrives; if the sequence breaks (non-cue or wrong next number), the list ends and later `Third, …` does not start a new list. `next/then/…` alone never start a list. |
| **Bare enumerators** | `One, … Two, … Three, …` → 1/2/3 only when previous sentence has a **counted lead-in** (`there are/here are/I have/we have/… N things|reasons|steps|ways|points|…`, or `N reasons/things…` at/near sentence start) and first item is `One,`. | Without counted lead-in, `One, the microphone. Two, …` stays paragraph. `Five hundred men…` is not bare-number cue (no delimiter / no lead-in). |
| **Bullets (explicit)** | Sentence starts `Also,`, `Plus,`, `Besides,`, `Moreover,`, `Furthermore,`, `Additionally,`, `In addition,`, `On top of that,`, `What's more,`, `For one thing,` (comma/colon/semicolon required); `Another thing/reason/point/factor/benefit/option/example/way` (delimiter or “is/was” optional). | Anchored at sentence start; **cue words kept in item text** (e.g. `- Also, support is included.`), so no raw words removed for bullets. Consecutive bullet sentences group into one `ul`. |
| **Bullets (unmarked)** | After an anchored `several/following/these … things/reasons/steps/points/…` lead-in, ≥2 consecutive qualifying sentences become `ul` items. | Each item 2–20 words, statement (not `?`), not another cue/lead-in, not starting with a discourse/stop word (`but, so, however, for example, then, …`). Single candidate falls back to paragraph. |
| **Headings** | `Title:` / `Heading:` → `h1`; `Topic:` / `Agenda:` → `h2`; `Part/Section/Chapter/Module/Lesson/Unit + number/word` → `h2`; topic cues (`Let's talk about…`, `Today we'll cover…`, `In this video/section…`, `This video covers…`, `Here's what we'll cover…`, `The topic is…`) → `h2`. | All heading item text is the full raw sentence (e.g. `# Title: Setting Up Frost ASR.`). |
| **Short-title heading** | Conservative optional path: 2–8 words, not a question/exclamation, not pronoun/discourse start, **no finite verb/auxiliary**, **pause gap ≥ threshold** (timing required), and next sentence is structural support (confirmed list/bullet or explicit/topic heading or lead-in). | Without timings → paragraph. TV `The lag.` stays paragraph (no pause/support). `The setup cost is low.` stays paragraph (finite verb `is`). Real data → 0 auto short-title headings. |
| **Paragraphs** | Sentences join a paragraph until: pause gap between sentences > `pause_threshold_s` (0.8 s), or paragraph already has 4 sentences, or adding the next sentence would exceed 80 words; headings/lists always start new blocks. | Never splits mid-sentence. All three thresholds configurable (`StructureConfig`). |

### 3.3 Before / after synthetic examples (spoken-style)

**1) `enum_first`** — raw:
`Today we'll cover three things. First, preheat the oven. Second, mix the flour and sugar. Third, bake for thirty minutes. Finally, let it cool.`

```markdown
## Today we'll cover three things.

1. preheat the oven.
2. mix the flour and sugar.
3. bake for thirty minutes.
4. let it cool.
```
Blocks: `[h2(1), ol(4)]`; raw 24 words → view 20 content words + **4 consumed cue words** (`First, Second, Third, Finally,`); validation ok; added words 0.

**2) `number_one`** — raw:
`There are two reasons to do this. Number one, it saves time. Number two, it reduces errors.`

```markdown
There are two reasons to do this.

1. it saves time.
2. it reduces errors.
```
Blocks: `[para(1), ol(2)]`; raw 17 → 13 content + 4 cue words.

**3) `bare_one_after_leadin`** — raw:
`There are three things to check. One, the microphone. Two, the network. Three, the storage.`

```markdown
There are three things to check.

1. the microphone.
2. the network.
3. the storage.
```
With no lead-in, the same three sentences stay a paragraph (`One, the microphone. Two, the network. Three, the storage.`).

**4) `bullets_also`** — raw:
`Let's talk about pricing. The setup cost is low. Also, support is included. Plus, training is available. Another thing is the updates are free. Besides, it scales well. In addition, it runs on two cores.`

```markdown
## Let's talk about pricing.

The setup cost is low.

- Also, support is included.
- Plus, training is available.
- Another thing is the updates are free.
- Besides, it scales well.
- In addition, it runs on two cores.
```
Blocks: `[h2(1), para(1), ul(5)]`; raw 35 = view content 35 words (bullets add markers only; 0 consumed).

**5) `several_unmarked`** — raw:
`There are several things to consider. The setup cost is low. Support is included. Training takes one day. But this depends on your team.`

```markdown
There are several things to consider.

- The setup cost is low.
- Support is included.
- Training takes one day.

But this depends on your team.
```
Blocks: `[para(1), ul(3), para(1)]`; raw 24 = view 24.

**6) `headings` (with explicit timings: 1.2 s pause after “Getting started.”)** — raw:
`Title: Setting Up Frost ASR. Part one. Getting started. First, install the app. Second, open the settings. Next, choose your microphone. After that, test your audio. Finally, save the file.`

```markdown
# Title: Setting Up Frost ASR.

## Part one.

## Getting started.

1. install the app.
2. open the settings.
3. choose your microphone.
4. test your audio.
5. save the file.
```
Blocks: `[h1(1), h2(1), h2(1), ol(5)]`; raw 30 → 24 content + 6 cue words. Without timings, `Getting started.` falls back to paragraph (`[h1, h2, para, ol]`) — conservative.

**7) `list_break`** — raw:
`First, open the app. Second, click settings. However, this is optional. Third, restart.`

```markdown
1. open the app.
2. click settings.

However, this is optional. Third, restart.
```
Blocks: `[ol(2), para(2)]`; sequence break ends the list; `Third, restart.` is not started as a new list (value 3 ≠ 1).

### 3.4 Real TV before/after

**Static local TV raw** (158 words, 14 sentences, no timings): 4 paragraph blocks (`[para(4), para(4), para(4), para(2)]`); markdown is raw text with blank lines between paragraphs; **no lists/headings**; validation ok; stripped words exact.

**Timed streaming TV trace (`main_raw` `tv:0`, 153 words, 43.37 s, 310 tokens)**: 5 paragraph blocks because 1.6 s pause isolates the opening sentence, then 4/4/4/1 sentences:

```markdown
This one brand is finally fixing the biggest TV problem we all face.

This is called the Lumio Vision 9. It's a 65 inch mini LED TV with 50 watt loudspeakers. But that's not the crazy part. I'm sure you'll agree most of the TVs have sluggish UIs and it just takes forever to open an app or even search for something.

And this happens with not just affordable TVs, but even the expensive ones. But this is supposed to fix just that. So this has got 3GB RAM, a fast 64GB DDR4 storage and a fast MediaTech Pentonic 700 chipset. And numbers aside, this literally does not lag at all.

The apps open crazy fast. Clicks register the moment you press the buttons. If you've ever used an Apple TV, this comes very close to that. You know what?

Drop your biggest TV problems and I'll tell you if this fixes that.
```

### 3.5 Streaming-safe design (`StreamingStructuredView`)

- **Inputs:** `append_tokens(token_events)` (piece/t_s/frame/chunk), `append_words([{text,start_s?,end_s?}])`, `append_text(delta, word_times?)` (VAD-style text commit). `finalize()` closes the utterance/final.
- **Dynamic pending frontier:** recompute rule structure over all complete sentences received so far, then expose stable blocks only for sentences **before the earliest pending sentence**. Pending cases:
  1. trailing ordered-list start cue awaiting a second item (`First, …`);
  2. trailing first unmarked item after a `several/following` lead-in awaiting a second item;
  3. trailing short-title candidate awaiting its next sentence, or whose next sentence is itself a still-unconfirmed ordered-list start.
  Plain sentences, confirmed lists, explicit bullets/headings, and topic cues are definitive immediately. This holds back only the genuinely undecided sentence(s), rather than a fixed 2-sentence delay.
- **Snapshots:** `{raw, blocks, markdown, tail_raw, version, finalized, n_complete_sentences, n_stable_sentences, n_pending_sentences}`. Everything from the pending sentence onward (including the currently spoken incomplete words) is in `tail_raw`. Blocks grow by appending items; previous items/blocks never change.
- **Fallbacks:** VAD fallback replacement resets/rebuilds view from fallback raw and finalizes.

### 3.6 Exports

- `blocks_to_markdown(blocks)` — `#`/`##` headings, blank-line paragraphs, `1.`/`2.` ordered items, `-` bullets, blank line between blocks.
- `blocks_to_txt(blocks)` — same layout without markdown heading hashes.
- `blocks_to_json(blocks)` — blocks with spans/timings.
- `blocks_to_srt(blocks)` / `blocks_to_vtt(blocks)` — one cue per item with timings (min duration 0.2 s). TV trace yields 14 cues; starts at `00:00:00,080 --> 00:00:04,880` for sentence 0 (exact first/last token `t_s`).

### 3.7 Validation (word preservation)

`validate_structure(raw, blocks)` checks:
1. Every item's span `[word_start, word_end)` covers raw words **exactly once, in order**, with no gaps/overlaps/trailing words.
2. `item.raw_text` equals that raw span; non-ordered items have `item.text` equal to the span exactly.
3. For ordered items: `raw_marker` equals the cue span words (`cue_words`), `item.text` equals the remaining span words, markers are sequential `1..n` per block.
4. Plain content words (layout stripped) == raw words minus consumed cue words.
5. **Restoring** `raw_marker` words at ordered items reproduces raw words exactly (`restored == raw_words`).

**Results:** real 157 texts (no lists) → stripped words exactly equal raw (0 missing, 0 added, 0 cues consumed); **247/247 texts** (157 real + 90 libri90) raw hash unchanged and `restored == raw` exact; all 8 synthetic fixtures pass; tamper tests (add word, wrong marker, shifted span) all rejected. `accept_llm_structure()` reuses the same gate.

---

## 4. Evaluation Summary

### 4.1 Static real transcripts

| Corpus | Texts | Blocks | Block types | Valid | Exact word-count texts | Cue words consumed | Texts changed (layout only) |
|---|---:|---:|---|---:|---:|---:|---:|
| testing_video | 1 | 4 | para×4 (4/4/4/2 sentences) | 1/1 | 1 | 0 | 1 (blank lines) |
| mic_laptop | 1 | 7 | para×7 (4 sentences each) | 1/1 | 1 | 0 | 1 (blank lines) |
| probe_stream_65 | 65 | 68 | para×68 (62×1 para, 3×2 paras) | 65/65 | 65 | 0 | 3 |
| sweep_U24_90 | 90 | 90 | para×90 | 90/90 | 90 | 0 | 0 |
| **Total real** | **157** | **169** | **all para** | **157/157** | **157** | **0** | **5** |

No false-positive lists, bullets, or headings on real data.

### 4.2 Real token traces

- **TV `main_raw` timed static:** blocks `[para(1), para(4), para(4), para(4), para(1)]`; 153 raw words = 153 content words; validation ok; 14 SRT/VTT cues.
- **libri90 timed static:** 90/90 valid; 90 paragraphs (no utterance exceeds 4 sentences/80 words, no boundary >0.8 s); 90/90 exact words; 0 cues consumed.

### 4.3 Streaming results

| Stream | Chunks / feeds | Stable block-growth updates | Stable swaps/rewrites | Tail non-empty | Finalize == static | Raw roundtrip | Validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| TV real tokens (`tv:0`) | 34 chunks / 310 tokens | 12 | **0** | 30/34 chunks | yes | yes | ok |
| libri90 real tokens | 536 chunks (90 utts) | 88 | **0** | 436/536 chunks | 90/90 | 90/90 | 90/90 |
| Synthetic word-by-word (7 fixtures) | 158 words | 2–7 per fixture | **0** | 10–28 feeds | 7/7 | 7/7 | 7/7 |
| Random stress (1–12 sentences, random pauses, 1–3-word feeds) | 300 seeds | — | **0** | — | 300/300 | 300/300 | 300/300 |

Example TV streaming timeline (stable block sequence by chunk): chunks 1–3 tail only; chunk 4 first `para` appears after sentence 0 completes; chunk 6 second paragraph starts after 1.6 s gap + next sentence; chunk 17 third; chunk 28 fourth; chunk 33 fifth; finalize clears 0-word tail. Full timeline in `structure_report.json` / `structure_eval.out.txt`.

### 4.4 Tests

- `test_structure_suite.py`: **76 assertions, 0 failures** (structure rules, timings, SRT/VTT, validation, tamper rejection, streaming, append_text, LLM gate).
- `stress_structure_streaming.py`: 300 random seeds, 0 failures.
- Existing temp formatting-view tests still pass.

---

## 5. Latency (Pure Python + JS Mirror)

Method: `perf_counter_ns` wall batch means on shared laptop CPU (other swarm evals may add spread); p50 is robust estimate. Windows `process_time_ns` is 15.625 ms quantized and was not used. Structure build here includes sentence split, cue/lead-in regexes, list/bullet/heading classification, block build (no ITN/caps).

### 5.1 Python

| Workload | Words | p50 µs | Mean µs | p95 µs | Note |
|---|---:|---:|---:|---:|---|
| testing_video raw static | 158 | **482.0** | 484.6 | 572.0 | 4 paragraph blocks |
| mic_laptop raw static | 154 | **753.7** | 745.9 | 799.3 | 7 paragraph blocks |
| probe 65 utts static | 31.7 avg | 60.4 | 77.1 | 181.0 | |
| sweep U24 90 utts static | 19.1 avg | 40.0 | 51.1 | 103.7 | |
| all 157 utts static | 26.1 avg | 44.5 | 64.9 | 121.7 | |
| synthetic `enum_first` | 24 | 118.7 | 118.4 | — | 2 blocks |
| synthetic `headings` timed | 30 | 239.2 | 260.3 | — | 4 blocks (h1, h2, h2, ol) |
| TV token trace static (`structure_from_tokens`) | 153 | 819.1 | 820.5 | — | 310 tokens |
| libri90 per-utt token static | 19 avg | 73.6 | 96.6 | — | 90 utts |
| TV markdown / txt export | 153 | 2.9 / 2.9 | 3.5 / 3.3 | — | microseconds |
| TV SRT / VTT export | 153 | 44.2 / 46.1 | 52.9 / 53.2 | — | 14 cues |
| TV validation | 153 | 42.1 | 42.6 | — | word-preservation check |
| TV streaming `append_tokens` per chunk | 34 chunks | **388.4** | 473.6 | 1035.6 | 35 calls per pass (34 chunks + finalize) × 10 reps = 350 calls |
| libri90 streaming per chunk+finalize | 536 chunks × 5 reps | **65.3** | 90.9 | 185.7 | 3,130 calls |
| synthetic `enum_first` word-by-word append | 24 feeds | 96.9 | 122.4 | 171.4 | per-feed recompute |
| long 3,200w, 30-word chunks (prototype) | 3,200 | — | — | — | **2.26 s CPU total** (107 chunks, ~21 ms avg) — O(n²) recompute; cache active tail for production |

### 5.2 JS mirror (Node v23.7.0, `structure_view.js`)

JS mirror covers sentence split (abbrev-guarded), ordered lists, bullets, lead-ins, topic/explicit headings, paragraph sentence budget, markdown export and word validation; timing-based short-title heading is omitted. Latency estimate only.

| Workload | p50 µs | Mean µs | p95 µs |
|---|---:|---:|---:|
| testing_video 158w | 80.4 | 126.5 | 371.5 |
| mic_laptop 154w | 93.2 | 117.1 | 195.0 |
| probe 65 utts (avg 31.7w) | 9.8 | 17.3 | 32.1 |
| sweep 90 utts (avg 19.1w) | 6.2 | 10.7 | 26.7 |
| 20w / 30w / 40w chunks | 8.4 / 8.3 / 8.9 | 13.9 / 25.7 / 13.5 | 34.4 / 76.0 / 32.6 |
| long 3,160w | 813.3 | 1,199.1 | 2,469.6 |
| markdown export (TV) | 1.8 | 2.6 | 6.9 |

**Zero-latency verdict:** structural formatting is **<1 ms** for typical live chunks/utterances and completely off the encoder/TDT path. Production should keep server-side Python as source of truth; JS mirror (if ever used for live client rendering) is even faster. Long-session streaming cost can be reduced from O(n²) to near-linear by caching word grouping + finalized sentences or rebuilding only the active tail.

---

## 6. Optional Async LLM Structural Pass — Contract (No Model Run)

**Goal:** optionally let an LLM propose richer document structure (headings, list grouping, topic paragraphs) with **zero ASR latency** and **guaranteed verbatim word preservation**.

| Aspect | Contract |
|---|---|
| **When it runs** | Default: after `STOP`/`FINAL` or on explicit export action. Optional: debounced background only after ≥1 completed stable paragraph/sentence, **when encoder queue is idle** (no audio backlog; on 2 cores encoder duty ~20%). Never synchronous on audio feed, commit emission, SSE critical path, or finalize. |
| **Input** | Raw committed text (immutable), indexed raw word list, rule blocks as hints/fallback, optional sentence start/end + pause gaps, config (max tokens). |
| **Output (preferred)** | `{"blocks":[{type, items:[{text, raw_text, word_start, word_end, marker?, raw_marker?, cue_words?}]}]}` using **exact raw word spans only**. |
| **Output (markers-only option)** | `[{type, sentence_start, sentence_end, marker?}]` annotations over rule sentences; server materializes blocks from raw spans; annotations cannot modify words. |
| **Validation gate** | 1) block types ∈ `h1,h2,para,ol,ul`, non-empty items; 2) item spans contiguous and covering raw words `0..N-1` exactly once in order; 3) non-`ol`: `item.text.split() == raw_words[word_start:word_end]` exactly (case, punctuation, digits preserved — no ITN/rewrites); 4) `ol`: `raw_marker` == raw cue words (`cue_words`), `item.text` == remaining span words, markers sequential `1..n`; 5) restored raw sequence == raw words exactly; plain content == raw minus consumed cues. |
| **On failure** | Any mismatch, missing/extra/reordered/altered word, bad marker/span/type, malformed JSON, timeout, or empty result → **reject** and keep rule blocks; log reason. |
| **UX behaviour** | Show rule blocks immediately (sub-ms); when/if LLM output passes, atomically swap to accepted blocks. Never stream partial unvalidated LLM output into the stable region. Cache by `sha256(raw)+config`; cancel on new audio/session reset; max 1 in-flight call. |
| **Laptop budget** | 2 cores; prefer export-time LLM. If background: idle-only, debounce ≥1–2 s, cap prompt to last ~1–2k words or completed paragraphs, hard timeout, semaphore=1, no model load on encoder thread. |
| **Prototype gate** | `accept_llm_structure(raw, llm_output, fallback_blocks)` in `frost_structure.py`; tested accept valid, reject added word, reject invalid block type → fallback rule blocks. |

---

## 7. Integration Contract

### 7.1 Deriving blocks/markdown in the stateful module and live page

| Component | Contract |
|---|---|
| **`frost/view/structure.py` (new, promoted from temp)** | `structure_core.py` + `frost_structure.py`: `build_structure`, `structure_from_tokens`, `StreamingStructuredView.append_tokens/append_words/append_text/finalize`, `blocks_to_markdown/txt/json/srt/vtt`, `validate_structure`, `accept_llm_structure`. Pure Python, no model deps. |
| **`frost/stream/stateful_encoder.py`** | Encoder/TDT/token stream unchanged. Optional convenience: `StatefulParakeetSession` owns `StreamingStructuredView`; on each step feed newly committed `StepResult.tokens` via `append_tokens` (already have `piece`, `frame`, `t_s`, `chunk`); expose optional `structured_blocks`, `structured_markdown`, `structured_tail_raw`, `structured_version` on `StepResult`/properties. Raw `text`, tokens, WER untouched. `reset()` resets view. On `finish()` with `replaced_provisional=True` / `text_source="fallback_whole"`, rebuild view from fallback raw and finalize (replacement, not append). |
| **`EnglishVadSegmentSession` / `live_local_server.py` / `live_local_worker.py`** | `TokenEvent` has `text` delta + `start_time_s`/`end_time_s` per commit. Forward start/end (optional new field) and feed `append_text(delta)` into the view (no per-token t_s needed; pause-gap paragraph split unavailable unless timings supplied → sentence/word budget fallback). Keep existing `COMMIT/PROV/FINAL` raw lines backward compatible; add optional metadata. |
| **`web_ui/server.py`** | One `StreamingStructuredView` per session. SSE `commit` keeps raw `text` unchanged and adds optional `structured` (`blocks`, `tail_raw`, `version`) and `structured_markdown`; `final` adds final blocks/markdown/txt + optional cues. `PROV` remains raw display snapshot; do not feed provisional into raw structured stream. |
| **`web_ui/index.html`** | Render stable blocks as semantic HTML (`<h1>/<h2>`, `<p>`, `<ol>`, `<ul>`) plus raw tail block (dim/replaceable); toggle **Raw | Structured**; export buttons Markdown/TXT/JSON/SRT/VTT; `aria-live` only on stable structured region; keep raw text for copy/logs/WER. |
| **CLI (`scripts/mic_client.py`, `scripts/run_demo.py`)** | Add `--structure` / `--markdown` flags to print structured final/commits; raw FINAL/COMMIT unchanged; optional `--export-md`, `--export-json`. |

### 7.2 Timing contract

- **Stateful encoder path:** `TokenEvent.piece` + `frame` + `t_s = (frame+1)*0.08 s`. `group_token_words` groups pieces on leading `▁` → words with `start_s=first token t_s`, `end_s=last token t_s`. Sentence `start_s/end_s` = first/last word; `gap_next_s = next_sentence.first_t_s − prev_sentence.last_t_s`. Blocks/items carry these times; SRT/VTT cues come directly from items (min 0.2 s).
- **VAD segment path:** `TokenEvent.start_time_s/end_time_s` are commit-chunk bounds; use as item timings for exports. Pause-based paragraph breaks require sentence-level times; without them use `max_sentences_per_para=4` / `max_words_per_para=80` and no auto short-title headings.
- Missing timestamps are fully supported (`start_s/end_s = null`; timing-free rules).

### 7.3 Suggested SSE fields

```json
// commit
{"type":"commit","text":" raw delta unchanged ",
 "structured":{"blocks":[{"type":"para","items":[{"text":"...","raw_text":"...","word_start":0,"word_end":7,"start_s":0.08,"end_s":2.4}]}],
               "tail_raw":"held-back/pending raw text","version":12},
 "structured_markdown":"..."}
// final
{"type":"final","text":" raw final unchanged ",
 "structured":{"blocks":[...],"markdown":"...","tail_raw":""},
 "exports":{"txt":"...","srt":"...","vtt":"..."}}
```

---

## 8. Risks / Ambiguities

| # | Risk | Evidence | Mitigation |
|---|---|---|---|
| SR1 | Cue sparsity in real data | 0 true enumerations/bullets/headings in 157 real transcripts; only false-positive-like hits | Rules stay conservative; real data stays paragraphs; synthetic fixtures verify features; LLM optional for semantic structure. |
| SR2 | List confirmation lookahead | `First, …` can become list only when second item arrives; emitting first as paragraph early would rewrite block later | Dynamic pending frontier holds only unconfirmed first item/heading candidate in raw tail; 0 stable changes on TV/libri90/synthetic/300 seeds. |
| SR3 | Short sentence ⇒ heading over-format | 94/268 (35.1%) real sentences ≤8 words; mic 23/28 | Auto short-title requires pause timing + structural next-sentence support + non-clause filter; disabled without timings; 0 auto headings on real data. |
| SR4 | Generic transitions / mid-sentence markers | `Then, she suddenly remarked,` (strong false positive); TV `is finally fixing`; mic `I also have to use this` | `next/then/after that/finally` only inside active list (or first item=1); mid-sentence ignored; bullets anchored with delimiter. |
| SR5 | Bare `One/Two/Three` | Probe `One drop…`, `One afternoon…`, `Five hundred men…` | Only convert after counted lead-in and first item `One,`; otherwise paragraph; 0 conversions in real data. |
| SR6 | Ordered cue replacement vs raw words | `First,` → `1.` removes cue word from content view | Validation tracks consumed cue spans/raw_marker; plain content == raw minus cues; restoring raw_marker reproduces raw exactly; added words = 0. |
| SR7 | Bullets keep cue words | `- Also, support is included.` (slightly redundant) | Deliberate to preserve all raw words for bullets; optional future toggle could consume bullet cue with same cue mapping validation. |
| SR8 | Headings/list content keep raw case/punctuation | `# Title: Setting Up Frost ASR.`; `1. preheat the oven.` | Structural pass does not rewrite punctuation/case; formatting-view layer can be applied separately after structural validation if product wants polished typography. |
| SR9 | Pause timing is frame-quantized | TV gaps mostly 0.08–0.32 s + 1.6 s; libri90 max 0.64 s; intra gaps up to 0.96 s | Never split mid-sentence; default 0.8 s + sentence/word budget; configurable; timing-free fallback. |
| SR10 | Streaming recompute cost | Prototype recomputes all complete sentences per chunk: 3,200 words/107 chunks = 2.26 s CPU total (O(n²)) | Tiny for normal sessions (TV ~0.4 ms/chunk; ~2 s over 21 min = 0.16% one core); production cache finalized sentences/word grouper or rebuild active tail only. |
| SR11 | LLM may rewrite/add/remove words | LLM can normalize numbers, punctuation, or hallucinate bullets | Word-span-only output + deterministic validator; any mismatch/malformed/timeout → reject and keep rule blocks; async off encoder path only. |
| SR12 | VAD timing granularity | `EnglishVadSegmentSession` commits have chunk start/end, not per-token t_s; live_local_server drops timestamps | Forward chunk bounds; use budget fallback for paragraph breaks; stateful encoder path already has token t_s. |

---

## 9. Effort Estimate

| Work item | Scope | Engineer-days |
|---|---|---:|
| Core structure layer | Promote `structure_core.py` + `frost_structure.py` to `frost/view/structure.py`; port 76 assertions + stress/streaming tests; validation/exports | 0.5–1.0 |
| Protocol + UI integration | Per-session view, SSE fields, semantic HTML renderer/toggle/export buttons, timestamp forwarding, CLI flags | 1.0–1.5 |
| Stateful session fields (optional) | `StreamingStructuredView` wiring, StepResult fields, fallback rebuild | 0.5–1.0 |
| LLM add-on (optional) | Async idle/export queue, marker-only prompt/schema, validator gate, cache/timeout/cancel, atomic UI swap | 1.0–2.0 |
| QA | No-flicker UI check, raw word-preservation regression, export checks, 2-core soak | 0.5 |
| **Total rules-only** | | **2.0–3.5 days** |
| **Total with optional LLM add-on** | | **3.5–6.0 days** |

No model, training, GPU, or encoder/TDT changes required.

---

## 10. Temp Artifacts & Reproduce

All under `%LOCALAPPDATA%\Temp\opencode\formatting_view\`:

| File | Purpose |
|---|---|
| `REPORT_STRUCTURE.md` / `structure_report.json` | This report + machine-readable summary |
| `structure_core.py`, `frost_structure.py` | Structural view prototype (core + blocks/validation/exports/streaming/LLM gate) |
| `structure_view.js` | JS mirror for latency estimate |
| `test_structure_suite.py` / `structure_test_results.json` | 76 assertions, 0 failures |
| `stress_structure_streaming.py` / `structure_stress_results.json` | 300 random streaming seeds, 0 failures |
| `structure_cue_audit.py` / `structure_cue_audit.json` | Sentence-start/lead-in/heading/bullet/short-sentence cue audit |
| `structure_word_stats.py` / `structure_word_stats.json` | All-vs-sentence-start structural word counts + mid-sentence examples |
| `structure_timing_check.py` / `structure_gap_analysis.py` / `structure_gap_analysis.json` | Token grouping, timing extraction, pause-gap distributions/thresholds |
| `evaluate_structure.py` / `structure_eval.json` / `structure_eval.out.txt` | Static + timing + streaming evaluation and synthetic examples |
| `bench_structure.py` / `bench_structure_python.json` / `bench_structure_js.json` | Python + JS benchmarks |
| `structure_hash_check.py` / `structure_hash_check.json` | Raw hash immutability + restored word sequence checks (247 texts) |
| `build_structure_report.py` / `structure_report.json` | JSON assembly |

Reproduce:
```powershell
cd $env:LOCALAPPDATA\Temp\opencode\formatting_view
python test_structure_suite.py
python structure_cue_audit.py
python structure_gap_analysis.py
python evaluate_structure.py
python stress_structure_streaming.py
python bench_structure.py
node structure_view.js
python build_structure_report.py
```
(Harmless local Python `.pth` site-package warnings appear on stderr in this environment; outputs are valid.)
