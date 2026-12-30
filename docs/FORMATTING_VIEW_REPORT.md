# Proper Formatting of Parakeet-TDT-0.6B-v2 STT Output

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Native formatting audit, derived formatting-view prototype, zero-latency measurement, and integration contract**

- **Date:** 2026-12-17
- **Scope:** Temp-only research/prototype; **no repo edits** (`C:\Users\Keshav suthar\Desktop\frost-asr` untouched).
- **Work dir:** `%LOCALAPPDATA%\Temp\opencode\formatting_view\` (`report.json`, `frost_format.py`, `format_view.js`, tests, benchmarks, raw artifacts).
- **Model impact:** 0.6B encoder/TDT never loaded. Only the tiny 7.5 MB sherpa `OnlinePunctuation` model was loaded for one clean apostrophe-preserving test (CPU, 1 thread). No ONNX Runtime heavy loads and no lock use.
- **Corpus:** saved raw outputs only: `results/parakeet06b_v2_local.json` (TV 158 output words / 164 reference words; mic_laptop 154 words), `results/stateful_harden_probe_long.json` (65 non-empty stream texts; 40 long + 16 short + 7 known + 2 speech/synthetic; 6 synthetic silence/noise items excluded), and `results/combined_stream_eval_sweep_q16.json` config **U24** (60 test-clean + 30 test-other = 90 hyps). Total **157 transcripts, 4,090 words, 268 naive sentences**.

---

## TL;DR

1. **Native Parakeet punctuation/case/spacing is already good in English.** On TV + mic_laptop: 42/42 sentences end with terminal punctuation, 0 lowercase sentence starts, 0 spacing defects, 0 missing-apostrophe contractions. Across 157 transcripts native spacing is clean (0 double spaces, 0 space-before-punctuation, 0 missing space after punctuation/comma, 0 spaced-apostrophe artifacts).
2. **Detokenization is already correct.** `tokens.txt` punctuation tokens never carry the `▁` word-boundary marker; the apostrophe is one token (id 844) that joins both sides. Existing `"".join(pieces).replace("▁", " ").strip()` needs no formatting-specific change. Optional defensive helper only strips `<unk>`/`<blk>` and collapses repeated spaces.
3. **Do not add a second punctuation model for English Parakeet.** Even after fixing the old apostrophe-stripping bug, `OnlinePunctuation` rewrites 28/158 TV words and 31/154 mic words, capitalizes `Inch/Watt/Loudspeakers`, lowercases `TVs/UIs`, moves commas and flips a question mark. Native wins.
4. **Build a pure derived formatting view instead:** raw committed text/tokens stay immutable; formatted view = safe surface spacing + safe sentence caps + conservative ITN + sentence/paragraph segmentation. Prototype passes 94 assertions (+ existing `tests/test_itn.py` 3/3).
5. **Streaming-safe design:** format only up to the last confirmed sentence boundary; stable prefix never changes; tail stays raw (default, no flicker) or provisional; `finalize()` formats the remainder. Verified 155/155 `finalize == format_text`, stable monotonic, raw round-trip 155/155.
6. **Cost is negligible:** Python p50 **425 µs** (TV, 158 words), **55–109 µs** per 20–40-word chunk, **8.4 ms** for 3,160 words; Node JS mirror p50 **119–132 µs** full / **15–28 µs** per chunk. Zero encoder/TDT operations.
7. **Raw WER is unchanged by construction.** Typography-only view normalizes identically to raw (65/65 probe, 90/90 sweep). Full ITN view turns number words into digits (`three→3`, `ten→10`) against spelled-number references, so shadow corpus WER rises (5.2607→5.6834% probe, 2.7460→3.1465% sweep); **score WER on raw only**, never on the ITN view without a numeric-aware normalizer.

---

## 1. Native Parakeet Formatting Audit

### 1.1 Headline tables

Naive sentence split (`[.!?]+` + whitespace); abbreviations are not special-cased in the audit, so `fragments ≤2 words` / `no terminal` counts include a few abbreviation artifacts (explained below).

**Table 1a — punctuation, casing, spacing**

| Corpus | Texts | Words | Sents | W/S | `.`/100w | `,`/100w | `?`/100w | apostrophe words/100w | hyphen/100w | `"` / `;` | sent-initial lower | true spacing defects |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| testing_video | 1 | 158 | 14 | 11.29 | 8.23 | 3.16 | 0.63 | 3.80 | 0.00 | 0 / 0 | 0/14 (0%) | 0 |
| mic_laptop | 1 | 154 | 28 | 5.50 | 16.23 | 6.49 | 1.95 | 5.19 | 0.00 | 0 / 0 | 0/28 (0%) | 0 |
| **local both** | 2 | 312 | 42 | 7.43 | 12.18 | 4.81 | 1.28 | 4.49 | 0.00 | 0 / 0 | 0/42 (0%) | 0 |
| probe stream (65) | 65 | 2,059 | 108 | 19.06 | 4.76 | 8.16 | 0.34 | 0.53 | 0.15 | 0 / 0 | 5/108 (4.63%) | 0 |
| probe whole (65) | 65 | 2,115 | 98 | 21.58 | 4.02 | 8.65 | 0.33 | 0.52 | 0.00 | 0 / 0 | 9/98 (9.18%) | 0 |
| sweep U24 | 90 | 1,719 | 118 | 14.57 | 5.53 | 7.56 | 0.58 | 1.11 | 0.23 | 0 / 0 | 4/118 (3.39%) | 0 |
| **all 157 (local+probe stream+sweep)** | **157** | **4,090** | **268** | **15.26** | **5.65** | **7.65** | **0.51** | **1.08** | **0.17** | **0 / 0** | **9/268 (3.36%)** | **0** |

Other punctuation in the 157 transcripts: exclamation 1 (sweep), colon 1 (sweep), semicolons 0, double quotes 0, curly quotes 0, ellipsis 0, percent signs 0, dollar signs 0. TV has 13 periods + 1 question mark = 14 terminals for 14 sentences. Sentence-length distribution: probe p50 17.5 / p95 43.6 / max 61 words (whole: p50 19.5 / p95 50.3 / max 62); sweep p50 12 / p95 35.15 / max 87.

**Table 1b — numbers, units, dates/ordinals**

| Corpus | Digit tokens | Glued digit+unit (`3GB`) | Digit + spaced unit (`65 inch`) | Spelled number tokens | Spelled number + unit | Ordinal words | Month-name tokens | `%` / `$` / AM-PM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| testing_video | 7 (`9, 65, 50, 3GB, 64GB, DDR4, 700`) | 2 (`3GB`, `64GB`) | 2 (`65 inch`, `50 watt`) | 1 (`one` = pronoun) | 0 | 0 | 0 | 0 / 0 / 0 |
| mic_laptop | 0 | 0 | 0 | 1 (`two streams`) | 0 | 0 | 0 | 0 / 0 / 0 |
| probe stream | 0 | 0 | 0 | 17 (literary) | 0 | 1 (`hundredth`) | 0 | 0 / 0 / 0 |
| probe whole | 0 | 0 | 0 | 20 | 0 | 2 | 0 | 0 / 0 / 0 |
| sweep U24 | 1 (`1888`) | 0 | 0 | 16 | 0 | 3 (`sixteenth`, `first`, `eighteenth`) | 5 (mostly modal `may`; date-like `march sixteenth`, `December 1888`) | 0 / 0 / 0 |
| **all 157** | **8** | **2** | **2** | **35** | **0** | **4** | **5** | **0 / 0 / 0** |

### 1.2 Interpretation

- **Punctuation + casing are strong natively, especially conversational TV.**
  - `testing_video`: 14 sentences, every one terminated; commas and question mark natural (`"You know what? Drop your biggest TV problems and I'll tell you if this fixes that."`); `The lag.` is a deliberate fragment, not an error.
  - `mic_laptop`: 28 short sentences, all terminated; 3 question marks, 10 commas; repeated `Hello.` / `Listen.` reflect the speaker's actual repeats, not punctuation errors.
  - Probe and sweep lowercasing is almost entirely **dialogue convention or Libri cut fragments**, not model failure:
    - Post-terminal lowercase is **4/4 dialogue tags after `?`**: `"Shall we make a positive appointment for a particular day and hour? inquired the count."`, `"Annie, is that you? she called out."`, `"I said, where have you been? remarked the other."`, `"What is the tumult and rioting? cried out the squire authoritatively…"`.
    - Utterance-initial lowercase is **5/5 continuation/dialogue fragments**: `"for once in a way I proved a true prophet,"`, `"cried the young ladies…"`, `"but I stayed that spring and built me a boat,"`, `"hopping about like a cat on hot bricks,"`, `"the man replied, The grave digger."`
    - The one clear native casing quirk in 157 transcripts: `SIR march sixteenth.` (sweep `test-clean:387`, lowercase month mid-sentence).
  - 15/268 naive "no terminal punctuation" sentences are LibriSpeech references/segments cut mid-sentence or at a comma, e.g. `"for once in a way I proved a true prophet,"`, `"When it was the seven hundred and eighteenth night,"`, `"Here they all are, said"`; TV/mic are 42/42. This is not a formatting defect to "fix" by inventing punctuation.
- **Punctuation is not deterministic across decodes.** Aligning normalized words between `stream_text` and `whole_text` on the 65 probe items (2,035 matched words): **96.07%** identical raw token form (case+punct), **97.10%** same attached punctuation, **98.92%** same casing. Punctuation differences are mostly optional commas (`flowers` vs `flowers,`, `then,` vs `then`, `him.` vs `him,`). A second punctuation model would overwrite these with a different style—not improve accuracy.
- **Quotes/dialogue are a vocabulary limitation.** `tokens.txt` has **no double-quote token, no semicolon, no curly quotes, no ellipsis token**. Across 157 transcripts: 0 `"`, 0 `“”`, 0 `;`. Dialogue is emitted unquoted (`I have been here this quarter of an hour, replied Lavalier.`). A formatter should not invent quotes; report this as a product limitation.
- **Spacing/detok is clean.** All 157 transcripts: 0 double spaces, 0 leading/trailing whitespace, 0 tabs/newlines, 0 space before `,.;:!?`, 0 missing space after punctuation/comma, 0 spaced-apostrophe artifacts. The single `space_before_apos` hit in probe stream is the legitimate word `'cause` (`"wife beater, 'cause he probably…"`); probe whole has 2 (`'cendiaries'`). Contractions: 44 apostrophe words across 157 texts, all straight `'`; zero unambiguous missing-apostrophe tokens (`dont`, `cant`, `wont`, `im`, `ive`, `didnt`, `doesnt`, `youre`, `theyre`, `thats`, …); the only broad-list hit is `its` (valid possessive). TV examples: `It's, that's, I'm, you'll, you've, I'll`; mic: `Let's, I'm, It's, it's…`.
- **Native numbers are already hybrid/appropriate.** TV uses digits for every concrete quantity (`9, 65, 50, 3GB, 64GB, DDR4, 700`) and spells only the pronoun `one` (`"This one brand…"`). mic spells `two streams`. Libri-style literary text keeps small/round numbers spelled (`three, ten, twenty, eleven, twelve, thirty, five hundred, twenty thousand`); 0 spelled-number+unit phrases in 4,090 words. Glued (`3GB`, `64GB`) and spaced (`65 inch`, `50 watt`) unit styles coexist natively. All of this is exactly why ITN must be a conservative **derived view**.

### 1.3 Detokenization: `.replace("▁", " ").strip()` is correct

No saved piece-level traces exist in the results files, so this was audited from `models-native/parakeet06b-v2/tokens.txt` plus the 4,090-word output audit.

| Vocab fact | Value |
|---|---:|
| Total tokens | 1,025 |
| Word-start tokens with leading `▁` | 468 |
| Non-word-start tokens | 557 |
| Pure punctuation tokens | 15: `, . ' ? - : ! % $ / £ ¿ ^ € ¡` (plus accented letters) |
| Punct-ish tokens total | 142 |
| Punct tokens with leading `▁` | **0** |
| Apostrophe tokens | 1 (`'`, id 844) |
| Digit tokens | `0 1 2 3 4 5 6 7 8 9` |
| Uppercase-bearing tokens | 111 |
| Double-quote / semicolon / curly-quote tokens | **0 / 0 / 0** |

Synthetic detok checks using actual vocab token shapes:

| Pieces | Existing detok |
|---|---|
| `▁It`, `'`, `s`, `▁a`, `▁65`, `▁inch`, `.`, `▁Next`, `▁line`, `?` | `It's a 65 inch. Next line?` |
| `▁The`, `▁TV`, `▁is`, `▁65`, `▁inch`, `,`, `▁not`, `▁50`, `▁watt`, `.` | `The TV is 65 inch, not 50 watt.` |
| `▁It`, `'`, `s`, `▁3GB`, `▁RAM`, `,`, `▁64GB`, `▁storage`, `.` | `It's 3GB RAM, 64GB storage.` |

**Why it works:** spaces are introduced only by a leading `▁` on word-start tokens; punctuation tokens and the apostrophe token have no `▁`, so they attach on the correct side; no token contains multiple `▁` and there is no standalone `▁` token, so double spaces cannot be produced. Only 5 pure punctuation tokens (`, . ' ? - : ! % $`) are practically emitted by the English model; the rest are multilingual IPA/accent inventory.

**Verdict:** no detok rewrite needed. Recommended exact rules:

1. Canonical raw detok stays `"".join(pieces).replace("\u2581", " ").strip()`.
2. Optional defensive helper (not required on 4,090 words): skip `<unk>`/`<blk>` pieces, replace `▁` with space, collapse `2+` spaces, strip. Never mutate stored `piece`/trace values.
3. Keep `append_segment_text` adding one space between committed segments; keep raw segments; apply all formatting only in the view.
4. If a future model emits `▁` on punctuation, add a view-level normalization (`space before punctuation -> attach`) rather than changing TDT/token traces.

### 1.4 Existing `frost/view/itn.py` bugs found (prototype fixes these)

| Input | Existing `itn_view` | Prototype | Issue |
|---|---|---|---|
| `sixty five inch.` | `65-inch` | `65-inch.` | drops trailing period on number/unit token |
| `one hundred twenty kg` | `100 20-kg` | `120-kg` | only supports optional `and` after hundred |
| `one thousand two hundred kg` | `1000 200-kg` | `1200-kg` | single-level multiplier only |
| `twenty two, and thirty one` | `20 2 and 31` | `22, and 31` | tens+ones fails when ones token has punctuation |
| `two point five gb` | `2 point 5-GB` | `3.5-GB` for `three point five gb` | no decimal parsing |
| `five percent` | `5 percent` | `5%` | no percent grammar |
| `twenty-one` | unchanged | `21` | no hyphenated cardinal support |
| `one hundred and twenty kg` | `120-kg` | `120-kg` | existing contract preserved |

---

## 2. Prototype: Derived Formatting View

**Files:** `frost_format.py` (formatter + ITN + segmentation + exports + streaming view), `format_view.js` (lightweight JS mirror for latency only), `run_tests.py` (94 assertions, 0 failures), `evaluate_format.py`, `tokens_summary.py`, `test_punct_clean.py`.

### 2.1 Pipeline

```
raw committed string (immutable)
  └─ surface()               whitespace / safe punctuation spacing, idempotent, no invention
      └─ capitalize_sentences()  safe sentence-initial caps, acronyms, pronoun I, dialogue-tag guard
          └─ itn_text()          conservative inverse text normalisation + ambiguity guards
              ├─ split_sentences() / split_paragraphs()   display/export layout
              └─ format_text() / format_document() / export_txt() / export_srt() / export_vtt()
Streaming path: StreamingFormattedView.append_commit(raw_delta) -> stable + tail -> finalize()
```

- **Surface:** collapses whitespace, trims, removes space before `,.;:!?`, fixes `50 %`→`50%`, `$ 5`→`$5`, `10 : 30`→`10:30`, `done.Next`→`done. Next` (lowercase previous only, avoids `U.S.A`), ensures space after `,;:!?` before letters. It never adds missing terminal punctuation, quotes, or words. Fast path returns text unchanged if no pattern matches; **0 surface changes** were needed on all 157 real transcripts.
- **Safe capitalization:** sentence starts after confirmed boundaries; protected forms (`iPhone, iOS, iPad, iMac, macOS, eBay, pH, mRNA, …`), dotted acronyms (`U.S.`, `U.K.`), common lowercase acronyms (`tv→TV, uis→UIs, api→API…`), standalone pronoun `i`/`i'm`/`i've`/`i'll`/`i'd`→`I…`.
  - **Dialogue-tag guard:** lowercase after `?`/`!` is kept if the next 4 words contain a dialogue verb (`said, asked, inquired, replied, cried, called, remarked, exclaimed, …`): `"…? she called out."` stays lowercase. Initial utterance-start lowercasing still capitalizes `"for once…"` → `"For once…"` and `"cried the young ladies…"` → `"Cried the young ladies…"` (display convention; `capitalize=False` disables).
- **Sentence/paragraph segmentation:** handles `. ! ?`, closing quotes/brackets, abbreviations (`Mr., Mrs., Ms., Dr., Prof., Sr., Jr., St., vs., etc., e.g., i.e., a.m., p.m., months`), dotted acronyms, single initials, decimals, ellipsis. Paragraphs default to 3 sentences or ≥70 words, joining sentences with spaces and paragraphs with blank lines; explicit blank lines are respected.

### 2.2 ITN grammar and guards

**Convention check:** `tests/test_itn.py` locks hyphenated digit–unit forms: `sixty five inch → 65-inch`, `three gb → 3-GB`, `fifty watt → 50-watt`, `one hundred and twenty kg → 120-kg`. Prototype **keeps that convention** for generated/rewritten units. Typographically `65-inch TV` and `50-watt speakers` are natural; `3-GB RAM` is less standard than `3 GB RAM` or native `3GB`, but changing it would break documented tests. Native glued `3GB`/`64GB` **pass through unchanged by default** (already compact; no reason to make correct raw text worse); `canonicalize_glued=True` produces `3-GB`/`64-GB` if product wants one uniform style. Predicative use (`"It is 65-inch"`) is a minor residual convention risk.

| Rule | Behavior | Example |
|---|---|---|
| Cardinal words | 0–999,999; ones/teens/tens(+ones), hyphenated `twenty-one`, optional `and` after hundred/thousand, multi-scale, decimals | `one hundred twenty kg → 120-kg`; `one thousand two hundred kg → 1200-kg`; `three point five gb → 3.5-GB`; `2026` for `two thousand twenty six` |
| Units | existing 14 units + full-word aliases (kilogram, kilometer, centimeter, millimeter, millisecond, kilobyte–terabyte, kilowatt, megawatt, hertz–gigahertz, megapixel); `N unit → N-unit`; spaced digits+unit → hyphenated; native glued pass-through default | `four gigabytes → 4-GB`; `two point four gigahertz → 2.4-GHz`; `65 inch → 65-inch`; `3GB` stays `3GB` |
| Percent | `<num> percent` or `per cent → N%` (no hyphen; decimal OK) | `five percent → 5%`; `five per cent → 5%`; `three point five percent → 3.5%` |
| Currency | dollars/euros (plural; singular only for 1) → `$N`/`€N`; optional `and N cents → $N.NN`; ambiguous nouns pass whole | `five dollars → $5`; `five dollars and fifty cents → $5.50`; `five pounds` unchanged; `five dollars and fifty` unchanged (flag) |
| Dates | `Month [the] <day 1..31>` (ordinal or cardinal) → `Month N`; `the <ordinal> of Month → the Nth of Month`; lowercase `may/march/august` are not months (flag) | `January fifth → January 5`; `January twenty first → January 21`; `the fifth of January → the 5th of January`; `SIR march sixteenth.` unchanged (flag) |
| Times | hour 1–12 + (`o'clock` \| AM/PM \| minute≥10 + AM/PM \| `oh`+digit + AM/PM); no bare `three thirty` | `three pm → 3 PM`; `at three thirty pm. → at 3:30 PM.`; `three oh five pm → 3:05 PM`; `three o'clock → 3 o'clock`; `three thirty` unchanged |
| Ordinals | only date contexts; standalone/prose ordinals and ordinal compounds pass through | `first place`, `the first time`, `the seven hundred and eighteenth night` unchanged; latter flagged |
| `one` guard | bare `one` stays word unless range endpoint, unit, percent, currency, or scale | `one brand → one brand`; `one of them` unchanged; `one to two → 1 to 2`; `one percent → 1%`; `one hundred → 100` |
| Archaic / list `and` | simple `X and Y` without scale → whole raw pass + flag | `eight and thirty` unchanged (flag); `twenty two, and thirty one → 22, and 31` (comma = list) |
| Adjacent number phrases | consecutive cardinal phrases → whole raw pass + flag | `nineteen ninety four`, `twenty twenty six`, `nine eleven`, `three thirty` unchanged |
| Ranges | `to/or/versus/vs/through` convert both endpoints consistently | `one to two → 1 to 2`; `two or three → 2 or 3` |
| Other units/nouns | not hyphenated unless in unit table; time/weight nouns stay separate | `two seconds → 2 seconds` (not `2-seconds`); `five miles` stays `5 miles` |

### 2.3 Formatting results on saved transcripts

| Set | Texts | Formatted ≠ raw | Surface changed | Case changed | ITN rewrites | Guard flags |
|---|---:|---:|---:|---:|---|---|
| testing_video | 1 | 1 | 0 | 0 | unit ×2 (`65-inch`, `50-watt`) | `one_guard` ×1 |
| mic_laptop | 1 | 1 | 0 | 0 | number ×1 (`two → 2`) | — |
| probe stream (65) | 65 | 9 | 0 | 2 | number ×8 | `one_guard` ×6, `ambiguous_and_sequence` ×1 |
| sweep U24 (90) | 90 | 9 | 0 | 3 | number ×6 | `one_guard` ×7, `ambiguous_month_lowercase` ×4, `ordinal_compound_passthrough` ×1 |

### 2.4 Before / after examples

**testing_video** (only two changes; paragraphs = 5)

- Raw: `… It's a 65 inch mini LED TV with 50 watt loudspeakers. … So this has got 3GB RAM, a fast 64GB DDR4 storage and a fast Media Tech Pentonic 700 chipset. … You know what? Drop your biggest TV problems and I'll tell you if this fixes that.`
- Formatted: `… It's a 65-inch mini LED TV with 50-watt loudspeakers. … So this has got 3GB RAM, a fast 64GB DDR4 storage and a fast Media Tech Pentonic 700 chipset. … You know what? Drop your biggest TV problems and I'll tell you if this fixes that.`
- Guard: `This one brand…` stays `one` (pronoun), not `1 brand`.
- Paragraphs (first 2 of 5): `This one brand is finally fixing the biggest TV problem we all face. The lag. This is called the Lumio Vision 9.` / `It's a 65-inch mini LED TV with 50-watt loudspeakers. But that's not the crazy part. I'm sure you'll agree most of the TVs have sluggish UIs and it just takes forever to open an app or even search for something.`

**mic_laptop** (one change; rest identical; paragraphs = 10)

- Raw: `… I have to make some STT models, two streams, some perfect speech to text. …`
- Formatted: `… I have to make some STT models, 2 streams, some perfect speech to text. …`

**Probe / sweep examples**

| ID | Raw → Formatted (changed fragment) | Effect / note |
|---|---|---|
| probe `test-clean_long:1705` | `…surrounded by at least twenty cats…` → `…at least 20 cats…` | number rule |
| probe `test-other_long:173` | `…eleven cubits high… in two ranks…` → `…11 cubits high… in 2 ranks…` | two number rules |
| probe `test-other_short:1280` | `…the two picked up their whimpering captive.` → `…the 2 picked up their whimpering captive.` | **risk:** bare pronoun-like `two`; optional conservative profile needed |
| probe `test-clean_long:464` | `…said all three, and…` → `…said all 3, and…` | bare number; stylistic |
| probe `test-clean_short:886` | `for once in a way I proved a true prophet,` → `For once in a way I proved a true prophet,` | utterance-start cap; no terminal punctuation invented |
| probe `test-clean_short:1561` | `cried the young ladies, and they quickly put out the fire.` → `Cried the young ladies, and they quickly put out the fire.` | utterance-start cap |
| probe `test-clean_long:319` | `…not more than eight and thirty, of fair complexion…` → **unchanged** | flagged `ambiguous_and_sequence` (archaic 38) |
| probe `test-other_long:2574` | `…? inquired the count. …` → **unchanged** | lowercase dialogue tag after `?` preserved |
| sweep `test-clean:559` | `…fascination of twenty thousand leagues…` → `…fascination of 20000 leagues…` | number rule |
| sweep `test-clean:1204` | `I got in about ten minutes ago.` → `I got in about 10 minutes ago.` | number rule |
| sweep `test-other:1649` | `When it was the seven hundred and eighteenth night,` → **unchanged** | flagged `ordinal_compound_passthrough` |
| sweep `test-clean:387` | `SIR march sixteenth.` → **unchanged** | flagged `ambiguous_month_lowercase`; native casing not silently rewritten |
| sweep `test-clean:2451` | `…divided into two classes…` → `…divided into 2 classes…` | number rule; `may` flagged as ambiguous month token and left |
| sweep `test-clean:2193` | `What is the tumult and rioting? cried out the squire authoritatively, and…` → **unchanged** | dialogue tag guard |

**Synthetic grammar checks (prototype test suite, 94 assertions)**

| Raw | Formatted | Note |
|---|---|---|
| `sixty five inch TV` | `65-inch TV` | existing convention |
| `three gb of storage.` | `3-GB of storage.` | existing convention + period preserved |
| `one hundred and twenty kg` | `120-kg` | existing convention |
| `one hundred twenty kg` | `120-kg` | no `and` under hundred |
| `one thousand two hundred kg` | `1200-kg` | multi-scale |
| `two point four gigahertz` | `2.4-GHz` | decimal + full unit |
| `five percent` / `five per cent` | `5%` / `5%` | percent |
| `five dollars and fifty cents` | `$5.50` | currency + cents |
| `five dollars and fifty` | `five dollars and fifty` | guarded; flag `ambiguous_currency_ellipsis` |
| `five pounds` | `five pounds` | guarded `ambiguous_number_noun` (weight vs currency) |
| `January fifth` / `the fifth of January` | `January 5` / `the 5th of January` | date |
| `three thirty pm` / `three o'clock` | `3:30 PM` / `3 o'clock` | time |
| `three thirty` | `three thirty` | ambiguous time pass-through |
| `one brand` | `one brand` | pronoun one-guard |
| `one to two` | `1 to 2` | range endpoints convert together |
| `eight and thirty` | `eight and thirty` | archaic compound guard |
| `nineteen ninety four` | `nineteen ninety four` | adjacent number guard |
| `seven hundred and eighteenth night` | `seven hundred and eighteenth night` | ordinal compound guard |
| `May first go to the store.` | `May 1 go to the store.` | residual risk: sentence-initial `May` + ordinal could be modal |

### 2.5 Streaming-safe formatting

`StreamingFormattedView(tail_mode="raw" | "provisional")`:

- **Raw is append-only and immutable.** `append_commit(delta)` appends to `_raw`; it never edits earlier raw and never mutates previously formatted sentences. Snapshot includes `raw`, `stable`, `tail_raw`, `tail_formatted`, `formatted`, `version`.
- **Stable prefix = completed sentences only.** A sentence becomes stable only when its terminator is followed by more text (whitespace + next token), with abbreviation/dotted-acronym guards. Once stable, its formatted string never changes → no flicker, no ITN reversion.
- **Tail policy:**
  - `tail_mode="raw"` (default): tail is surface-normalized raw only; zero revision until boundary/finalize. A trailing `"hello , world."` at end of raw is confirmed/formatted only after next commit or `FINAL`; the raw tail is shown meanwhile.
  - `tail_mode="provisional"`: tail preview applies caps/ITN immediately (including `three` → `3`, then `three gb` → `3-GB` as words commit); only the replaceable/dim tail may revise.
- **Finalize:** `finalize()` formats remaining tail sentence-by-sentence with rolling dialogue-tag context. Verified `finalize.formatted == format_text(raw)` **155/155** (65 probe + 90 sweep, 211 simulated commits), stable prefix monotonic **True**, raw round-trip **155/155**, TV 6 chunks / mic 7 chunks.
- **Raw commits never change:** snapshots' `raw` equals concatenated deltas (round-trip), raw `format_text` never mutates input (hash-checked); no raw transcript or WER path calls the formatter.
- **Fallback rule:** in `StatefulParakeetSession.finish()`, if `replaced_provisional=True` / `text_source="fallback_whole"`, reset and rebuild the formatted view from the fallback raw text (replacement, not append).

---

## 3. Zero-Latency / Cost Measurement

Method: Python 3.11, pure-Python formatter only (no model/ORT imports), `perf_counter_ns` wall-clock over inner batches on shared laptop CPU (other swarm evals active); median (p50) is the robust estimate, p95/mean shown for spread. Windows `process_time_ns` has 15.625 ms granularity and was unusable per call. JS is Node v23.7.0 with the regex/lightweight mirror.

### 3.1 Python

| Workload | Words | p50 µs | Mean µs | p95 µs | Notes |
|---|---:|---:|---:|---:|---|
| testing_video full | 158.0 | **425.1** | 432.7 | 500.4 | no-ITN mean 213.5; audit 526.9; document 552.9; legacy `itn_view` 110.0 |
| mic_laptop full | 154.0 | **454.2** | 465.5 | 536.2 | no-ITN mean 271.5; document 610.6 |
| probe 65 utts | 31.7 avg | 88.2 | 90.6 | 197.4 | includes short and long items; min 10.5 |
| sweep U24 90 utts | 19.1 avg | 46.9 | 56.5 | 123.2 | |
| all 157 utts | 26.1 avg | 61.9 | 76.3 | 172.5 | |
| chunk 20w (n=168) | 18.9 | **55.1** | 59.6 | 90.8 | p99 135.1; no-ITN mean 29.1 |
| chunk 30w (n=85) | 28.0 | **81.4** | 85.1 | 121.8 | p99 179.8; no-ITN mean 42.7 |
| chunk 40w (n=44) | 38.6 | **109.0** | 114.3 | 172.9 | p99 219.2; no-ITN mean 51.7 |
| incremental append, 20w raw tail | 18.9 | 49.9 | 63.0 | 148.7 | 639 feeds; finalize p50 120.0 |
| incremental append, 30w raw tail | 28.0 | 67.5 | 86.7 | 190.3 | 351 feeds; finalize p50 150.2 |
| incremental append, 40w raw tail | 38.6 | 90.5 | 116.8 | 224.6 | 207 feeds; finalize p50 156.3 |
| incremental append, 20/30/40w provisional tail | ~19–39 | 126.5 / 177.4 / 184.1 | 146.6 / 228.4 / 194.7 | 265.3 / 417.3 / 299.7 | only tail preview re-formats |
| long transcript (TV ×20, 3,160 words) | 3,160 | **8,441** (8.44 ms) | 8,549 | 9,147 | no-ITN mean 4,313 µs; incremental build 106 chunks total 195.8 ms (raw unchanged) |

### 3.2 JS mirror estimate (Node, server-side Python remains source of truth)

| Workload | Words | p50 µs | Mean µs | p95 µs |
|---|---:|---:|---:|---:|
| testing_video full | 158 | 118.6 | 167.2 | 367.2 |
| mic_laptop full | 154 | 132.2 | 158.9 | 264.7 |
| probe 65 utts | 31.7 avg | 26.1 | 31.4 | 76.3 |
| sweep U24 90 utts | 19.1 avg | 12.1 | 15.7 | 36.1 |
| chunk 20w / 30w / 40w | 19 / 28 / 39 | **15.0 / 20.2 / 27.9** | 17.2 / 23.3 / 33.6 | 30.8 / 45.1 / 61.8 |
| long 3,160 words | 3,160 | 2,212 (2.21 ms) | 2,486 | 3,356 |

JS mirror covers surface + sentence caps + paragraph split + unit/percent/currency/cardinal/decimal ITN, and matched Python output byte-for-byte on TV and mic_laptop; Python date/time/ordinal/legacy guards are not ported, so treat JS as a latency estimate, not a parity contract. UI should normally render server-sent formatted fields.

**Zero-latency verdict:** Python formatting costs **0.006–0.009% of the 1.28 s encoder chunk cadence** for a 30-word chunk (`81 µs / 1.28 s`), and even full 158-word transcript formatting is ~0.033% of one chunk. It touches no ORT session, no TDT state, no model weights, no I/O, no thread handoff. It is invisible next to the existing ~250 ms encoder chunk and multi-second commit lag.

### 3.3 Raw transcripts / WER unchanged by construction

| Check | Result |
|---|---|
| Raw string hash before/after `format_with_audit` | identical every text (157/157) |
| `raw` in formatter result | same object/string as input |
| Raw round-trip through `StreamingFormattedView` (simulated commits) | 155/155; TV 6 chunks, mic 7 chunks |
| Stable prefix monotonic across commits | True (155/155) |
| `finalize().formatted == format_text(raw)` | 155/155 |
| `frost.wer` normalised string, typography-only view vs raw | identical **65/65** probe, **90/90** sweep |
| Corpus WER, probe 65 (ref vs stream_text) | raw **5.2607%** = typography-only **5.2607%**; full formatted **5.6834%** (7/65 normalized strings changed by number→digit) |
| Corpus WER, sweep U24 90 | raw **2.7460%** = typography-only **2.7460%**; full formatted **3.1465%** (6/90 changed) |
| Raw WER before/after merely calling formatter | identical |

**Why formatted WER differs:** `frost.wer` lowercases and maps punctuation to spaces, so `65 inch → 65-inch` and caps/whitespace are normalization-invisible; but `three → 3`, `ten → 10`, `twenty thousand → 20000` change normalized tokens versus Libri references that spell numbers. That is a view/ref convention mismatch, not acoustic error. **Rule: compute WER/CER on raw committed text; if formatted-view WER is ever reported, use a numeric-aware normalizer and label it separately.**

---

## 4. Neural Punctuation Evidence and Decision

| Path | Size | Load | Decode time | Raw token edits vs native (TV / mic) | Verdict |
|---|---:|---:|---:|---:|---|
| **Native Parakeet** | 0 extra | 0 | 0 | 0 / 0 (reference) | **Keep** |
| sherpa `OnlinePunctuation` (old Dec-14 test, apostrophes stripped by input regex) | 7.49 MB (bpe 149 KB) | 15.20 s cold | 1.148 s TV / 0.018 s mic | 39 / 51 | Bad artifacts: `It S.`, `that S,`, `I m`, `you ll`, `Let s`, lowercased `tvs/uis`, flipped `?` |
| sherpa `OnlinePunctuation` **clean retest** (only sentence punct stripped; apostrophes preserved; lowercased) | 7.49 MB | 0.37 s warm (OS/ORT cache after prior run) | 0.048 s TV / 0.033 s mic | **28 / 31** | Apostrophes kept 6/6, 8/8; 0 spaced artifacts — old `It S.` was input stripping, **not** model. Still worse than native |
| `OfflinePunctuation` CT-Transformer zh+en int8 (old Dec-14 test) | 75.5 MB | 15.39 s cold | 0.193 s TV | 50 / — | Emits CJK `。` (print failure at position 55); clean retest not possible (temp model dir removed); clearly dominated |

**Clean online retest details** (this run, `punct_clean_results.json` in report JSON):

- Input example: `this one brand is finally fixing the biggest tv problem … it's a 65 inch mini led tv with 50 watt loudspeakers … 3gb ram a fast 64gb ddr4 storage …`
- Output: `This one brand is finally fixing the biggest TV problem. We all face the lag. This is called the Lumio Vision 9. It's a 65 Inch mini LED TV with 50 Watt Loudspeakers. But that's not the crazy part. I'm sure you'll agree. Most of the tvs have sluggish uis, And it just takes forever… 64GB, DDR4 storage and a fast media tech, Pentonic 700 chipset and numbers aside… The apps open, Crazy Fast clicks register… So if you've ever used An Apple TV, This comes very close to that. You know what? Drop your biggest TV problems? And I'll tell you if this fixes that`
- 17 diff ops on TV (28 word-level edits), 13 on mic (31 edits). Native punctuation counts TV `. 13 / , 5 / ? 1`; clean punct `. 11 / , 9 / ? 2`. Mic native `. 25 / , 10 / ? 3`; clean punct `. 19 / , 14 / ? 3`.
- Even with apostrophes preserved, `OnlinePunctuation` capitalizes units (`Inch`, `Watt`, `Loudspeakers`), lowercases acronyms (`tvs`, `uis`), changes sentence boundaries and a question mark, and drops the final period.

**Decision:** **Do not run a second punctuation model for English Parakeet.** Its native output already carries better punctuation/casing than both small punctuation models, and formatting must not overwrite good raw text. Revisit neural punctuation only for backbones without native punctuation/casing (e.g. IndicConformer / Hindi-Hinglish paths), and evaluate there separately. If ever used, preserve input apostrophes and do not feed already-punctuated native text.

---

## 5. Recommended Architecture and Integration Contract

### 5.1 Architecture

```
Parakeet encoder/TDT (unchanged)
  └─ TokenEvent/pieces ──► pieces_to_text ──► RAW committed channel (immutable, WER/evidence gate)
                                                   │
                                       ┌───────────┴────────────┐
                                       ▼                        ▼
                          StreamingFormattedView        raw export / logs / WER
                          (pure Python, O(ms) total)
                                       │  stable (append-only) + tail (raw/provisional)
                                       ▼
                SSE commit/final events: raw `text` unchanged + formatted fields
                                       ▼
                 Web UI toggle Raw | Formatted, paragraphs, stable + tail, export
                                       ▼
                txt / optional SRT/VTT (TokenEvent start_time_s/end_time_s or t_s/frame)
```

- **Single source of truth = raw committed text.** Formatted view is a separate string/channel with version and toggle; it never feeds the recognizer, emission/evidence gate, fallback logic, or WER.
- **Server-side formatting by default** (Python, sub-ms; SSE carries formatted fields). JS mirror is optional for client-side toggle only.
- **No new model, no extra lock, no encoder/TDT changes.**

### 5.2 SSE / UI fields (suggested)

Start request optional knobs: `{"formatting": true, "itn": true, "canonicalize_glued": false, "tail_mode": "raw"}` (profiles: `raw`, `typography`, `full`).

`commit` event (existing `text` field unchanged):
```json
{
  "type": "commit",
  "text": " raw committed delta (unchanged) ",
  "formatted_stable": "newly finalized formatted sentence(s)",
  "formatted_tail": "tail preview (raw or provisional)",
  "formatted": "full formatted view so far",
  "raw": "full raw committed so far (optional)",
  "format_version": 1,
  "start_s": 12.34,
  "end_s": 15.10
}
```
`prov` event: existing raw snapshot `text` unchanged; optional `formatted_tail` (capitalize disabled for mid-sentence tails). `final` event: `text` raw unchanged + `formatted`, `paragraphs`, `raw`, optional `cues`. The UI keeps `committed_stable_formatted` (append-only) + `tail_preview` (dim/replaceable) + raw committed text; `aria-live` only on the stable region; Raw/Formatted toggle; export buttons. `start_s`/`end_s` are optional for exports; `EnglishVadSegmentSession` `TokenEvent` already has `start_time_s`/`end_time_s`, while `live_local_server.py` currently discards them.

### 5.3 Integration points

| Component | Contract / change |
|---|---|
| **New `frost/view/format.py`** | Promote `frost_format.py`: `surface`, `sentence_spans`/`split_sentences`, `capitalize_sentences`, `itn_text`, `format_text`/`format_with_audit`, `split_paragraphs`, `format_paragraphs`/`format_document`/`export_txt`, `export_srt`/`export_vtt`/`export_timed`, `StreamingFormattedView`. Pure functions, no model deps. |
| **`frost/view/itn.py`** | Extend grammar and fix bugs while keeping `itn_view(text)->str` and existing test outputs. Existing `tests/test_itn.py` 3/3 pass unchanged. |
| **`frost/stream/stateful_encoder.py`** | No changes to encoder graph, TDT decoder, `IncrementalTDT`, `TokenEvent` (`index, frame, token, piece, t_s, lag_s, chunk, chunk_audio_ready_s`), `pieces_to_text`, or fallback computation. Optional convenience: `StatefulParakeetSession` holds a `StreamingFormattedView`, feeds committed pieces, exposes optional formatted fields on `StepResult`/properties; on fallback finish (`replaced_provisional=True`, `text_source="fallback_whole"`) reset/rebuild view from fallback raw; `reset()` resets view. Raw `text`/tokens/timings untouched. |
| **`web_ui/server.py`** | Session-level `StreamingFormattedView`; append committed raw deltas; attach formatted fields to SSE `commit`/`final`; keep `text` raw. Optional `/api/export?sid=&format=txt|srt|vtt`. Pass start knobs. |
| **`web_ui/index.html`** | Render stable formatted + replaceable tail / paragraphs; Raw/Formatted toggle; copy/export; keep existing raw `committedText` used by FINAL and diagnostics; no heavy client-side formatter needed. |
| **`experiments/live_local_server.py` + `live_local_worker.py`** | Keep `COMMIT/PROV/FINAL` raw lines backward compatible; forward `start_time_s`/`end_time_s` (e.g. extra tab field or JSON metadata) for SRT/VTT; formatting can be done in web server, or worker can emit optional formatted fields. |
| **`scripts/mic_client.py`** | Keep `FINAL`/`COMMIT` raw; add `--format`/`--view formatted` printing `FINAL-FORMATTED`; preserve `--itn` as alias using new `format_text`; optional `--export-txt PATH`. |
| **`scripts/run_demo.py`** | Add `--format` flag to print formatted final/commits alongside raw; WER remains on raw. |
| **Exports (optional)** | `txt`: `format_document`/`export_txt` (blank-line paragraphs). `SRT/VTT`: `export_timed` on raw commit chunks + `export_srt`/`export_vtt`; cue timing from `TokenEvent.start_time_s/end_time_s` (VAD commits) or `TokenEvent.t_s = (frame+1)*0.08s` (stateful encoder; first/last token of sentence); fallback uses fallback trace timings. `export_timed` avoids recasing mid-sentence fragments. |

**SRT/VTT layout example** (`export_timed` + `export_srt`/`export_vtt` on the first two raw TV chunks; timings below are **illustrative only**, not measured audio alignment):

```srt
1
00:00:00,000 --> 00:00:04,200
This one brand is finally fixing the biggest TV problem we all face. The lag.

2
00:00:04,200 --> 00:00:08,000
This is called the Lumio Vision 9. It's a 65-inch mini LED TV with 50-watt loudspeakers.
```

```vtt
WEBVTT

1
00:00:00.000 --> 00:00:04.200
This one brand is finally fixing the biggest TV problem we all face. The lag.

2
00:00:04.200 --> 00:00:08.000
This is called the Lumio Vision 9. It's a 65-inch mini LED TV with 50-watt loudspeakers.
```

---

## 6. Ambiguity / Risk List

| # | Area | Severity | Example / risk | Handling |
|---|---|---|---|---|
| R1 | Bare numbers / pronoun use | Medium | `the two picked up` → `the 2 picked up`; `all three` → `all 3` | Existing ITN semantics kept; offer optional `bare_numbers=False` profile (measurements/dates/times/currency/decimals/scales only). |
| R2 | Archaic / adjacent numbers | Low | `eight and thirty` (38), `nineteen ninety four`, `twenty twenty six`, `nine eleven`, `three thirty` | Whole-phrase pass-through + flags; never `19 94` / `8 and 30`. |
| R3 | Ordinals in prose | Low | `the hundredth part`, `seven hundred and eighteenth night`, `first sleep` | Convert only in date contexts; ordinal compounds pass + flag. |
| R4 | Date ambiguity | Low | lowercase `march sixteenth`, `may first go`; sentence-initial `May first go` can look like a date | Lowercase `may/march/august` not treated as months (`ambiguous_month_lowercase`); `May first` at utterance start is residual risk. |
| R5 | Time ambiguity | Low | `three thirty` without AM/PM; `three five pm`; dialect `half three` | Only `H:MM/H AM/PM`/`o'clock` deterministic patterns convert; bare passes. |
| R6 | Currency ambiguity | Low | `five pounds` (weight vs UK currency), `five cents`, `five dollars and fifty` | Only dollars/euros (+ optional `and N cents`) convert; ambiguous nouns/ellipsis pass + flag. |
| R7 | Unit hyphenation convention | Medium | `3-GB` non-standard but locked by `tests/test_itn.py`; `It is 65-inch` predicative | Keep repo hyphen convention for generated ITN; native `3GB/64GB` pass by default; `canonicalize_glued=True` for uniform `3-GB`; future optional attributive-only style. |
| R8 | Safe caps vs dialogue style | Low | `? she called out.` is valid fiction lowercase; `for once in a way…` is Libri cut | Dialogue-tag guard preserves lowercase after `?/!`; utterance-start lowercased is capitalized for display; `capitalize=False` disables. |
| R9 | Missing quote/semicolon capability | Medium | vocab has no `"`, `;`, curly quotes; dialogue unquoted | Do not invent quotes/punctuation; native punctuation retained; report limitation. |
| R10 | Punctuation non-determinism | Low | stream vs whole 97.10% word-punctuation agreement; optional commas vary | Never second-guess committed punctuation with another model; preserve native decode. |
| R11 | WER scoring | Medium | ITN number→digit changes normalized string vs spelled refs (+0.42/+0.51 pp shadow WER) | Score WER on raw only; typography-only view is normalization-identical (65/65, 90/90). |
| R12 | Streaming tail flicker | Low | trailing sentence not confirmed yet; provisional `three` → `3-GB` revision | Stable prefix only at confirmed boundaries; tail raw (default) or provisional/dim; finalize once at FINAL; verified 155/155. |
| R13 | Fallback replacement | Medium | `StatefulParakeetSession.finish()` may replace provisional text with `fallback_whole` | Reset/rebuild `StreamingFormattedView` from fallback raw when `replaced_provisional=True`; never append fallback onto old view. |
| R14 | Locale / other backbones | Medium | Hindi/Hinglish engines emit Devanagari/Hinglish and lack native caps/punct; unit/currency conventions differ | This view is English-Latin only; separate rules/eval for other engines; neural punctuation only for punctuation-less backbones. |
| R15 | Units left unhyphenated | Low | `two seconds` → `2 seconds` (not `2-seconds`); `five miles` stays `5 miles` | Conservative: hyphen only listed measurement units; time/other nouns get bare number formatting. |

---

## 7. Effort Estimate

| Work item | Scope | Engineer-days |
|---|---|---:|
| Core format layer | Promote `frost_format.py` → `frost/view/format.py`; fix/extend `frost/view/itn.py`; port 94 assertions + property/idempotence/streaming tests | 0.5–1.0 |
| Web UI + SSE | Per-session view in `web_ui/server.py`; SSE formatted fields; Raw/Formatted toggle, paragraphs, stable/tail styling, copy/export buttons | 0.5–1.0 |
| Protocol + CLI | `live_local_server`/`live_local_worker` timestamp/metadata forwarding; `mic_client --format/--export-txt`; `run_demo --format` | 0.5–1.0 |
| Stateful session fields (optional) | `StatefulParakeetSession` view wiring, optional `StepResult` fields, fallback rebuild, tests | 0.5–1.0 |
| Exports (optional) | `/api/export` txt/srt/vtt, sentence-to-timestamp alignment, tests | 0.5–1.5 |
| QA validation | Toggle/no-flicker check, raw WER regression guard, export check, soak memory | 0.5 |
| **Total core (no optional stateful fields/exports)** | | **2.0–3.5 days** |
| **Total including optional items** | | **3.0–5.0 days** |

No model, training, GPU, or TDT/encoder work is involved.

---

## 8. Temp Artifacts

All under `%LOCALAPPDATA%\Temp\opencode\formatting_view\`:

| File | What |
|---|---|
| `REPORT.md` / `report.json` | This report + complete machine-readable summary (~105 KB) |
| `frost_format.py` | Prototype formatter, ITN, segmentation, streaming view, exports (`run_tests.py`: 94 assertions, 0 failures) |
| `format_view.js` | JS regex/lightweight mirror for latency estimate (Node benchmark) |
| `audit_native.py` / `audit_native.json` | Native formatting audit per corpus/text |
| `tokens_summary.py` / `tokens_summary.json` | Token-vocab + synthetic detok audit |
| `evaluate_format.py` / `format_eval.json` | Formatter changes/flags, WER invariance, streaming checks, examples, paragraphs |
| `bench_format.py` / `bench_python.json` / `bench_python.out.txt` | Python microbenchmarks |
| `bench_js.json` / `bench_js.out.txt` / `bench_js.err.txt` | Node JS microbenchmark + full mirror output |
| `test_punct_clean.py` / `punct_clean_results.json` / `punct_clean.out.txt` | Clean OnlinePunctuation retest with apostrophes preserved |
| `run_tests.py` / `tests.out.txt` | Prototype unit tests |
| `profile_format.py` / `profile.out.txt` | cProfile breakdown used for optimization |
| `inspect_tokens.py`, `inspect_anomalies.py`, `show_transcripts.py`, `test_exports.py`, `punct_offline_clean.out.txt` | Supporting inspection scripts/outputs |
| `build_report_json.py` / `build_report.out.txt` | JSON report assembly |

**Reproduce key checks (from temp dir):**
```powershell
cd $env:LOCALAPPDATA\Temp\opencode\formatting_view
python run_tests.py          # 94 assertions, 0 failures
python audit_native.py       # writes audit_native.json
python tokens_summary.py     # writes tokens_summary.json
python evaluate_format.py    # writes format_eval.json
python bench_format.py       # writes bench_python.json
node format_view.js          # writes bench_js.json
```
(Note: local Python site-packages emits harmless `.pth` processing warnings to stderr in this environment; commands still complete with valid output.)
