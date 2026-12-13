# Engine v1 — what exists, what it honestly is

API (target from blueprint, now real for sherpa backends):

```python
from frost import FrostASR

engine = FrostASR.from_sherpa_indic(model_onnx, tokens, threads=1, step_s=2.0)
# or FrostASR.from_sherpa_transducer(...) / from_sherpa_zipformer2_ctc(...)

session = engine.create_session()
for pcm_chunk in microphone:            # float32 mono, any sr (resampled to 16k)
    for ev in session.push_audio(pcm_chunk, sr):
        if ev.stability == "committed":
            append_immutable(ev.text)    # never changes afterwards (gate-tested)
        else:
            render_provisional(ev.text)  # may be revised
final = session.finalize()               # FinalResult(text, committed_text, mode, metrics)
print(session.certificate)               # mode, encode_once, replayed_audio_s, limitations
```

Demo: `python scripts/run_demo.py --route indic|transducer|zipformer2 --wav ...`
(asserts committed-text immutability live while feeding).

## Modes and measured demo (VM, 1 thread, chunk=320 ms)

| Route | Mode | encode-once | Demo file | Wall RTF | First commit | Replay |
|---|---|---|---|---|---|---|
| Indic sherpa int8 | `blackbox_window` | **No** | MUCS 8 s | 0.25 | at finalize* | 2.68× audio |
| Zipformer-Transducer B | `native_streaming` | Yes (sherpa) | Monsoon 14.1 s | 0.038 | after 2.9 s fed | 0 |
| Zipformer2-CTC A | `native_streaming` | Yes (sherpa) | MUCS 8 s | 0.060 | after 1.6 s fed | 0 |

\* Windowed-prefix hyps at 2–4 s are unstable fragments, so the agreement
gate commits nothing until hypotheses stabilize. Known v1 weakness; fixes to
try: minimum prefix duration before gating, 3-hypothesis agreement, larger
`hold_words`. Final windowed transcript still equals offline-quality text
(prefix re-decode at finalize).

## Emission gate (`frost/emission.py`, unit-tested pure logic)

Commit = agreed prefix of consecutive hyps minus `hold_words` tail.
Committed prefix is immutable by construction; divergences surface as
provisional revisions, never silent rewrites.

## Limitations (v1)

- Windowed mode retains the full utterance buffer and replays prefixes —
  utterance-scale only; long-form needs window-relative trimming + alignment.
- No endpointing, timestamps per word, punctuation/ITN, or beam search.
- Native modes wrap already-streaming models; FROST conversion (reflow)
  remains gated by the Phase-3 stale-horizon WER test — see
  `docs/PHASE1_FALSIFICATION.md`. Nothing here claims frozen Indic/Whisper
  encode-once streaming.
- Quality ceilings are the underlying models' (Candidate A/B weak; Indic
  windowed ≈ offline minus agreement losses).
