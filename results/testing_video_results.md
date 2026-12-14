# Results — testing_video_english_16k.wav (43.4 s)

Reference: whole-file offline Parakeet-110M transcript of the same audio.
Lower WER/CER is better. WER/CER computed with `frost.wer` (normalized).

| System | WER (%) | CER (%) |
|---|---|---|
| Offline Parakeet (reference) | 0.00 | 0.00 |
| Frost live, no intra-commits | 6.36 | 3.37 |
| Frost live, gated 10 s + LA-3 (new default) | 7.51 | 4.45 |
| Frost live, gated 6 s + LA-3 (your run) | 8.09 | 4.69 |
| tiny-eco (local, independent model) | 17.34 | 8.17 |

Notes:
- Frost rows = same Parakeet model as reference; gap = streaming/segmentation cost only.
- tiny-eco row = different model; gap includes its own model errors.
- No human transcript exists yet; correct the reference in
  `results/testing_video_eval.json` for true human WER/CER.
