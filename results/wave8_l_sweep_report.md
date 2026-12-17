# Left-window (L) sweep for masked Parakeet 0.6B encoder

- Model: `models-native/parakeet06b-v2` encoder patched with `experiments/causal_mask_experiment.py --L <L> --R 16`
- Eval: `experiments/causal_mask_libri.py` (sherpa greedy TDT, LibriSpeech 60 test-clean + 30 test-other, same sampling/settings as baseline)
- Window: keys allowed when `q - L <= k <= q + R` (inclusive), encoder frame = 80 ms
- Baseline `L=-1` (unlimited left, `R=16`) is from the prior `mask_libri_sweep.json` run; identical script/data.
- Machine-readable results: `%LOCALAPPDATA%\Temp\opencode\l_sweep.json`

| L (frames) | Left context (s) | KV window L+R+1 (frames / s) | Clean WER | Clean CER | Other WER | Other CER |
|---:|---:|---:|---:|---:|---:|---:|
| -1 (unlimited) | unlimited | unbounded | 3.07% | 1.53% | 3.46% | 1.34% |
| 8 | 0.64 | 25 / 2.00 | 3.51% | 1.69% | 6.26% | 2.98% |
| 16 | 1.28 | 33 / 2.64 | 2.98% | 1.41% | 4.94% | 2.56% |
| 32 | 2.56 | 49 / 3.92 | 3.24% | 1.43% | 3.46% | 1.25% |
| 64 | 5.12 | 81 / 6.48 | 3.16% | 1.38% | 3.46% | 1.38% |
| 128 | 10.24 | 145 / 11.60 | 2.89% | 1.34% | 3.62% | 1.41% |
| 256 | 20.48 | 273 / 21.84 | 3.07% | 1.53% | 3.46% | 1.34% |

## Interpretation

- **L >= 32 frames (>= 2.56 s left context) preserves baseline accuracy** on this 90-utterance set. L=32 matches the baseline other WER exactly (3.46%) and is +0.17 pp on clean WER (3.24% vs 3.07%). L=64 is similarly close (+0.09 pp clean, equal other WER, +0.04 pp other CER).
- **L = 8 and L = 16 degrade test-other**: L=8 goes to 6.26% WER / 2.98% CER (vs 3.46% / 1.34%), L=16 to 4.94% WER / 2.56% CER. Clean-set change is smaller (L=8: 3.51%; L=16: 2.98%).
- **Bounded KV cache**: with R=16, a hard left window L bounds attention to L+R+1 = L+17 encoder frames. L=32 therefore bounds KV history to **49 frames (~3.9 s)** without measurable loss on test-other; L=64 bounds it to **81 frames (~6.5 s)**. L=16 would bound it to 33 frames (~2.6 s) at a clear other-set WER cost in this sweep.
- **Caveats**: whole-file masked attention accuracy only (no actual cache implementation/measured memory); sample is small (60+30) so sub-0.2 pp differences are within noise; RTF fields in the JSON are contaminated by shared-host contention and should not be used for speed comparisons. L=256 equals the unlimited baseline because the Libri utterances are shorter than ~20 s of left context.
- No repository edits were made; patched model directories were deleted after each eval.
