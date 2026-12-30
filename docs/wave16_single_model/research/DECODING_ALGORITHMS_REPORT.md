> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## Accounting convention and bottom line

- **Committed text** = append-only, frozen, never edited after emission. Its latency is measured from the word’s acoustic end to its commit time.
- **Mutable preview** = provisional text that may be replaced or retracted. Its latency and WER are reported separately and never counted as committed latency.
- **Total compute** includes every preview decode, every verification/re-encode, beam branches, alignment, and controller overhead. No compute is hidden outside RTF.

**Bottom line:** With one frozen, full-attention Parakeet-TDT-0.6B-v2, the honest near-term product is a **stable mutable preview plus delayed append-only commit**. Meeting committed word lag ≤0.30–0.56 s, near-offline WER (~2.53%), and total CPU RTF ≤0.20 simultaneously is **not supported by current evidence and is unlikely without an exact shared-state encoder or a different/trained streaming model**. The three algorithms below are the strongest training-free candidates, but RTF ≤0.20 is the binding constraint and should be treated as a kill gate, not assumed away.

---

## 1. Verified primary findings

### 1.1 LocalAgreement-n: definition vs. what official code actually does

- [Whisper-Streaming](https://arxiv.org/abs/2307.14743) defines **LocalAgreement-2** as taking the longest common prefix of the unconfirmed transcript in two subsequent updates, committing it, and ignoring later changes to the confirmed prefix.
- The [official README](https://github.com/ufal/whisper_streaming) generalizes this to **LocalAgreement-n**: “if n consecutive updates, each with a newly available audio stream chunk, agree on a prefix transcript, it is confirmed.”
- The [official code at commit `6da90b4`](https://github.com/ufal/whisper_streaming/blob/6da90b44b7e50d79695e68166d2a2c7609c75abb/whisper_online.py) ships only **n = 2**, hard-coded in `HypothesisBuffer.flush()` (lines 395–424):
  - `insert()` discards words before the committed frontier and removes a 1–5-word textual overlap with the previously committed tail.
  - `flush()` repeatedly pops the first word when the previous update and current update have the same word text; whichever prefix remains unmatched becomes the next `buffer`; `complete()` returns the mutable tail as preview.
  - The confirmed prefix is never revised. This is exactly the failure mode in the sliding-prefix Parakeet setup: a wrong word shared by two consecutive short-horizon decodes is frozen, and re-decoding from that wrong anchor can propagate the error.
- **LA-n beyond 2 is not evaluated in the paper or shipped in the reference implementation.** It is a straightforward extension, but its lag/stability tradeoff on TDT is unmeasured.

### 1.2 Stability/flicker metrics and the stability–latency tradeoff

[Shangguan et al., Interspeech 2020](https://arxiv.org/abs/2006.01416) defines:

- **UPWR** = total unstable words / total words in the final hypotheses.
- **UPSR** = revised segments / total utterances.
- A prefix is stable iff **all future hypotheses contain the same prefix**; words after an unstable word are also counted unstable for that segment.
- In their RNN-T experiments, increasing the partial emission interval from 50 to 200 ms improved UPWR from 0.14 to 0.04 and UPSR from 0.48 to 0.15 for +75 ms mean partial delay.
- Thresholding a logistic word-stability score (features include **age**, how long a word has survived on the best path) reduced UPWR/UPSR but raised mean partial delay from **1243 to 1474 ms (+18.6%)**.

Implication: a calibrated stability threshold is a legitimate training-free commit signal, but it buys precision with latency. It cannot be assumed to give ≤0.56 s lag for free.

### 1.3 Same-model beam reranking reduces preview flicker without changing final output

[Bruguier et al., “Flickering Reduction with Partial Hypothesis Reranking for Streaming ASR”](https://www.bruguier.com/pub/deflickering.pdf) leaves beam expansion unchanged and chooses which hypothesis to show as the preview:

\[
i^*=\arg\min_i \bigl(\text{cost}(\text{hyp}_i)+\alpha P(i)\bigr),\qquad
P(i)=
\begin{cases}
0 & \text{if previous preview is a prefix of hyp}_i\\
1 & \text{otherwise.}
\end{cases}
\]

- If no beam hypothesis shares the previous preview prefix, all \(P(i)=1\), so ranking is unchanged and the display cannot get stuck.
- Beam expansion and the final recognition result are untouched; only preview selection is penalized.
- Prefix comparisons are only over ~10 hypotheses at preview output time, so compute is negligible relative to the encoder.
- This is a **preview stabilizer**, not a commitment or accuracy mechanism.

The paper also defines **PWER**: align each partial against the reference with Levenshtein distance, take the minimum over reference prefixes, and sum errors across partials without duration weighting. PWER is not comparable to final WER, but it is a useful aggregate preview-quality metric.

### 1.4 Explicit retraction: opportunistic window + timely correction

[Zheng et al., ACL 2020](https://aclanthology.org/2020.acl-main.42/) proposes:

- At decoding step \(t\), emit the normal word \(y_t\) plus \(w\) **opportunistic** extra words \(\hat y_t^{\le w}\) from the current source prefix.
- At step \(t+1\), if the new context disagrees, replace **only** the previous opportunistic words; the base word \(y_t\) is not revised.
- Greedy opportunistic decoding did not change final output in their NMT setting; with beam search on wait-7 they report **+3.1 BLEU and 2.4 lower latency**.
- Revision rate was under **8% for \(w\le 5\)**; adaptive policies used thresholds \(\rho\in\{0.55,0.53,0.50,0.47,0.45\}\).

Transferable principle: separate an **immutable committed base** from a **bounded retractable tail**. Any word shown before its freeze deadline is preview, not committed; retraction metrics belong to the preview product.

### 1.5 Wait-k and adaptive policies: useful analogy, not free anticipation

- [Ma et al., ACL 2019 (STACL)](https://aclanthology.org/P19-1289/) defines wait-k as \(g(t)=\min(k+t-1,|x|)\) and trains the model prefix-to-prefix.
- **Test-time wait-k on a full-sentence model performs much worse at small k** and only catches up as k grows. Truncating an offline/full-context model is not equivalent to a model trained for streaming.
- Opportunistic decoding can be layered on wait-k policies and adaptive read/write thresholds.
- For frozen TDT, wait-k is therefore best interpreted as an **output commit-lag schedule** (delay finalization by adaptive k updates/time), not as a way to give the encoder future context.

### 1.6 TDT duration-aware emission timing

[TDT, Xu et al., 2023](https://arxiv.org/abs/2304.06795) Algorithm 2:

```
t = 0
while t < len(enc):
    dec = decoder(hyp)
    joined = joint(enc[t], dec)
    token = argmax(joined[:vocab])
    duration = argmax(joined[vocab:])
    if token != blank: hyp.append(token)
    t += duration
```

- The duration head lets TDT skip frames and reduces repetition errors versus RNN-T.
- The token and duration heads are conditionally independent; both distributions are available at every emission.
- The paper notes that when the encoder-to-output length ratio is large, durations tend to be long and token emission is delayed; FastEmit training reduces latency but is unavailable here.
- For Parakeet-TDT-0.6B-v2, the [official config](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/blob/d97f7ac5d85e7185b7a7c4771c883c0e26d1d16f/config.json) lists 24 encoder layers and subsampling factor 8, so each encoder frame is about 80 ms. The [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) advertises word-level timestamps and “trained with full attention.”

Implication: TDT gives free per-word signals — predicted duration, duration entropy, token entropy, and word-end time — for an adaptive commit controller. These are not automatically calibrated confidence scores and must be validated on held-out data.

### 1.7 Speculative decoding and cache-aware streaming: what transfers

- **Self-speculative decoding** ([Draft & Verify, ACL 2024](https://aclanthology.org/2024.acl-long.607/)) uses the same frozen LLM: skip selected intermediate layers to draft, then let the full model verify and override at the first mismatch. It reports up to **1.99×** speedup and preserves the full model’s greedy output on a fixed prefix. It has not been validated for TDT/ASR, and in ASR it only makes drafts cheaper; commits still require full-model verification.
- **Cache-aware streaming FastConformer** ([Noroozi et al., 2024](https://arxiv.org/abs/2312.17279)) caches depthwise-convolution activations and self-attention left-context activations so streaming outputs exactly match a single full pass. But this requires a model trained/configured with chunk-aware limited lookahead. Parakeet-v2 is full-attention; exact activation/KV reuse across a growing horizon does **not** transfer unchanged.
- Consistent with that, the internal MT-KV result achieves a bit-exact committed spine but at **RTF 0.450 and 1.5235 s lag** — not the target RTF or lag.

### 1.8 VAD-free endpointing

[Liu et al., Interspeech 2015](https://www.isca-archive.org/interspeech_2015/liu15d_interspeech.pdf) computes **expected pause duration over active decoding hypotheses**:

\[
D(L_t)=\sum_i L_t^i P(S_t^i\mid X_t),\qquad
D_{\text{end}}(L_t)=\sum_{i:\,s_t^i\in S_{\text{end}}} L_t^i P(S_t^i\mid X_t)
\]

and triggers an endpoint if either \(D_{\text{end}}>T_{\text{end}}\) and \(D>T'\), or \(D>T\). It still used a simple VAD at utterance onset to avoid false triggers.

For frozen TDT there is no HCLG/LM end-state set; blank-run duration, duration-head mass, and punctuation would be proxies. There is **no verified VAD-free TDT endpointer** here, so endpointing must be gated separately (early endpoint rate, missed endpoint rate, endpoint latency).

### 1.9 Beam/shallow fusion without another model

The only verified no-extra-model use of a beam is Bruguier-style **preview reranking**. It does not improve final WER. External shallow fusion requires another model, violating the no-sidecar constraint. I found no primary evidence that training-free, same-model beam tricks recover near-offline WER for frozen Parakeet-v2.

---

## 2. Three concrete algorithms

**Notation.** Let \(W_i\) be the audio-window length fed to decode \(i\), \(E(W)\) encoder wall seconds, \(D(W)\) decoder/TDT wall seconds, and \(A\) stream audio seconds. Always report

\[
\mathrm{RTF}_{\text{total}}=
\frac{\sum_i E(W_i)+\sum_i D(W_i)+C_{\text{align}}+C_{\text{control}}}{A}.
\]

Let \(\Delta\) be the decode hop. Coefficients mentioned below are a low-dimensional calibration fitted only on a speaker-disjoint held-out dev split; no Parakeet weights change. Anything beyond linear/logistic thresholds should be treated as a sidecar and is out of scope.

**A is the accuracy-first commit policy; B is the latency-first commit policy with explicit retraction; C is the compute strategy. A and B are alternatives, and B’s preview layer can wrap either. C is orthogonal.**

---

### Algorithm A — Aligned Prefix-Consensus Commit (APCC; adaptive LA-\(r\))

**Purpose:** Replace unconditional LA-2 with per-word, time-aligned consensus across 2–4 short-horizon decodes, protected by TDT-duration/entropy risk calibration and prefix-drift detection.

```text
state:
  committed = []                 # append-only words
  anchor = 0                     # end time of last committed word
  hist = []                      # last N word-lattices from full decodes
  calibration = frozen params    # risk model and thresholds from dev-cal

on each decode tick T (hop Delta):
  H_T = word_records(TDT(Parakeet(audio[max(0, anchor-overlap) : T])))
        # each word: raw text, ts, te, p_token, H_token, p_duration, H_duration,
        #            d_hat, token timestamps; all times absolute

  if H_T does not reproduce committed words in the overlap/committed span:
      flag "prefix_drift"; do not commit; keep committed unchanged
      log drift and continue from anchor

  hist.append(H_T); keep last N decodes and only words after anchor

  for each word w in H_T with w.te + m_min <= T:
      W(w) = { h in hist : h.T >= w.te + m_min }
      align each h in W(w) to H_T with time-bounded Levenshtein:
          substitution cost 0  if normalized words equal and |time diff| <= delta_t
          substitution cost 1  otherwise; insert/delete cost 1
      support(w)   = # h in W(w) with aligned equal normalized word
      sim(w)       = mean local normalized similarity around w
      disagree(w)  = 1 - support(w) / |W(w)|
      age(w)       = T - first_horizon_containing w

      R(w) = sigma(b0 + b1*(1-p_token) + b2*H_token + b3*H_duration
                   + b4*d_hat + b5*age + b6*disagree + b7*(1-sim))
      r(w) = 2                 if R(w) <= tau_low      # only calibrated low-risk words
             3                 if tau_low < R(w) <= tau_high
             4                 otherwise
      eligible(w) =
          |W(w)| >= r(w)
          and support(w) >= r(w)
          and sim(w) >= sim_min
          and R(w) <= tau_commit

  C = longest contiguous prefix of H_T after anchor whose words are all eligible
  committed.extend(C); anchor = end(C[-1]); drop committed words from hist
  preview = H_T words after anchor    # mutable; optionally Bruguier-reranked
```

- **Required caches:** audio/mel ring buffer from `anchor - overlap` to now; last \(N\) word-lattice snapshots with probabilities, entropies, durations, timestamps; committed-word list and anchor; frozen calibration table; tokenizer/word-boundary mapping. No encoder KV cache is assumed.
- **Compute:** exactly one full decode per tick, not \(N\) decodes per tick. Extra work is word-level alignment \(O(N\cdot |H|^2)\) and scoring \(O(|H|)\); for 3–4 decodes of 20–50 words this is negligible versus the encoder. The real cost is \(\sum_i E(W_i)\): if \(\Delta=160\) ms and the decoding window is \(W\approx1\) s, you encode about \(1/0.16=6.25\) audio-window seconds per stream-second, which is far above a .20 total-RTF budget. This algorithm alone will likely land near the existing re-encode RTF of .55–.67 unless C/shared state reduces \(E(W)\).
- **Latency floor:** with \(m_{\min}=\Delta=160\) ms, \(r=2\) cannot commit before about \(2\Delta=0.32\) s after word end; \(r=3\) cannot commit before about \(3\Delta=0.48\) s, plus up to one tick of quantization. Thus p95 ≤0.56 s with \(r=3\) at \(\Delta=160\) ms is already marginal: worst-case quantization can reach 0.64 s. Using \(r=2\) only for calibrated low-risk words is what creates stretch-latency room; lowering \(\Delta\) increases compute.
- **Why LA-2 failure does not kill it:** LA-2 freezes unconditionally on the first pair of matching prefixes. APCC requires horizon coverage (the word end plus margin must be visible), \(r\ge3\) for uncertain words, edit-distance-aligned support across independent horizons, TDT duration/entropy risk gating, and prefix-drift detection. A single repeated error in two adjacent decodes is not enough for high-risk words. It still cannot detect a **systematically stable error**; if held-out commit error exceeds the gate, APCC is killed.
- **Limitation:** append-only text must be a contiguous prefix. One withheld early word blocks later words from committing, increasing p95 lag even if later words are stable. B’s preview can still show the later words.

---

### Algorithm B — Adaptive Wait-k Retraction (AWKR)

**Purpose:** Use an explicit, bounded retractable display tail plus an adaptive per-word wait (generalized wait-k on the output side). Preview text can be retracted; committed text is only appended after the wait expires and the word is confirmed by a later decode.

```text
state:
  committed = []; anchor = 0
  Q = []                         # provisional words after anchor, ordered
  preview = []                   # currently displayed mutable text
  calibration = frozen params

on each preview tick T (every h_prev, or at a scheduled due time):
  H = word_records(TDT(Parakeet(audio[max(0, anchor-overlap) : T])))
  if H mismatches committed words in overlap: flag "prefix_drift"; no commit

  align H to Q by word sequence and timestamps
  any word in Q that changed before its due time:
      replace it in Q; record a preview retraction/revision
      reset first_seen(w) = T; continue

  for each w in H after anchor, in order:
      if first_seen(w) is unset: first_seen(w) = T; append w to Q
      m(w) = clip(m0 + b1*H_token + b2*H_duration
                  + b3*(1-p_token) + b4*d_hat
                  + b5*disagreement_history(w), m_min, m_max)
      t_due(w) = max(w.te + m(w), first_seen(w) + Delta_min)
      # Delta_min = at least one later decode after first sight

      if T >= t_due(w):
          if H still contains aligned equal w at same time and R(w) <= tau_commit:
              commit w; anchor = w.te; remove w from Q
          else:
              do not commit; replace/withhold w in Q; reset first_seen; break
      else:
          break             # later words can be preview, but cannot be committed yet

  preview = H tail after anchor, or Bruguier-reranked choice among same-model
            K-best hypotheses if TDT beam/N-best is available
  emit preview edit script (insert/delete/substitute) as preview revisions only
```

- **Wait-k mapping:** \(k(w)=\lceil m(w)/\Delta\rceil\) is the adaptive number of updates a word must survive after first sight; fixed \(m\) gives a fixed commit-lag policy. It is an **output-side** analog of wait-k, not source-side wait-k; the model still decodes a truncated audio horizon.
- **Default settings:** \(m_{\min}=0.16\) s, \(m_{\max}=0.56\) s, \(\Delta_{\min}=0.16\) s; event-driven decoding can run exactly at \(t_{\text{first}}+\Delta_{\min}\), \(t_{\text{first}}+m(w)\), or at preview ticks. Any decode outside the preview tick adds to \(\sum_i E(W_i)\) and must be counted.
- **Required caches:** ordered provisional queue \(Q\) with first-seen, deadline, disagreement history, and word features; committed anchor; audio ring buffer; last preview for edit script; optional K-best beam state. Preview edit distance is \(O(|P_{\text{old}}|\cdot|P_{\text{new}}|)\) on short tails.
- **Compute:** if preview refreshes at fixed hop \(h_{\text{prev}}\) and commit due times are aligned to those ticks, one decode per tick. If commit deadlines require extra decodes between preview ticks, count both streams: \(\sum_i E(W_i)\) grows accordingly. Compared with A, B can save decodes during pauses/after deadlines if preview refresh is allowed to be coarser, but it cannot save encoder compute while full windows are re-encoded.
- **Why LA-2 failure does not kill it:** LA-2’s “two matching decodes ⇒ freeze” is replaced by a calibrated, risk-dependent wait, at least one later confirmation decode, and an explicit retraction window. Low-risk words can commit near 0.32 s; high-entropy or long-duration words wait longer or remain preview. A word that changes before its due time is retracted without ever entering committed text. As with A, persistent systematic errors can still pass; the held-out gate tests that.
- **Beam/fusion note:** Bruguier reranking is optional and only if the Parakeet runtime exposes same-model K-best hypotheses; it stabilizes preview without changing the final result. Do not add an external LM or shallow-fusion sidecar.

---

### Algorithm C — Self-Speculative Shared-State TDT (SSST)

**Purpose:** Make repeated previews cheaper with the same weights: a shallow draft encoder supplies frequent previews; the full encoder is reserved for commit verification. This is an optimization layer, not a solution to missing future context.

```text
draft_tick every h_d (e.g., 160 ms):
    H_d = TDT(E[:L_d](audio[max(0, anchor-overlap) : T]))
          # E[:L_d] = first L_d layers of the same Parakeet encoder
    update preview from H_d (apply B's retraction script or Bruguier rerank)
    log draft output and compute

verify_tick every h_v (e.g., 320-480 ms),
or when a word is due / draft risk is high / draft changes committed prefix:
    H_f = TDT(E[:L](audio[max(0, anchor-overlap) : T]))
    # Display acceptance only:
    # keep draft preview prefix up to first mismatch with H_f; override mismatch
    # and mark any changed preview words as retractions.
    run A or B commit gate using H_f word records only
    append only H_f-verified words to committed; update anchor
```

- **Self-speculative analogy:** [Draft & Verify](https://aclanthology.org/2024.acl-long.607/) drafts by skipping intermediate layers of the same model, then verifies with the full model and overrides at the first mismatch. Here, committed words always come from the full Parakeet encoder, never from the draft.
- **Required caches:** audio/mel ring buffer; anchor; last full word-lattice; last draft lattice; preview/retraction state; tokenizer. Do not assume an exact cross-horizon KV cache: Parakeet-v2’s 24 layers are full-attention, so cached states from shorter horizons become stale as context grows. Exact cache-aware streaming would require chunk-limited training, as in the [Stateful Conformer](https://arxiv.org/abs/2312.17279). The internal MT-KV result (RTF .45, 1.52 s lag) is the current evidence for how expensive exact shared state is.
- **Compute accounting:**

\[
\mathrm{RTF}_{\text{total}}\approx
\frac{\sum_{\text{draft ticks}}[E_{L_d}(W_i)+D_d(W_i)]
+\sum_{\text{verify ticks}}[E_{L}(W_j)+D_f(W_j)]+C_{\text{control}}}{A}.
\]

  Illustrative order of magnitude: with \(L_d=L/3\), \(h_d=160\) ms, \(h_v=320\) ms, and \(W\approx1\) s, draft supplies \(6.25/3\approx2.08\) full-encoder-equivalent audio-seconds per stream-second, and full verification adds \(3.125\) — about **5.2 full-encoder-equivalent passes per stream-second**, before decoder and control overhead. With an encoder cost around 0.15 s per audio-second, that is already roughly 0.78 RTF. Dropping verification to every 480 ms still leaves about 4.2 passes/s. This is why SSST must reduce full-verify rate/window or use genuinely cheap shared state; otherwise it cannot meet RTF ≤0.20.
- **Why LA-2 failure does not kill it:** SSST does not commit from draft pairs; draft output is preview-only, and committed text comes from full-model verdicts through A/B. A cheap draft may flicker more, but retraction is confined to preview and measured in UPWR/UPSR. It cannot make truncated-context full decodes match full-utterance decoding, and it trades commit latency for fewer full verifications (larger \(h_v\) increases batching delay and p95 lag).
- **Kill condition:** if doubling \(h_v\) to reach RTF ≤0.20 pushes committed coverage at 0.56 s below 95% or p95 lag above 0.56 s, SSST cannot satisfy the committed product and should be stopped.

---

## 3. Evaluation metrics and staged gates

### Metrics

1. **Committed word lag:** for each reference-aligned committed word,
   \[
   L_{\text{commit}}(w)=t_{\text{commit}}(w)-t_{\text{end}}(w).
   \]
   Report median, p95, and **coverage** \(\mathrm{Cov}(\tau)=\#\{\text{words committed by }t_{\text{end}}+\tau\}/\#\{\text{reference words}\}\). Report first-preview lag separately; never mix it with committed lag.
2. **Final committed WER:** standard normalized WER of the final committed transcript (with an end-of-stream flush from a full-context decode). Uncommitted/deleted words count as errors, preventing cherry-picking only easy words.
3. **Irreversible commit error (ICE):** wrong committed words divided by committed words, judged against the offline full-utterance Parakeet output with audio-time alignment. This isolates errors caused by committing too early from the model’s intrinsic 2.53% WER.
4. **Preview quality:** PWER (Bruguier), rolling/interim WER at 320/400/480 ms, and final-preview WER.
5. **Stability/flicker:** UPWR and UPSR (Shangguan); **retraction rate** = retracted/replaced preview words divided by displayed preview words. Committed words must have zero retractions.
6. **Compute:** total RTF from the formula above, measured on the target CPU with fixed threads; report \(\sum W_i/A\), encoder seconds, decoder seconds, control seconds, and peak cache/state bytes. Exclude model load/warm-up but include every runtime decode.
7. **Endpointing:** Early Endpoint Rate (EEPR), Missed Endpoint Rate (MEPR), endpoint latency; WER around pauses.

### Gates

Pre-register these; fit calibration only on a speaker-disjoint `dev-cal`, select hyperparameters on `dev-eval`, then freeze before touching test.

| Stage | Measurement | Pass gate | If failed |
|---|---|---|---|
| **G0. Accounting & reproduction** | Reproduce U24 baseline on Libri90; instrument every decode with \(W_i,E_i,D_i\); tag every word `preview` or `committed` | WER within 0.10 abs of 2.53%; RTF within 5% of .176; complete logs; no untagged compute | Stop; numbers not comparable |
| **G1. Preview/stability** | At 320/400/480 ms horizons on dev-eval: interim WER, PWER, UPWR, UPSR, retraction rate | Interim WER ≤5.63% (stretch ≤3.27%); PWER ≤ current sliding-preview baseline; **UPWR ≤ min(0.20, 0.5×LA-2 baseline UPWR)**; **UPSR ≤ min(0.50, 0.5×LA-2 baseline UPSR)**; retraction rate ≤8%; zero committed-word revisions | Fix preview; ship preview-only, do not claim committed product |
| **G2. Committed accuracy & lag** | Final committed WER, ICE, committed lag distribution, coverage | **Final committed WER ≤2.80%** (stretch ≤2.65%); **ICE ≤0.25%** (95% bootstrap CI upper ≤0.40%; stretch ≤0.12%); **Cov(0.56 s) ≥95%**; median \(L_{\text{commit}}\) ≤0.56 s (stretch ≤0.30 s); p95 \(L_{\text{commit}}\) ≤0.56 s; zero committed retractions | A/B killed for committed claims; keep preview + delayed final |
| **G3. Compute** | Total RTF, encoder-pass burden, peak state memory; same run as G2 | **Mean total RTF ≤0.20** (stretch ≤0.18); p95 utterance RTF ≤0.25; state memory bounded and independent of stream length | Try C; if C still >.20 or breaks G2, stop the committed path |
| **G4. Locked test & robustness** | Untouched Libri90 test, plus pre-declared slices: punctuation/case, numbers/entities, proper nouns, long pauses, noisy/conversational speech; if VAD-free endpointing is claimed, endpointing metrics | Repeat G1–G3 thresholds on test; committed WER ≤2.80% overall; no slice fails its pre-declared floor; if endpointing claimed: EEPR ≤1%, MEPR ≤2%, p95 endpoint latency ≤0.8 s | Report only what passed; otherwise label “preview + delayed final,” with delayed-commit lag stated |

**G2 and G3 must pass in the same run.** A low WER obtained by committing only a small subset fails coverage; a fast RTF obtained by dropping verification fails ICE/WER; a preview with good WER but no append-only guarantee is not committed text.

---

## 4. Can this path honestly meet the final committed-text goal?

**Not on current evidence.** The supplied facts already show the tradeoff:

- The single-pass U24 baseline has the accuracy (**2.53% WER**) and RTF (**0.176**) but commits at **2.585 s**.
- High-accuracy short-horizon previews exist at **0.32–0.48 s** (interim WER **3.27–5.63%**), but the naive LA-2 commit policy destroyed committed accuracy (**40–54% WER**) and re-encode RTF was **0.55–0.67**.
- The exact-spine cache method (MT-KV) preserves committed words but still has **1.5235 s lag** and **RTF 0.450**.
- Nemotron 160 shows the lag is technically achievable with a different streaming model, but at **4.945% WER and RTF 0.870**, so it does not satisfy near-offline accuracy or CPU RTF ≤0.20 either.

The causal obstacle is structural: Parakeet-v2 is full-attention, and no training-free trick can make long-range future audio influence a decision earlier than it exists. Committing at ≤0.56 s necessarily relies on short-context decodes; exact agreement with a full-utterance decode is not guaranteed. The compute obstacle is equally hard: total RTF ≤0.20 leaves only about 0.024 RTF headroom over the single-pass .176 baseline. Repeated full short-window decodes cost roughly \(W/\Delta\) encoder passes per stream-second; even self-speculative drafts do not remove the need for full-encoder verification of committed text. MT-KV shows that even exact cache sharing is currently nowhere near the .20 budget.

Therefore:

- **Honest product now:** a **stable preview** at 0.32–0.48 s with explicit flicker metrics and retraction semantics, paired with **append-only committed text at the measured delayed commitment point** (~1.5–2.6 s or whatever G2/G3 actually supports). That is useful, truthful, and does not call preview text “final.”
- **Only claim true committed-text meeting the target** if A or B passes G2 and G3 in the same run and then repeats on locked test. If A/B pass G2 but not G3, the result is a valid high-compute/low-latency committed system, not a CPU RTF ≤0.20 product.
- **If strict ≤0.30–0.56 s committed text, near-offline WER, and RTF ≤0.20 are all non-negotiable**, this path needs a different technical lever: a genuinely cache-aware/streaming-trained encoder (not just a different off-the-shelf model), or a verified shared-state mechanism far cheaper than current MT-KV. Training-free commitment policies alone cannot close that gap.

---

## 5. Primary citations and open gaps

### Primary sources used

- Macháček, Dabre & Bojar, *Turning Whisper into Real-Time Transcription System* (2023): [arXiv:2307.14743](https://arxiv.org/abs/2307.14743); [official `whisper_streaming` README](https://github.com/ufal/whisper_streaming); [official `whisper_online.py` at commit `6da90b4`](https://github.com/ufal/whisper_streaming/blob/6da90b44b7e50d79695e68166d2a2c7609c75abb/whisper_online.py).
- Shangguan et al., *Analyzing the Quality and Stability of a Streaming End-to-End On-Device Speech Recognizer* (Interspeech 2020): [arXiv:2006.01416](https://arxiv.org/abs/2006.01416).
- Bruguier et al., *Flickering Reduction with Partial Hypothesis Reranking for Streaming ASR*: [PDF](https://www.bruguier.com/pub/deflickering.pdf).
- Zheng et al., *Opportunistic Decoding with Timely Correction for Simultaneous Translation* (ACL 2020): [ACL Anthology](https://aclanthology.org/2020.acl-main.42/).
- Ma et al., *STACL: Simultaneous Translation with Implicit Anticipation and Controllable Latency using Prefix-to-Prefix Framework* (ACL 2019): [ACL Anthology](https://aclanthology.org/P19-1289/).
- Xu et al., *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations* (TDT, 2023): [arXiv:2304.06795](https://arxiv.org/abs/2304.06795).
- Noroozi et al., *Stateful Conformer with Cache-Based Inference for Streaming Automatic Speech Recognition* (2024): [arXiv:2312.17279](https://arxiv.org/abs/2312.17279).
- Zhang et al., *Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding* (ACL 2024): [ACL Anthology](https://aclanthology.org/2024.acl-long.607/).
- Liu et al., *Accurate Endpointing with Expected Pause Duration* (Interspeech 2015): [ISCA Archive PDF](https://www.isca-archive.org/interspeech_2015/liu15d_interspeech.pdf).
- NVIDIA, *Parakeet-TDT-0.6B-v2*: [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2); [config snapshot](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/blob/d97f7ac5d85e7185b7a7c4771c883c0e26d1d16f/config.json).
- McGraw & Gruenstein, *Estimating word-stability during incremental speech recognition* (Interspeech 2012), as cited by Shangguan et al. for logistic stability scoring including age.

### Gaps

1. **No published LA-n (n>2) evaluation for TDT or sliding-prefix ASR.** The official repo documents LA-n but ships only LA-2; r=3/4 remains an empirical hypothesis.
2. **No calibrated evidence for TDT token/duration entropy as commit confidence.** It is a cheap feature, not a proven stability predictor; thresholds must be fitted and tested speaker-disjoint.
3. **No exact cache-sharing method for frozen full-attention Parakeet-v2.** Stateful Conformer caching depends on chunk-aware training; MT-KV is internal evidence only and misses both lag and RTF gates.
4. **Self-speculative TDT is unvalidated.** Layer-skipped draft acceptance, runtime support for partial encoder layers, and ASR speedups are all unknown until measured.
5. **Wait-k transfer is analogical.** Prefix-to-prefix training is what makes wait-k accurate at small k; output-side adaptive wait in B still decodes a truncated horizon and may inherit the same errors as LA-2 when previews are systematically wrong.
6. **VAD-free TDT endpointing is unproven.** Expected-pause endpointing needs LM/end-state semantics and onset VAD; TDT blank/duration proxies need a separate held-out evaluation.
7. **No verified no-sidecar beam/shallow fusion recovery.** Same-model beam prefix penalty only stabilizes previews; it does not lift final WER.
8. **The supplied internal evidence lacks per-word lag distributions, coverage, bootstrap CIs, LA-2 hop/horizon details, and preview/compute instrumentation.** G0 must establish these before G2/G3 comparisons are meaningful.
