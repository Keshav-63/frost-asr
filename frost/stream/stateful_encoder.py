"""State-cached streaming Parakeet-TDT-0.6B-v2 encoder (opt-in research module).

Packages the verified *combined stateful encoder* surgery and the conv/attention
right-lookahead streaming schedule (configs ``U24`` / ``U16``) into a reusable
module.  Nothing in the shipped ``FrostASR`` / ``vad_engine.py`` / ``web_ui``
imports or depends on this file; it is strictly opt-in.

What it does
------------
1. **Combined graph, built in memory** (:func:`build_patched_model`,
   :func:`build_patched_encoder_bytes`, :func:`build_encoder_session`).
   From the frozen ``encoder.int8.onnx`` it applies, in memory only (no large
   ONNX is written to disk unless ``cache_dir`` is explicitly requested):

   * conv/subsampling cache: ``/pre_encode/out/Add_output_0`` sliced by
     ``sub_start`` (all 3 consumers rewired), per-layer depthwise-conv left
     cache ``conv_state_k`` -> ``conv_state_next_k``; ``conv_state_next_k`` is
     ``Slice(conv_in_k, [lookahead_q : lookahead_q + 4])`` so the cache is
     carried from the end of the *core* frames, not from the lookahead tail;
   * all-24-layer KV cache: ``attn_mask`` (bool, True = masked), scalar
     ``cache_len``, ``past_key_k`` / ``past_value_k`` ->
     ``present_key_k`` / ``present_value_k``; ``T_total = T_new + cache_len``
     feeds ``/pos_enc``.

   Resulting graph: 77 inputs, 74 outputs.  A single call with
   ``cache_len=0``, empty past, zero conv states, ``sub_start=0`` and an
   all-False mask is bit-exact with the original encoder
   (:func:`single_shot_encode`, verified against ``encoder.int8.onnx``).

   **Graph-level bit-exact optimizations (``graph_opts``, default
   :data:`DEFAULT_GRAPH_OPTS` = ``("linpos_cache", "linpos_pt", "dw_exact",
   "nomask", "pre_nomask")``).**  The default session keeps the exact same
   numerical outputs (SHA-256 identical on every output) while removing graph
   hotspots:

   * ``linpos_cache`` — the per-layer relative-position projection
     (``/pos_enc`` slice + DQL + 24x ``MatMulInteger`` + Cast + Mul) depends
     only on ``T_total``, not on audio/state.  The 24 outputs become graph
     inputs ``linear_pos_k`` supplied from a :class:`LinPosCache` (computed once
     per ``T_total`` by a tiny prefix ORT session and cached: pinned ramp/steady
     values + a 2-entry LRU for tail chunks).  Graph becomes **101 inputs / 74
     outputs** and drops ~65 MB of weights (pos buffer + 24 projection
     matrices).
   * ``linpos_pt`` — wave-9 exact transform: the cache stores/emits
     ``linear_pos_k`` pre-transposed as ``[1, 8, 128, T_rel]`` (the prefix model
     reshapes/transposes once per ``T_total`` on a cache miss) and the 24
     ``Reshape_3`` + ``Transpose_3`` nodes are dropped from the main graph
     (5579 -> 5384 nodes, -33 MB/chunk transpose copies, bit-identical; requires
     ``linpos_cache``).
   * ``relpos_trim`` (automatic with ``linpos_pt``) — wave-12 runner-side column
     trim of the pre-transposed ``linear_pos_k [1, 8, 128, T_rel]`` feeds.  The
     graph's Pad/Reshape/Slice rel-shift chain reads only the first
     ``M = T_total + E - 1`` columns (``T_total = cache_len + E``,
     ``T_rel = 2*T_total - 1``; :func:`needed_relpos_cols`), so
     :class:`StatefulParakeetEncoder` feeds the contiguous prefix
     ``linear_pos_k[..., :M]`` (bit-exact; steady U24 M=207 vs 335 = -38% rel-pos
     MatMul columns) through :class:`LinPosTrimmer`, which caches the trimmed
     copies in a small LRU and skips single-use ramp chunks (``M/T_rel > 0.70``).
     Graphs without ``linpos_pt`` (3-D ``linear_pos_k``) are never trimmed and
     ``single_shot_encode`` already has ``M == T_rel``.
   * ``dw_exact`` — each layer's depthwise int8 ``ConvInteger(group=1024,
     kernel=9)`` (slow generic path) is rewritten as a float ``Conv`` on the
     dequantized-quantized integer values with integer-float weights, followed
     by the same scale/bias float ops.  All products/sums are exact integers
     ``< 2**24`` in float32, so outputs are bit-identical.
   * ``nomask`` — removes the self-attention mask ``Where``/``Where_1`` and
     ``Cast_1``/``Cast_2`` nodes (identity when ``attn_mask`` is all-False,
     which holds for ``chunk_full`` with ``L >= W`` and
     ``hide_lookahead_keys=False``, i.e. U24/U16).  The session records its
     options in ``_frost_graph_opts``; :class:`StatefulParakeetEncoder`
     rejects configurations whose mask could be non-trivial (sliding,
     ``hide_lookahead_keys=True``, or unbounded cache with a finite ``L``) —
     rebuild the session with ``graph_opts=("linpos_cache", "linpos_pt",
     "dw_exact", "pre_nomask")`` (without ``nomask``; or ``graph_opts=None``
     for the unoptimized reference graph) in that case.
   * ``pre_nomask`` — wave-9 exact transform: removes the 8 ``/pre_encode/conv``
     padding-mask ``Mul`` nodes and their whole mask builder (graph 5384 -> 5007
     nodes with ``linpos_pt``; pre_encode sub-model 549 -> 136 nodes, ~1.5x
     faster).  Exact only when ``length == audio_signal width`` (then all mask
     tensors are all-ones), which holds for every feed this module builds
     (``_run_chunk`` and ``single_shot_encode``); both raise if it is ever
     violated.  Independent of ``nomask`` (attention mask): the mask-capable
     live graph is ``("linpos_cache", "linpos_pt", "dw_exact", "pre_nomask")``.
     ``single_shot_encode`` feeds the cached projection for ``T_total = T_new``.

   Pass ``graph_opts=None`` / ``False`` / ``()`` to any of
   :func:`build_patched_model`, :func:`build_patched_encoder_bytes`,
   :func:`build_encoder_session` or
   :meth:`StatefulParakeetSession.from_pretrained` to get the plain
   77-input / 74-output reference graph.

   **Runtime (wave-9 engine report).**  :class:`StatefulParakeetEncoder` runs
   the ORT session through IOBinding with preallocated, double-buffered,
   shape-keyed output OrtValues (``(E, T_total)`` keyed, 2-key LRU, bit-identical,
   ~-4-10% chunk time) and falls back to ``session.run`` on any failure
   (``use_iobinding=False`` forces the plain path).  Keep ``threads=2`` and
   arena/mem_pattern ON; the live server sets Windows ``HIGH_PRIORITY_CLASS``.

2. **Streaming schedule** (:class:`StatefulParakeetEncoder`).  Each graph call
   feeds ``Q`` core frames plus up to ``A`` lookahead frames (``8*(Q+A)`` mel
   frames, with the previous 8 raw-mel frames prepended as cache and
   ``sub_start=1``).  Only the first ``core`` outputs and KV entries are kept;
   lookahead keys are visible to attention (``hide_lookahead_keys=False``, the
   verified "U" variants).  The absolute emitted-frame counter advances by
   ``core`` so lookahead frames are recomputed as core frames in the next call.
   Tail chunks emit exactly the remaining frames (no mel padding beyond the
   frontend's own centre padding).

   **Fixed long-utterance configuration (default U24)**: left attention window
   ``L = left_cache = 128`` frames *and* a bounded KV cache
   ``W = cache_window = 128`` frames.  After each call only the last ``W`` KV
   frames (of cached + core frames) are kept as ``past_key/value``; the next
   call is fed ``cache_len = past_len`` (kept frames) and the attention mask /
   ``T_total`` are rebuilt for ``past_len + E``.  With ``W >= L`` the attended
   key set and all relative query-key distances are identical to an unbounded
   cache, while attention cost stays bounded on long audio.  The old ``L=32``
   default collapsed (greedy-TDT blank runs) on 15 s+ clips after cached frames
   exceeded 32; see ``docs/STATEFUL_FIX_REPORT.md``.

3. **Incremental greedy TDT** (:class:`TDTDecoder`, :class:`IncrementalTDT`,
   :func:`batch_tdt`): exact greedy TDT rule (blank=1024, durations 0..4,
   at most 5 tokens/frame, forced skip=1 on blank+skip0 and on the 5th token);
   predictor LSTM + ``dec_out`` carried across chunks; duration skips can cross
   chunk boundaries.  Every emitted token records its global encoder frame,
   audio end time ``t_s = (frame + 1) * 0.08``, chunk and commit lag.

4. **Mel frontend + normalization**:
   * :class:`StreamingLogMel` computes 128-mel raw log-mel frames incrementally
     and matches ``frost.frontend.sherpa_mel.sherpa_logmel(..., normalize="none")``
     frame-for-frame (centre padding, pre-emphasis carry);
   * :class:`Normalizer` interface with two implementations:
     - :class:`RunningNormalizer` (``"running"``, causal per-feature Welford,
       stats updated *including* the current frame; the live default);
     - :class:`UtteranceNormalizer` (``"utterance"``, non-causal per-feature
       population stats over the whole utterance, identical to the sweep
       harness; buffered until ``finish()``).
     Pass any custom ``Normalizer`` instance to the session to test other
     causal schemes.

5. **Streaming session** (:class:`StatefulParakeetSession`): raw 16 kHz audio
   (arbitrary chunk sizes) -> incremental mel -> normalizer -> stateful encoder
   -> incremental TDT; ``feed_audio()`` returns newly committed tokens/chunks,
   ``finish()`` flushes the mel and the tail chunks, ``reset()`` starts a new
   utterance on the same ORT sessions.  ``feed_mel()`` accepts pre-normalized
   mel for harness/parity tests.

Verified fixed-config numbers (``docs/STATEFUL_FIX_REPORT.md``; LibriSpeech
test-clean / test-other, utterance-normalized mel, threads=2):

    U24 (Q=16, A=24, L=128, W=128): Libri 60+30 WER 2.63 / 3.13 (CER 1.10 / 1.08);
        Libri 180 (120+60) WER 2.46 / 3.31 (CER 0.96 / 1.54); TV 3.66 / 1.00;
        Monsoon6 6.38 / 2.43; enc RTF ~0.24, chunk ms ~286 / 415.
    U16 (Q=16, A=16, L=128, W=128): **legacy, experimental, unreliable** -
        A=16 collapses on several 10-20 s clips even with L=128 / unlimited
        cache; needs A >= 20.  Kept only to reproduce earlier sweeps; emits a
        warning and is rejected by the live server.

Caveats
-------
* With attention lookahead the encoder needs ``(Q + A) * 80 ms`` of audio
  before it can commit the first chunk; steady-state chunk cadence is
  ``Q * 80 ms = 1.28 s``.  Tokens therefore commit ``~1.9-3.1 s`` (U24) behind
  the audio clock.  This is inherent to the verified U-configuration, not
  buffering in the wrapper.
* **Residual collapse risk + mitigation**: the fixed U24 default (L=128, W=128)
  had no truncations on Libri 180 / 60+30 / TV / Monsoon6, but rare long-clip
  greedy-TDT blank-run collapses remain on out-of-set audio (~1/40 long clips).
  :class:`StatefulParakeetSession` runs the streaming detector
  (:class:`CollapseDetector`, wave-9/10 **Z1** tail-cancelled rule: alert at the
  FIRST speech-active zero-token chunk after >= 3 prior tokens; any later
  speech-active chunk confirms it; if ``finish()`` arrives with no later
  speech-active chunk the alert is cancelled as a normal blank tail; finish
  trailing-rate belt unchanged) and, when an alert remains confirmed at
  ``finish()``, a whole-file single-shot fallback once (replacing the
  provisional streaming text; see ``docs/STATEFUL_HARDEN_REPORT.md`` and
  ``docs/WAVE9_NOVEL_REPORT.md``).  Per chunk signals are exposed on
  :class:`ChunkResult` (``tokens_emitted``, ``tokens_cumulative``,
  ``raw_mel_max``, ``speech_active``, ``joiner``), ``session.chunks``,
  ``StepResult`` fields and ``on_chunk`` callback.  ``feed_mel`` mode has no
  raw mel/audio, so the detector is inactive there.
* **Final pass toggle** (wave-10): ``StatefulParakeetSession(...,
  final_pass="off"|"auto"|"always"|"smart"|"digit")``.  At ``finish()`` (audio mode, using the
  buffered utterance audio -> ``mel_frontend`` -> ``single_shot_encode`` ->
  ``batch_tdt``, the same code path as the collapse fallback):
  ``off`` = no extra refinement (collapse fallback safety always active);
  ``auto`` = refine when the utterance was collapse-flagged OR utterance
  duration >= 6.0 s (``FINAL_PASS_AUTO_MIN_DUR_S``); ``always`` = refine every
  utterance; ``smart`` = digits OR duration >= 6.0 s; ``digit`` = digits only
  (finance/long-chunk Earnings22 profile).  A collapse-flagged utterance is refined once by the fallback and
  never refined a second time.  Refined results have ``text_source=
  "final_pass_whole"`` (or ``"fallback_whole"`` for collapse), ``provisional_text``
  keeps the streaming text, the structural view / exports are rebuilt from the
  refined transcript, and ``final_pass_stats`` records mode/applied/refined/
  reason/changed/elapsed_s.  ``finish(defer_refinement=True)`` returns after the
  streaming part and queues the refinement (:meth:`apply_pending_refinement`);
  the live server uses this to emit the streaming ``final`` first.  Session/CLI
  default is ``"off"`` (reference behavior); the live server/page default is
  ``"auto"``.
* TDT greedy decoding is append-only: committed tokens are never rewritten.
  ``StatefulParakeetSession(..., provisional_enabled=True)`` optionally runs a
  second, cheaper display-only stream (``M8`` default / ``U8`` opt-in, A=8
  lookahead, same Q=16 frame grid, SAME ORT encoder session, shared normalized
  mel, separate encoder state + :class:`IncrementalTDT` + :class:`CollapseDetector`)
  after the committed stream on each step; its tokens are exposed as
  ``StepResult.provisional_chunks/provisional_tokens/provisional_alert`` for a
  dim UI tail and never touch committed text/detector/fallback; ``finish()``
  never flushes the provisional stream.  M8 hides lookahead keys from attention
  (non-trivial masks) and therefore requires an encoder session built WITHOUT
  the ``nomask`` graph option, e.g. ``graph_opts=("linpos_cache", "linpos_pt", "dw_exact",
  "pre_nomask")``; U8's mask stays all-False so it also works on the default ``nomask`` graph
  (see ``docs/PROVISIONAL_DISPLAY_REPORT.md``).
* ``StatefulParakeetSession(..., structure_enabled=True)`` optionally derives a
  word-preserving structural view (:mod:`frost.view.structure`: paragraphs,
  spoken enumerator lists, bullets, rare headings) from raw committed tokens;
  see ``StepResult.structured_*`` and :meth:`StatefulParakeetSession.structure_blocks`
  / ``structure_markdown``.  Raw text/tokens are unchanged.
* ``running`` normalization is causal and differs from the utterance-normalized
  WER numbers; use ``normalizer="utterance"`` (or ``feed_mel`` with
  :func:`mel_frontend`) to reproduce the reported numbers exactly.
* Model paths default to ``<repo>/models-native/parakeet06b-v2``; override with
  ``FROST_STATEFUL_MODEL_DIR`` (or legacy ``FROST_06B_DIR``) or explicit
  arguments.  Build one encoder session at a time (~2 GB RAM peak during build).
"""
from __future__ import annotations

import abc
import copy
import gc
import hashlib
import math
import os
import threading
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np

from .relpos_slice_cache import MIN_BIT_EXACT_T_TOTAL, RelPosSliceCache
from ..view.structure import (
    StreamingStructuredView, StructureConfig, blocks_to_json, blocks_to_markdown, blocks_to_srt,
    blocks_to_txt, blocks_to_vtt, build_structure, exports_from_blocks, is_stable_prefix,
    structure_from_tokens, validate_structure,
)

# ---------------------------------------------------------------------------
# constants / configuration
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_SUBDIR = Path("models-native") / "parakeet06b-v2"

NL = 24                    # encoder layers
ENC_DIM = 1024             # encoder hidden size / decoder output size
N_MELS = 128               # NeMo mel bins
SAMPLE_RATE = 16000
MEL_HOP = 160              # 10 ms
SUBSAMPLE = 8              # mel frames per encoder frame (80 ms)
FRAME_S = 0.08             # seconds of audio per encoder frame
INT64_MAX = int(np.iinfo(np.int64).max)

VOCAB = 1025               # 1024 sentencepiece pieces + blank
BLANK_ID = 1024
N_DUR = 5                  # duration logits 0..4
MAX_TOKENS_PER_FRAME = 5

ENV_MODEL_DIR = "FROST_STATEFUL_MODEL_DIR"
ENV_LEGACY_MODEL_DIR = "FROST_06B_DIR"
ENV_CACHE_DIR = "FROST_STATEFUL_CACHE_DIR"


def default_model_dir() -> Path:
    """Model dir: ``FROST_STATEFUL_MODEL_DIR`` / ``FROST_06B_DIR`` / repo default."""
    for key in (ENV_MODEL_DIR, ENV_LEGACY_MODEL_DIR):
        val = os.environ.get(key)
        if val:
            return Path(val)
    return REPO_ROOT / DEFAULT_MODEL_SUBDIR


@dataclass(frozen=True)
class ModelPaths:
    model_dir: Path
    encoder: Path
    decoder: Path
    joiner: Path
    tokens: Path


def resolve_model_paths(model_dir: Union[str, Path, None] = None, *,
                        encoder: Union[str, Path, None] = None,
                        decoder: Union[str, Path, None] = None,
                        joiner: Union[str, Path, None] = None,
                        tokens: Union[str, Path, None] = None) -> ModelPaths:
    d = Path(model_dir) if model_dir is not None else default_model_dir()
    return ModelPaths(
        model_dir=d,
        encoder=Path(encoder) if encoder is not None else d / "encoder.int8.onnx",
        decoder=Path(decoder) if decoder is not None else d / "decoder.int8.onnx",
        joiner=Path(joiner) if joiner is not None else d / "joiner.int8.onnx",
        tokens=Path(tokens) if tokens is not None else d / "tokens.txt",
    )


DEFAULT_LEFT_WINDOW = 128   # L: verified attention left window for chunk_full (docs/STATEFUL_FIX_REPORT.md)
DEFAULT_CACHE_WINDOW = 128  # W: verified bounded KV-cache slice (last W frames kept as past)
MIN_SAFE_LOOKAHEAD = 20     # A < 20 (e.g. U16's A=16) collapses on long clips; A=24 (U24) is verified

# Bit-exact graph-level optimizations (docs/GRAPH_OPTIMIZATION_REPORT.md, docs/GRAPH_OPT_INTEGRATION_REPORT.md,
# docs/WAVE9_ENGINE_REPORT.md).
#   linpos_cache : cache the 24 per-layer relative-position projections per T_total (24 extra graph inputs)
#   linpos_pt    : cache them pre-transposed as [1, 8, 128, T_rel]; drop 24x Reshape_3 + Transpose_3 from the graph
#                  (requires linpos_cache; bit-identical layout-only transform; -195 nodes, -33 MB/chunk copies;
#                  StatefulParakeetEncoder also trims these feeds to the first T_total+E-1 columns, see LinPosTrimmer)
#   dw_exact     : depthwise int8 ConvInteger -> exact integer-semantics float Conv (same outputs)
#   nomask       : drop self-attention mask Where/Cast nodes (identity when attn_mask is all-False)
#   pre_nomask   : drop the 8 pre_encode padding-mask Muls + mask builder (exact iff length == audio width,
#                  always true for this module's feeds; -370 nodes, pre_encode sub-model 549 -> 136 nodes)
#   conv_halo    : replace the 4-frame zero right pad of each layer's depthwise conv with 4 copies of the
#                  per-channel window-mean halo of the GLU conv input, scaled by graph input ``halo_scale``
#                  (0.0 = exact zero pad -> bit-exact U24; 1.0 = wave-10/11 mean halo, fixes the conv-edge
#                  attention lock-on that causes long-clip greedy-TDT blank-run collapse; +1 scalar input)
# Bounded-KV-output graph rewriting was prototyped and rejected (bit-exact but ~10-14 ms/chunk slower).
DEFAULT_GRAPH_OPTS = ("linpos_cache", "linpos_pt", "dw_exact", "nomask", "pre_nomask")
_GRAPH_OPT_ORDER = ("linpos_cache", "linpos_pt", "dw_exact", "nomask", "pre_nomask", "conv_halo")
_GRAPH_OPT_ALIASES = {
    "linpos": "linpos_cache", "linpos_cache": "linpos_cache", "linear_pos": "linpos_cache",
    "linpos_pt": "linpos_pt", "linpos_pretranspose": "linpos_pt", "linear_pos_pt": "linpos_pt",
    "dw": "dw_exact", "dw_exact": "dw_exact", "dw_exact_intconv": "dw_exact", "dw:exact_intconv": "dw_exact",
    "nomask": "nomask", "no_mask": "nomask",
    "pre_nomask": "pre_nomask", "pre_nomask_muls": "pre_nomask",
    "conv_halo": "conv_halo", "halo": "conv_halo", "convhalo": "conv_halo",
}
# Conv-halo runner modes (docs/WAVE10_HALO_REPORT.md, docs/WAVE11_COLLAPSE_REPORT.md, docs/WAVE11_TINY_REPORT.md):
#   none          : feed halo_scale=0.0 (exact zero pad; bit-exact legacy U24 behavior)
#   mean          : feed halo_scale=1.0 on every chunk (window-mean right halo)
#   mean_tailgate : halo_scale=1.0 on full-lookahead chunks, 0.0 on truncated tail windows (finish() chunks);
#                   wave-11 best config: 0/27 long collapses, Libri90 2.28/3.46, TV 2.44, Monsoon6 word-identical
HALO_MODES = ("none", "mean", "mean_tailgate")
DEFAULT_HALO_MODE = "none"


def normalize_halo_mode(mode) -> str:
    """Validate a conv-halo mode: ``none | mean | mean_tailgate`` (None -> default)."""
    if mode is None:
        return DEFAULT_HALO_MODE
    if not isinstance(mode, str):
        raise ValueError(f"invalid conv_halo {mode!r}; choose from {HALO_MODES}")
    m = mode.strip().lower()
    aliases = {"off": "none", "tailgate": "mean_tailgate", "mean_tail": "mean_tailgate",
               "tailgate_mean": "mean_tailgate", "halo": "mean"}
    m = aliases.get(m, m)
    if m not in HALO_MODES:
        raise ValueError(f"invalid conv_halo {mode!r}; choose from {HALO_MODES}")
    return m
# The 8 pre_encode feature x broadcast-mask Muls removed by ``pre_nomask`` (all-ones when length == audio width).
PRE_ENCODE_MASK_MULS = ("Mul_7", "Mul_9", "Mul_13", "Mul_15", "Mul_17", "Mul_21", "Mul_23", "Mul_25")
LINPOS_MAX_T_TOTAL = 5000   # matches the 9999-row relative-position buffer (start 5000-T, end 4999+T)
LINPOS_DEFAULT_TAIL_LRU = 2


def _normalize_graph_opts(graph_opts) -> tuple:
    """Canonicalize ``graph_opts`` into a tuple of known option names (canonical order).

    ``None`` / ``False`` / ``()`` / ``"none"`` / ``"baseline"`` -> ``()`` (reference graph).
    ``True`` / ``"default"`` / ``"all"`` / ``"exact"`` -> :data:`DEFAULT_GRAPH_OPTS`.
    A single name or ``+``/``,``-separated string, or an iterable of names.
    ``linpos_pt`` requires ``linpos_cache``.
    """
    if graph_opts is None or graph_opts is False:
        return ()
    if graph_opts is True:
        return tuple(DEFAULT_GRAPH_OPTS)
    if isinstance(graph_opts, str):
        s = graph_opts.strip().lower()
        if s in ("", "none", "off", "baseline", "reference", "0", "false"):
            return ()
        if s in ("default", "all", "exact", "true", "1"):
            return tuple(DEFAULT_GRAPH_OPTS)
        parts = [p.strip() for p in s.replace(",", "+").split("+") if p.strip()]
    else:
        try:
            parts = [str(p).strip().lower() for p in graph_opts]
        except TypeError as e:
            raise ValueError(f"invalid graph_opts {graph_opts!r}") from e
    out = []
    for p in parts:
        if p in ("", "none", "off"):
            continue
        if p not in _GRAPH_OPT_ALIASES:
            raise ValueError(f"unknown graph option {p!r}; choose from {sorted(set(_GRAPH_OPT_ALIASES.values()))}")
        c = _GRAPH_OPT_ALIASES[p]
        if c not in out:
            out.append(c)
    if "linpos_pt" in out and "linpos_cache" not in out:
        raise ValueError("graph option 'linpos_pt' requires 'linpos_cache' (the pre-transposed layout is produced "
                         "by the linear_pos cache / prefix model)")
    return tuple(c for c in _GRAPH_OPT_ORDER if c in out)

# Collapse-detector thresholds (docs/STATEFUL_HARDEN_REPORT.md: Z_K2 + finish belt)
GATE_RAW_MEL_MAX = -12.0    # speech-active chunk iff core raw-mel max > this (dB log-mel)
MIN_PRIOR_TOKENS = 3        # require >= 3 streaming tokens before flagging (excludes silence / pure noise)
ZERO_RUN_K = 2              # online: consecutive speech-active zero-token chunks that trigger the flag
FIN_W = 4                   # finish belt: trailing window of chunks
FIN_MIN_SPEECH_S = 2.0      # finish belt: minimum speech-active seconds inside the window
FIN_RATE = 0.3              # finish belt: tokens per speech-second below this flags a collapse

# Final pass toggle (wave-10/wave-12): whole-file single-shot refinement at finish (docs/WAVE9_ACCURACY_REPORT.md).
#   off    : no extra refinement (collapse fallback safety is always active)
#   auto   : refine when the utterance was collapse-flagged OR audio duration >= FINAL_PASS_AUTO_MIN_DUR_S
#            (6.0 s); keeps 2.460% WER at ~50% of utterances
#   smart  : refine when collapse-flagged OR the streaming text contains digits OR duration >= 6 s
#            (Frost-native accuracy router; Earnings22 ~7.53-7.59% vs 8.06% streaming at 47-90% refine,
#            Libri90 2.460% at ~50% utts / 74% audio)
#   digit  : refine when collapse-flagged OR the streaming text contains digits (no duration arm;
#            finance/long-chunk profile: official OASR components on Earnings22 rescue=off baseline
#            7.645/7.663% -> 7.184/7.203% pooled/dw at 161/341 passes, better than always-refine 7.281%)
#   always : refine every utterance (audio mode only; feed_mel mode has no buffered audio)
FINAL_PASS_MODES = ("off", "auto", "always", "smart", "digit")
DEFAULT_FINAL_PASS = "off"           # session/CLI default preserves the reference streaming-only behavior
FINAL_PASS_AUTO_MIN_DUR_S = 6.0


def normalize_final_pass(mode) -> str:
    """Validate a final-pass mode: ``"off" | "auto" | "always" | "smart" | "digit"`` (case-insensitive; None -> default)."""
    if mode is None:
        return DEFAULT_FINAL_PASS
    if isinstance(mode, bool) or not isinstance(mode, str):
        raise ValueError(f"invalid final_pass {mode!r}; choose from {FINAL_PASS_MODES}")
    m = mode.strip().lower()
    if m not in FINAL_PASS_MODES:
        raise ValueError(f"invalid final_pass {mode!r}; choose from {FINAL_PASS_MODES}")
    return m


# Wave-14 online collapse rescue (local rewind + conv-halo quarantine; true streaming, no whole-file pass):
#   off    : no rescue (collapse fallback whole-file safety net only)
#   rewind : on a confirmed Z1 collapse (first speech-active zero-token chunk after >= 3 tokens followed
#            by a later speech-active chunk) restore the encoder/TDT/session snapshot from RESCUE_REWIND_BACK
#            chunks before the first zero chunk, replay the already-received normalized mel from there with
#            mean conv-halo for the rest of the utterance (quarantine), and suppress further Z1 triggers.
#            If the replay still produces RESCUE_ESCALATE_ZERO_RUN consecutive speech-active zero chunks,
#            escalate once to the deeper snapshot (RESCUE_DEEP_REWIND_BACK chunks before the zero run,
#            clamped to chunk 0) and replay with mean halo.  A post-rescue validation at finish
#            (trailing speech-active zero run / finish belt / zero tokens) still falls back whole-file as
#            a last-resort safety net; otherwise the rescued streaming text is final with text_source
#            "streaming" (no whole-file replacement).
#   auto   : rewind when the encoder session has the conv-halo graph input, else off (from_pretrained
#            adds the conv-halo graph option automatically so the default there is rewind).
RESCUE_MODES = ("off", "rewind", "auto")
DEFAULT_RESCUE = "auto"
RESCUE_REWIND_BACK = 2          # first rescue: rewind to first_zero - R (clamped to 0)
RESCUE_DEEP_REWIND_BACK = 4     # escalation: rewind to zero-run start - R_deep (clamped to 0)
RESCUE_ESCALATE_ZERO_RUN = 3    # escalation trigger: consecutive speech-active zero chunks in replay
RESCUE_QUARANTINE_MODE = "mean"  # conv-halo mode during quarantine (wave-12 mean halo)
RESCUE_SNAPSHOT_KEEP = 5        # ring of pre-chunk snapshots (>= DEEP_REWIND_BACK + 1)


def normalize_rescue(mode) -> str:
    """Validate a rescue mode: ``off | rewind | auto`` (case-insensitive; None -> auto)."""
    if mode is None:
        return DEFAULT_RESCUE
    if isinstance(mode, bool):
        return "rewind" if mode else "off"
    if not isinstance(mode, str):
        raise ValueError(f"invalid rescue {mode!r}; choose from {RESCUE_MODES}")
    m = mode.strip().lower()
    aliases = {"on": "rewind", "true": "rewind", "1": "rewind", "false": "off", "0": "off", "none": "off"}
    m = aliases.get(m, m)
    if m not in RESCUE_MODES:
        raise ValueError(f"invalid rescue {mode!r}; choose from {RESCUE_MODES}")
    return m


@dataclass(frozen=True)
class StreamConfig:
    """Streaming configuration.

    Fields: ``core_q`` = Q core frames per chunk; ``lookahead`` = A future
    encoder frames visible to attention (default 24); ``left_cache`` = L left
    attention window for ``chunk_full`` (keys allowed are cached keys
    ``k >= past_len - L`` plus all current-chunk keys; ``None``/``-1`` =
    unlimited); ``cache_window`` = W maximum KV frames kept as past between
    calls (``None`` = unbounded; the effective bound is ``max(W, L)`` when the
    mask is windowed, so slicing never drops keys the mask would still allow).
    ``experimental=True`` marks presets that are not validated for general use.
    ``chunk0_lookahead`` / ``chunk0_conv_halo`` optionally override only the
    first chunk; the normalizer remains aligned to the steady ``(core_q,
    lookahead)`` geometry.  Both are ``None`` for every legacy preset.
    """
    name: str
    core_q: int
    lookahead: int
    left_cache: Optional[int] = DEFAULT_LEFT_WINDOW
    mask_mode: str = "chunk_full"
    hide_lookahead_keys: bool = False
    cache_window: Optional[int] = DEFAULT_CACHE_WINDOW
    conv_halo: str = DEFAULT_HALO_MODE
    experimental: bool = False
    notes: str = ""
    chunk0_lookahead: Optional[int] = None
    chunk0_conv_halo: Optional[str] = None

    @property
    def left_window(self) -> Optional[int]:
        """Alias for ``left_cache`` (the L of the mask)."""
        return self.left_cache


STREAM_CONFIGS = {
    # Verified fixed default: Q=16 core, A=24 lookahead, L=128 left window, W=128 bounded KV cache.
    # Libri 180 clean/other WER 2.46/3.31, Libri 60+30 2.63/3.13, TV 3.66/1.00, Monsoon6 6.38/2.43.
    "U24": StreamConfig("U24", core_q=16, lookahead=24, left_cache=128, cache_window=128),
    # Wave-11 root-cause fix candidates (opt-in until validated on the full benchmarks): tail-gated
    # window-mean conv halo removes the corrupted zero-pad tail-4 keys at the chunk right edge.
    # U24H / U20H = tail-gated mean halo at A=24 (1.92 s) / A=20 (1.60 s lookahead, E=36 = -10% frames).
    "U24H": StreamConfig("U24H", core_q=16, lookahead=24, left_cache=128, cache_window=128,
                         conv_halo="mean_tailgate",
                         notes="U24 + tail-gated mean conv halo (wave-11 collapse fix)"),
    "U20H": StreamConfig("U20H", core_q=16, lookahead=20, left_cache=128, cache_window=128,
                         conv_halo="mean_tailgate",
                         notes="A=20 (1.6 s) + tail-gated mean conv halo (wave-11 best subset config)"),
    "U22H": StreamConfig("U22H", core_q=16, lookahead=22, left_cache=128, cache_window=128,
                         conv_halo="mean_tailgate",
                         notes="A=22 (1.76 s) + tail-gated mean conv halo"),
    "U24M": StreamConfig("U24M", core_q=16, lookahead=24, left_cache=128, cache_window=128,
                         conv_halo="mean",
                         notes="U24 + all-chunk mean conv halo (no tail gate)"),
    "U20M": StreamConfig("U20M", core_q=16, lookahead=20, left_cache=128, cache_window=128,
                         conv_halo="mean",
                         notes="A=20 + all-chunk mean conv halo (no tail gate)"),
    # Wave-15 H14 candidate (experiments/exp2e_negative_control.py): exactly chunk 0 Q16/A16
    # + mean halo, then steady Q16/A24 + zero pad.  RunningNormalizer deliberately stays on the
    # steady Q16/A24 schedule (128/192/256/320/448/...), including across the chunk-0 ramp.
    "U24H14": StreamConfig(
        "U24H14", core_q=16, lookahead=24, left_cache=128, cache_window=128,
        conv_halo="none", experimental=True, chunk0_lookahead=16, chunk0_conv_halo="mean",
        notes="opt-in H14 candidate: chunk 0 A16 + mean halo, then A24 + zero pad; "
              "Libri90 2.3577% vs U24 2.5302%, 0 collapses; full-Libri validation pending"),
    # LEGACY / EXPERIMENTAL / UNRELIABLE: A=16 lookahead collapses on several 10-20 s clips even
    # with L=128 / unlimited cache (needs A>=20).  Kept only to reproduce old experiments; emits a
    # warning from StatefulParakeetEncoder and is rejected by the live server.
    "U16": StreamConfig(
        "U16", core_q=16, lookahead=16, left_cache=128, cache_window=128, experimental=True,
        notes="A=16 lookahead collapses on several long clips (needs A>=20); legacy/unreliable - use U24"),
}
DEFAULT_CONFIG = "U24"


def get_stream_config(config: Union[str, StreamConfig] = DEFAULT_CONFIG) -> StreamConfig:
    if isinstance(config, StreamConfig):
        return config
    key = str(config).upper()
    if key not in STREAM_CONFIGS:
        raise ValueError(f"unknown stream config {config!r}; choose from {sorted(STREAM_CONFIGS)}")
    return STREAM_CONFIGS[key]


# Display-only provisional stream presets (docs/PROVISIONAL_DISPLAY_REPORT.md).  These
# reserve the SAME Q=16 core frame grid as committed U24 (so provisional chunks/tokens
# line up frame-for-frame with committed chunks) but use A=8 lookahead so dim tail
# text can appear ~1.28 s earlier.  They are DISPLAY-ONLY: provisional tokens never
# commit and never influence the committed stream / detector / fallback.
PROVISIONAL_CONFIGS = {
    # Default: Q16 A8 L128 W128, lookahead keys hidden from attention (needs mask-capable graph).
    "M8": StreamConfig("M8", core_q=16, lookahead=8, left_cache=128, cache_window=128,
                       mask_mode="chunk_full", hide_lookahead_keys=True, experimental=True,
                       notes="display-only provisional stream (masked lookahead keys); never commits"),
    # Alternate: lookahead keys visible (attention mask stays all-False -> works on the nomask graph too).
    "U8": StreamConfig("U8", core_q=16, lookahead=8, left_cache=128, cache_window=128,
                       mask_mode="chunk_full", hide_lookahead_keys=False, experimental=True,
                       notes="display-only provisional stream (visible lookahead keys); never commits"),
}
DEFAULT_PROVISIONAL_CONFIG = "M8"


def get_provisional_config(config: Union[str, StreamConfig, None] = None) -> StreamConfig:
    """Resolve a display-only provisional stream preset (``None`` -> ``M8``)."""
    if config is None:
        return PROVISIONAL_CONFIGS[DEFAULT_PROVISIONAL_CONFIG]
    if isinstance(config, StreamConfig):
        return config
    key = str(config).strip().upper()
    if key not in PROVISIONAL_CONFIGS:
        raise ValueError(f"unknown provisional config {config!r}; choose from {sorted(PROVISIONAL_CONFIGS)}")
    return PROVISIONAL_CONFIGS[key]


# ---------------------------------------------------------------------------
# combined graph surgery (ported from the verified combined_lib.py)
# ---------------------------------------------------------------------------
def _find_node(g, name: str) -> int:
    hits = [i for i, n in enumerate(g.node) if n.name == name]
    assert len(hits) == 1, (name, hits)
    return hits[0]


def _init_i64(g, name: str, vals) -> None:
    from onnx import numpy_helper

    g.initializer.append(numpy_helper.from_array(np.array(vals, dtype=np.int64), name))


# ---------------------------------------------------------------------------
# Graph-level bit-exact optimizations (linpos_cache / dw_exact / nomask)
# ---------------------------------------------------------------------------
def _node_by_name(g, name: str):
    hits = [n for n in g.node if n.name == name]
    assert len(hits) == 1, (name, len(hits))
    return hits[0]


def _by_output(g) -> dict:
    d = {}
    for n in g.node:
        for o in n.output:
            if o:
                d[o] = n
    return d


def _consumer(g, tensor: str, op_type: Optional[str] = None):
    hits = [n for n in g.node if tensor in n.input]
    assert len(hits) == 1, (tensor, [(n.name, n.op_type) for n in hits])
    if op_type is not None:
        assert hits[0].op_type == op_type, (tensor, hits[0].name, hits[0].op_type)
    return hits[0]


def _get_init(g, name: str) -> np.ndarray:
    from onnx import numpy_helper

    for t in g.initializer:
        if t.name == name:
            return numpy_helper.to_array(t)
    raise KeyError(name)


def _remove_nodes(g, names) -> None:
    names = set(names)
    keep = [n for n in g.node if n.name not in names]
    del g.node[:]
    g.node.extend(keep)


def _topo_sort(model) -> None:
    """Deterministic topological order of graph nodes (stable on original indices)."""
    import heapq

    g = model.graph
    nodes = list(g.node)
    prod = {}
    for i, n in enumerate(nodes):
        for o in n.output:
            if o:
                prod[o] = i
    indeg = [0] * len(nodes)
    children: list[list[int]] = [[] for _ in nodes]
    for i, n in enumerate(nodes):
        deps = set()
        for x in n.input:
            if x and x in prod and prod[x] != i:
                deps.add(prod[x])
        indeg[i] = len(deps)
        for d in deps:
            children[d].append(i)
    h = [i for i in range(len(nodes)) if indeg[i] == 0]
    heapq.heapify(h)
    order = []
    while h:
        i = heapq.heappop(h)
        order.append(i)
        for j in children[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                heapq.heappush(h, j)
    assert len(order) == len(nodes), f"cycle in patched graph ({len(order)}/{len(nodes)} nodes sorted)"
    new_nodes = [nodes[i] for i in order]
    del g.node[:]
    g.node.extend(new_nodes)


def _prune_dead(model) -> None:
    """Keep only nodes/initializers/value_info reachable from the graph outputs, then topo-sort."""
    g = model.graph
    prod = _by_output(g)
    visited = set()
    stack = [o.name for o in g.output]
    while stack:
        t = stack.pop()
        n = prod.get(t)
        if n is None or id(n) in visited:
            continue
        visited.add(id(n))
        for x in n.input:
            if x:
                stack.append(x)
    keep_nodes = [n for n in g.node if id(n) in visited]
    used = set()
    for n in keep_nodes:
        for x in n.input:
            if x:
                used.add(x)
    keep_inits = [t for t in g.initializer if t.name in used]
    keep_vi = [v for v in g.value_info if v.name in used]
    del g.node[:]
    g.node.extend(keep_nodes)
    del g.initializer[:]
    g.initializer.extend(keep_inits)
    del g.value_info[:]
    g.value_info.extend(keep_vi)
    _topo_sort(model)


def _extract_linpos_params(model):
    """Extract the relative-position buffer + 24 per-layer linear_pos weights/scales/zero-points.

    Must be called on the patched model *before* the linear_pos chains are pruned.
    Returns ``(buf, params)`` where ``buf`` is the [1, 9999, 1024] float32 pos buffer and
    ``params[k] = {"W": uint8 [1024,1024], "wzp": uint8 scalar, "wscale": float32 scalar}``.
    """
    from onnx import numpy_helper

    g = model.graph
    inits = {t.name: t for t in g.initializer}
    buf = None
    for n in g.node:
        if n.op_type == "Constant" and list(n.output) == ["onnx::Slice_1244"]:
            for a in n.attribute:
                if a.name == "value":
                    buf = np.ascontiguousarray(numpy_helper.to_array(a.t))
            break
    assert buf is not None and buf.shape == (1, 9999, 1024), None if buf is None else buf.shape
    params = []
    for k in range(NL):
        p = f"/layers.{k}/self_attn/linear_pos/"
        mm = _node_by_name(g, p + "MatMul_quant")
        assert mm.op_type == "MatMulInteger" and mm.input[0] == "/pos_enc/Slice_output_0_quantized", (k, mm.op_type)
        sm = _node_by_name(g, p + "MatMul_quant_scales_mul")
        assert sm.op_type == "Mul" and sm.input[0] == "/pos_enc/Slice_output_0_scale", (k, sm.op_type)
        params.append({
            "W": np.ascontiguousarray(numpy_helper.to_array(inits[mm.input[1]])),
            "wzp": np.ascontiguousarray(numpy_helper.to_array(inits[mm.input[3]])),
            "wscale": np.ascontiguousarray(numpy_helper.to_array(inits[sm.input[1]])),
        })
    return buf, params


def _apply_linpos_cache(model, *, pretranspose: bool = False) -> None:
    """Replace the per-layer linear_pos projection by 24 graph inputs ``linear_pos_k``.

    ``pretranspose=False`` (layout of plain ``linpos_cache``): inputs are ``[1, T_rel, 1024]``;
    the graph keeps each layer's ``Reshape_3`` + ``Transpose_3`` (``[1,T_rel,1024] ->
    [1,T_rel,8,128] -> [1,8,128,T_rel]``) before the rel-pos ``MatMul``.

    ``pretranspose=True`` (wave-9 exact transform ``linpos_pt``): inputs are ``[1, 8, 128, T_rel]``
    (the :class:`LinPosCache` prefix model emits that layout directly), the rel-pos ``MatMul``
    consumes the input directly and the 24x ``Reshape_3`` + ``Transpose_3`` nodes are dropped
    (their dead shape chains are pruned later).  Pure layout change -> bit-identical outputs.
    """
    from onnx import TensorProto, helper

    g = model.graph
    if pretranspose:
        for k in range(NL):
            g.input.append(helper.make_tensor_value_info(f"linear_pos_{k}", TensorProto.FLOAT, [1, 8, 128, "T_rel"]))
            p = f"/layers.{k}/self_attn/"
            r3 = _node_by_name(g, p + "Reshape_3")
            t3 = _node_by_name(g, p + "Transpose_3")
            mm = _node_by_name(g, p + "MatMul")
            assert r3.op_type == "Reshape" and t3.op_type == "Transpose" and mm.op_type == "MatMul", (k, r3.op_type, t3.op_type, mm.op_type)
            src = p + "linear_pos/MatMul_output_0"
            assert list(r3.input)[0] == src and list(t3.input)[0] == r3.output[0] and list(mm.input)[1] == t3.output[0], (k, list(r3.input), list(t3.input), list(mm.input))
            mm.input[1] = f"linear_pos_{k}"
            _remove_nodes(g, [r3.name, t3.name])
        return
    for k in range(NL):
        g.input.append(helper.make_tensor_value_info(f"linear_pos_{k}", TensorProto.FLOAT, [1, "T_rel", 1024]))
        p = f"/layers.{k}/self_attn/"
        src = p + "linear_pos/MatMul_output_0"
        n_rew = 0
        for n in g.node:
            for i, x in enumerate(n.input):
                if x == src:
                    n.input[i] = f"linear_pos_{k}"
                    n_rew += 1
        assert n_rew >= 1, (k, n_rew)
        if k == 0:
            # only layer 0's Shape_1 reads the pos_enc slice shape; layers 1..23 reuse these shape tensors
            sh1 = _node_by_name(g, p + "Shape_1")
            assert sh1.op_type == "Shape" and list(sh1.input) == ["/pos_enc/Slice_output_0"], (k, sh1.op_type, list(sh1.input))
            sh1.input[0] = "linear_pos_0"


def _apply_pre_nomask(model) -> None:
    """Remove the 8 ``/pre_encode/conv/`` padding-mask ``Mul`` nodes (exact iff ``length == audio width``).

    NeMo's length-derived validity bounds cover the full conv extent whenever ``length`` equals the
    audio_signal time width, so all 8 broadcast mask tensors are all-ones (verified on 13 widths in
    docs/WAVE9_ENGINE_REPORT.md) and the Muls are the identity.  Each Mul output is rewired to its
    feature input; the whole Equal/Where/Expand/Less/shape mask builder becomes dead and is pruned
    (-370 graph nodes; pre_encode sub-model 549 -> 136 nodes, ~1.5x faster).  Independent of
    ``nomask`` (which is about the self-attention mask).
    """
    g = model.graph
    bo = _by_output(g)
    rm = []
    for nm in PRE_ENCODE_MASK_MULS:
        n = _node_by_name(g, f"/pre_encode/conv/{nm}")
        assert n.op_type == "Mul", (nm, n.op_type)
        src, msk = n.input[0], n.input[1]
        p_mask = bo.get(msk)
        assert p_mask is None or p_mask.op_type in ("Expand", "Cast", "Constant"), (nm, msk, p_mask.op_type if p_mask else None)
        p_src = bo.get(src)
        assert p_src is not None and p_src.op_type not in ("Equal", "Where", "Cast", "Unsqueeze", "Expand", "Range", "Less"), (nm, src, p_src.op_type if p_src else None)
        n_rew = 0
        for c in g.node:
            for i, x in enumerate(c.input):
                if x == n.output[0]:
                    c.input[i] = src
                    n_rew += 1
        assert n_rew >= 1, (nm, n_rew)
        rm.append(n.name)
    _remove_nodes(g, rm)


def _apply_nomask(model) -> None:
    """Remove self-attn mask Where/Where_1/Cast_1/Cast_2 (exact identity when attn_mask is all-False)."""
    g = model.graph
    rm = []
    for k in range(NL):
        p = f"/layers.{k}/self_attn/"
        wh = _node_by_name(g, p + "Where")
        wh1 = _node_by_name(g, p + "Where_1")
        c1 = _node_by_name(g, p + "Cast_1")
        c2 = _node_by_name(g, p + "Cast_2")
        assert wh.op_type == "Where" and wh1.op_type == "Where", (k, wh.op_type, wh1.op_type)
        assert list(wh.input) == [c1.output[0], wh.input[1], wh.input[2]] and list(wh1.input) == [c2.output[0], wh1.input[1], wh1.input[2]]
        assert list(c1.input) == ["attn_mask"] and list(c2.input) == ["attn_mask"], (k, list(c1.input), list(c2.input))
        soft = _consumer(g, wh.output[0])
        assert soft.op_type == "Softmax" and list(soft.input) == [wh.output[0]], (k, soft.op_type, list(soft.input))
        soft.input[0] = wh.input[2]   # Div output
        mm2 = _node_by_name(g, p + "MatMul_2")
        assert mm2.input[0] == wh1.output[0], (k, list(mm2.input))
        mm2.input[0] = wh1.input[2]   # Softmax output
        rm += [wh.name, wh1.name, c1.name, c2.name]
    _remove_nodes(g, rm)


def _apply_dw_exact(model) -> None:
    """Rewrite depthwise int8 ConvInteger (group=1024, kernel=9) as an exact integer-semantics float Conv.

    Keeps Pad + DynamicQuantizeLinear; computes ``x_adj = Cast(x_q)-Cast(zp)`` in float32 and runs a
    float ``Conv`` with integer-float weights ``w_q - w_zp``; every product/sum is an exact integer
    ``< 2**24`` in float32, then the original ``scale_x*scale_w`` Mul and bias Add are applied unchanged
    -> bit-identical outputs, but ~16-22x faster than ORT's generic grouped ConvInteger path.
    """
    from onnx import TensorProto, helper, numpy_helper

    g = model.graph
    bo = _by_output(g)
    rm = []
    add = []
    for k in range(NL):
        p = f"/layers.{k}/conv/depthwise_conv/"
        ci = _node_by_name(g, p + "Conv_quant")
        assert ci.op_type == "ConvInteger", (k, ci.op_type)
        dql = bo[ci.input[0]]
        pad = bo[dql.input[0]]
        assert dql.op_type == "DynamicQuantizeLinear" and pad.op_type == "Pad", (k, pad.op_type, dql.op_type)
        xq, xscale, xzp = dql.output
        cast = _consumer(g, ci.output[0], "Cast")
        out_mul = _consumer(g, cast.output[0], "Mul")
        smul = bo[out_mul.input[1]]
        assert smul.op_type == "Mul", (k, smul.op_type)
        bias_add = _consumer(g, out_mul.output[0], "Add")
        assert bias_add.output[0] == p + "Conv_output_0", (k, list(bias_add.output))
        bias_reshape = bo[bias_add.input[1]]
        assert bias_reshape.op_type == "Reshape", (k, bias_reshape.op_type)
        conv_in = pad.input[0]
        assert conv_in == f"convsub/conv_in_{k}", (k, conv_in)
        w = np.asarray(_get_init(g, ci.input[1]))
        wzp = np.asarray(_get_init(g, ci.input[3]))
        wscale = np.asarray(_get_init(g, smul.input[1]))
        bias = np.asarray(_get_init(g, bias_reshape.input[0]))
        w_adj = (w.astype(np.float32) - float(wzp)).astype(np.float32)
        bias3 = bias.astype(np.float32).reshape(1, 1024, 1)   # same broadcast shape as original Reshape bias
        w_name = f"gopt/dw/{k}/w_adj"
        b_name = f"gopt/dw/{k}/bias"
        g.initializer.append(numpy_helper.from_array(w_adj, w_name))
        g.initializer.append(numpy_helper.from_array(bias3, b_name))
        add.append(helper.make_node("Cast", [xq], [f"gopt/dw/{k}/xq_f"], to=TensorProto.FLOAT, name=f"gopt/dw/{k}/cast_xq"))
        add.append(helper.make_node("Cast", [xzp], [f"gopt/dw/{k}/zp_f"], to=TensorProto.FLOAT, name=f"gopt/dw/{k}/cast_zp"))
        add.append(helper.make_node("Sub", [f"gopt/dw/{k}/xq_f", f"gopt/dw/{k}/zp_f"], [f"gopt/dw/{k}/x_adj"], name=f"gopt/dw/{k}/sub_zp"))
        add.append(helper.make_node("Conv", [f"gopt/dw/{k}/x_adj", w_name], [f"gopt/dw/{k}/acc"],
                                    name=f"gopt/dw/{k}/conv_exact", group=1024, kernel_shape=[9], pads=[0, 0], strides=[1], dilations=[1]))
        add.append(helper.make_node("Mul", [f"gopt/dw/{k}/acc", smul.output[0]], [f"gopt/dw/{k}/scaled"], name=f"gopt/dw/{k}/mul_scale"))
        add.append(helper.make_node("Add", [f"gopt/dw/{k}/scaled", b_name], [p + "Conv_output_0"], name=f"gopt/dw/{k}/add_bias"))
        rm += [ci.name, cast.name, out_mul.name, bias_add.name]
    _remove_nodes(g, rm)
    g.node.extend(add)


def _apply_conv_halo(model) -> None:
    """Replace the 4-frame zero right conv pad of all 24 layers with a scaled window-mean halo.

    For each layer ``k`` the original graph has
    ``Pad(convsub/conv_in_k [1,1024,4+E], pads=[0,0,0,0,0,4]) -> [1,1024,E+8]`` before the depthwise
    conv (kernel 9).  The 4 zero frames at the window right edge are OOD for the frozen encoder; late-layer
    attention can lock onto the corrupted tail-4 keys (wave-11 root cause).  This transform replaces the
    Pad with ``Concat([conv_in_k, halo_k], axis=2)`` where ``halo_k`` is 4 copies of
    ``mean_t(channel) of /layers.k/conv/Where_output_0 (GLU conv input)`` multiplied by the new float32
    scalar graph input ``halo_scale``.  ``halo_scale=0.0`` reproduces the exact zero pad (bit-exact
    legacy outputs, the DQL sees identical zeros); ``1.0`` is the wave-10/11 mean halo.

    Must run after :func:`_apply_dw_exact` (which expects the Pad node) and before ``_prune_dead``.
    Adds one graph input ``halo_scale`` (77 -> 78 non-linpos inputs; 101 -> 102 with linpos_cache).
    """
    from onnx import TensorProto, helper

    g = model.graph
    g.input.append(helper.make_tensor_value_info("halo_scale", TensorProto.FLOAT, []))
    add = []
    for k in range(NL):
        p = f"/layers.{k}/conv/depthwise_conv/"
        pad = _node_by_name(g, p + "Pad")
        assert pad.op_type == "Pad" and list(pad.input)[0] == f"convsub/conv_in_{k}", (k, pad.op_type, list(pad.input))
        where_out = f"/layers.{k}/conv/Where_output_0"
        ma, h4, hs = f"gopt/halo/mean_{k}", f"gopt/halo/halo4_{k}", f"gopt/halo/halo_scaled_{k}"
        add.append(helper.make_node("ReduceMean", [where_out], [ma], name=f"gopt/halo/reduce_mean_{k}",
                                    axes=[2], keepdims=1))
        add.append(helper.make_node("Concat", [ma, ma, ma, ma], [h4], name=f"gopt/halo/concat4_{k}", axis=2))
        add.append(helper.make_node("Mul", [h4, "halo_scale"], [hs], name=f"gopt/halo/scale_{k}"))
        pad_out = pad.output[0]
        pad.ClearField("attribute")
        pad.op_type = "Concat"
        pad.name = f"gopt/halo/pad_concat_{k}"
        del pad.input[:]
        pad.input.extend([f"convsub/conv_in_{k}", hs])
        pad.attribute.append(helper.make_attribute("axis", 2))
        assert pad_out == p + "Pad_output_0", (k, pad_out)
    g.node.extend(add)


def _build_linpos_prefix_model(buf: np.ndarray, params: Sequence[dict], *, pretranspose: bool = False):
    """Tiny ONNX graph computing the 24 cached ``linear_pos_k`` tensors for a given ``T_total``.

    Output layout: ``[1, T_rel, 1024]`` (``pretranspose=False``) or ``[1, 8, 128, T_rel]``
    (``pretranspose=True``, ``linpos_pt``): the float32 projection output is reshaped
    ``[1, T_rel, 8, 128]`` and transposed ``perm=[0, 2, 3, 1]`` inside the tiny prefix graph
    (pure data movement, bit-identical values; runs once per ``T_total`` on a cache miss).
    """
    from onnx import TensorProto, helper, numpy_helper

    nodes = []
    inits = [numpy_helper.from_array(np.asarray(buf, dtype=np.float32), "pos_buffer"),
             numpy_helper.from_array(np.array([0], dtype=np.int64), "axes0"),
             numpy_helper.from_array(np.array([1], dtype=np.int64), "axes1"),
             numpy_helper.from_array(np.array([1], dtype=np.int64), "steps1")]
    if pretranspose:
        inits.append(numpy_helper.from_array(np.array([0, -1, 8, 128], dtype=np.int64), "linpos_pt_shape"))
    nodes.append(helper.make_node("Constant", [], ["c5000"], value=numpy_helper.from_array(np.array(5000, dtype=np.int64), "c5000_v"), name="c5000"))
    # Same arithmetic as the original /pos_enc chain: start = 5000 - T_total; end = (5000 + T_total) - 1
    nodes.append(helper.make_node("Sub", ["c5000", "T_total"], ["starts"], name="pos_starts"))
    nodes.append(helper.make_node("Add", ["c5000", "T_total"], ["add5000"], name="pos_add"))
    nodes.append(helper.make_node("Constant", [], ["c1"], value=numpy_helper.from_array(np.array(1, dtype=np.int64), "c1_v"), name="c1"))
    nodes.append(helper.make_node("Sub", ["add5000", "c1"], ["ends"], name="pos_ends"))
    nodes.append(helper.make_node("Unsqueeze", ["starts", "axes0"], ["su"], name="pos_su"))
    nodes.append(helper.make_node("Unsqueeze", ["ends", "axes0"], ["eu"], name="pos_eu"))
    nodes.append(helper.make_node("Slice", ["pos_buffer", "su", "eu", "axes1", "steps1"], ["pos_slice"], name="pos_slice"))
    nodes.append(helper.make_node("DynamicQuantizeLinear", ["pos_slice"], ["pos_q", "pos_scale", "pos_zp"], name="pos_dql"))
    outputs = []
    for k, pr in enumerate(params):
        W = numpy_helper.from_array(np.asarray(pr["W"], dtype=np.uint8), f"W_{k}")
        wz = numpy_helper.from_array(np.asarray(pr["wzp"], dtype=np.uint8), f"wzp_{k}")
        ws = numpy_helper.from_array(np.asarray(pr["wscale"], dtype=np.float32), f"wscale_{k}")
        inits.extend([W, wz, ws])
        nodes.append(helper.make_node("MatMulInteger", ["pos_q", f"W_{k}", "pos_zp", f"wzp_{k}"], [f"mm_{k}"], name=f"linpos_mm_{k}"))
        nodes.append(helper.make_node("Cast", [f"mm_{k}"], [f"mmf_{k}"], to=TensorProto.FLOAT, name=f"linpos_cast_{k}"))
        nodes.append(helper.make_node("Mul", ["pos_scale", f"wscale_{k}"], [f"sm_{k}"], name=f"linpos_sm_{k}"))
        if pretranspose:
            nodes.append(helper.make_node("Mul", [f"mmf_{k}", f"sm_{k}"], [f"linpos_flat_{k}"], name=f"linpos_out_{k}"))
            nodes.append(helper.make_node("Reshape", [f"linpos_flat_{k}", "linpos_pt_shape"], [f"linpos_rs_{k}"],
                                          name=f"linpos_pt_reshape_{k}"))
            nodes.append(helper.make_node("Transpose", [f"linpos_rs_{k}"], [f"linear_pos_{k}"], perm=[0, 2, 3, 1],
                                          name=f"linpos_pt_transpose_{k}"))
            outputs.append(helper.make_tensor_value_info(f"linear_pos_{k}", TensorProto.FLOAT, [1, 8, 128, "T_rel"]))
        else:
            nodes.append(helper.make_node("Mul", [f"mmf_{k}", f"sm_{k}"], [f"linear_pos_{k}"], name=f"linpos_out_{k}"))
            outputs.append(helper.make_tensor_value_info(f"linear_pos_{k}", TensorProto.FLOAT, [1, "T_rel", 1024]))
    graph = helper.make_graph(nodes, "linpos_prefix",
                              [helper.make_tensor_value_info("T_total", TensorProto.INT64, [])], outputs, initializer=inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m


class LinPosCache:
    """Bounded per-``T_total`` cache of the 24 per-layer relative-position projections.

    Built automatically by :func:`build_encoder_session` when the ``linpos_cache`` graph option is active.
    A tiny prefix ORT session (pos buffer + 24 linear_pos weights, ~66 MB model) computes all 24
    ``linear_pos_k`` tensors for a given ``T_total`` with the same op pattern as the
    original graph (bit-identical).  Values depend only on ``T_total``, never on audio or streaming state.
    With ``pretranspose=True`` (graph option ``linpos_pt``) the prefix model emits the cached tensors
    directly in the pre-transposed layout ``[1, 8, 128, 2*T_total-1]`` (the layout the optimized graph's
    rel-pos ``MatMul`` consumes; no per-chunk Reshape/Transpose in the main graph).

    Cache policy: "structured" ramp/steady values ``T_total = pin_base + k * pin_mod`` (default for
    Q=16/A=24: ``40, 56, ..., 168``; set by :meth:`set_pin_policy` from the encoder's Q/A) are pinned
    (9 entries, <= 183 MB; each entry is ``24 * (2*T_total-1) * 1024 * 4`` bytes, 32.9 MB at T=168) and tail
    values go into a small LRU (``max_tail_entries=2``, <= 66 MB).  A cache miss runs the prefix session
    (e.g. ~33 ms once at T=168, 8-16 ms at T=40) and the encoder attributes that time to the chunk's
    ``enc_s``.  Thread-safe (one lock; concurrent sessions sharing a session share this cache).
    """

    def __init__(self, prefix_model, *, threads: int = 2, max_tail_entries: int = LINPOS_DEFAULT_TAIL_LRU,
                 pin_base: Optional[int] = None, pin_mod: Optional[int] = None, pretranspose: bool = False):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = True
        so.enable_mem_pattern = True
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(prefix_model, sess_options=so, providers=["CPUExecutionProvider"])
        self.out_names = [o.name for o in self.sess.get_outputs()]
        if len(self.out_names) != NL:
            raise RuntimeError(f"linpos prefix session has {len(self.out_names)} outputs, expected {NL}")
        self.threads = int(threads)
        self.pretranspose = bool(pretranspose)
        self.max_tail_entries = max(0, int(max_tail_entries))
        self._lock = threading.RLock()
        self.pinned: dict = {}
        self.tail: "OrderedDict[int, list]" = OrderedDict()
        self.pin_base: Optional[int] = None
        self.pin_mod: Optional[int] = None
        self.compute_count: dict = {}
        self.compute_ms: dict = {}
        self.evictions = 0
        self.hits = 0
        self.misses = 0
        self.last_compute_s = 0.0
        if pin_base is not None and pin_mod is not None:
            self.set_pin_policy(pin_base, pin_mod)

    def _matches_pin(self, T_total: int) -> bool:
        return (self.pin_base is not None and self.pin_mod is not None and self.pin_mod > 0
                and T_total >= self.pin_base and (T_total - self.pin_base) % self.pin_mod == 0)

    def set_pin_policy(self, pin_base: Optional[int], pin_mod: Optional[int]) -> None:
        """Set the pinned ramp/steady pattern ``T_total = pin_base + k*pin_mod`` (k >= 0)."""
        pin_base = None if pin_base is None else int(pin_base)
        pin_mod = None if pin_mod is None else int(pin_mod)
        with self._lock:
            if (pin_base, pin_mod) == (self.pin_base, self.pin_mod):
                return
            self.pin_base, self.pin_mod = pin_base, pin_mod
            # discard pinned entries that no longer match the new policy (cheap to recompute if needed)
            for T in list(self.pinned.keys()):
                if not self._matches_pin(T):
                    del self.pinned[T]

    def get_with_timing(self, T_total: int):
        """Return ``(list_of_24_float32_arrays, compute_seconds)``; ``compute_seconds`` is 0.0 on a cache hit."""
        T_total = int(T_total)
        if T_total < 1 or T_total > LINPOS_MAX_T_TOTAL:
            raise ValueError(f"T_total={T_total} unsupported by the linear_pos cache "
                             f"(supported range 1..{LINPOS_MAX_T_TOTAL}, the relative-position buffer extent)")
        with self._lock:
            self.last_compute_s = 0.0
            arrs = self.pinned.get(T_total)
            if arrs is not None:
                self.hits += 1
                return arrs, 0.0
            arrs = self.tail.get(T_total)
            if arrs is not None:
                self.tail.move_to_end(T_total)
                self.hits += 1
                return arrs, 0.0
            self.misses += 1
            t0 = time.perf_counter()
            outs = self.sess.run(self.out_names, {"T_total": np.array(T_total, dtype=np.int64)})
            dt = time.perf_counter() - t0
            self.last_compute_s = dt
            self.compute_count[T_total] = self.compute_count.get(T_total, 0) + 1
            self.compute_ms[T_total] = round(self.compute_ms.get(T_total, 0.0) + dt * 1000.0, 2)
            arrs = [np.ascontiguousarray(o) for o in outs]
            T_rel = 2 * T_total - 1
            want = (1, 8, 128, T_rel) if self.pretranspose else (1, T_rel, 1024)
            if arrs[0].shape != want:
                raise RuntimeError(f"linpos prefix model produced {arrs[0].shape}, expected {want} for T_total={T_total} "
                                   f"(pretranspose={self.pretranspose}); build the prefix model with the same pretranspose "
                                   f"setting as the encoder graph (linpos_pt)")
            if self._matches_pin(T_total):
                self.pinned[T_total] = arrs
            else:
                self.tail[T_total] = arrs
                while len(self.tail) > self.max_tail_entries:
                    self.tail.popitem(last=False)
                    self.evictions += 1
            return arrs, dt

    def get(self, T_total: int):
        """Return the cached list of 24 ``linear_pos_k`` arrays for ``T_total`` (computing on a miss)."""
        return self.get_with_timing(T_total)[0]

    def entries(self) -> int:
        with self._lock:
            return len(self.pinned) + len(self.tail)

    def cache_bytes(self) -> int:
        with self._lock:
            tot = 0
            for d in (self.pinned, self.tail):
                for arrs in d.values():
                    tot += sum(a.nbytes for a in arrs)
            return tot

    def stats(self) -> dict:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                    "pinned": sorted(self.pinned.keys()), "tail": list(self.tail.keys()),
                    "entries": len(self.pinned) + len(self.tail),
                    "cache_mb": round(self.cache_bytes() / 1e6, 1),
                    "pin_base": self.pin_base, "pin_mod": self.pin_mod,
                    "max_tail_entries": self.max_tail_entries, "pretranspose": self.pretranspose}


# ---------------------------------------------------------------------------
# Runner-side rel-pos column trim (linpos_pt layout only)
# ---------------------------------------------------------------------------
def needed_relpos_cols(T_total: int, E: int) -> int:
    """Exact number of relative-position columns (``M``) consumed by the rel-shift chain.

    For the pre-transposed ``linpos_pt`` input layout ``linear_pos_k [1, 8, 128, T_rel]``
    (``T_rel = 2*T_total - 1``, ``T_total = cache_len + E``) the graph's Pad/Reshape/Slice
    rel-shift chain derives every shape dynamically from the MatMul output and only reads
    columns ``0 .. T_total + E - 2``.  Each column of the rel-pos MatMul is an independent
    fp32 dot product, so feeding the contiguous prefix ``linear_pos_k[..., :M]`` is
    bit-exact (wave-12: 74/74 outputs x 7 geometries, IOBinding, 16 s streaming parity).
    """
    return int(T_total) + int(E) - 1


class LinPosTrimmer:
    """Slices ``linear_pos_k [1,8,128,T_rel]`` to the exact used prefix ``[1,8,128,M]``.

    ``M = T_total + E - 1`` (:func:`needed_relpos_cols`) with ``T_total = cache_len + E``
    and ``T_rel = 2*T_total - 1``.  Trimmed C-contiguous copies are cached per source array
    (LRU, ``max_entries`` chunk geometries = ``max_entries*NL`` arrays; 1 geometry =
    ~20 MB of trim copies at steady M=207, plus a strong reference to the source arrays so
    the key cannot go stale).  Arrays are trimmed only when ``M / T_rel <= trim_ratio``
    (default 0.70 -> steady U24 0.618 is trimmed; single-use ramp chunks above 0.70 are
    left untouched because copying would cost more than the saved MatMul columns), or
    when ``force=True`` (parity tests / diagnostics).
    """

    def __init__(self, trim_ratio: float = 0.70, max_entries: int = 2):
        self.trim_ratio = float(trim_ratio)
        self.max_arrays = max(1, int(max_entries)) * NL
        # key -> (source_array_ref, trimmed_array).  The cache holds a strong reference to
        # the source array, so a source address can only be reused after eviction; the
        # ``ent[0] is arr`` identity check still guards against any stale key collision.
        self._cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        self.stats = {"trimmed": 0, "untrimmed": 0, "copies": 0, "hits": 0,
                      "already_trimmed": 0, "copy_bytes": 0}

    def resize(self, max_entries: int) -> None:
        self.max_arrays = max(1, int(max_entries)) * NL
        while len(self._cache) > self.max_arrays:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        self._cache.clear()

    def cache_bytes(self) -> int:
        return int(sum(v[1].nbytes for v in self._cache.values()))

    def trim_array(self, arr: np.ndarray, T_total: int, E: int, force: bool = False) -> np.ndarray:
        """Return ``arr[..., :M]`` (cached contiguous copy) or ``arr`` unchanged when not trimmed."""
        T_total = int(T_total)
        E = int(E)
        if E < 1 or T_total < E:
            raise ValueError(f"invalid chunk geometry T_total={T_total}, E={E}")
        T_rel = 2 * T_total - 1
        M = needed_relpos_cols(T_total, E)
        if not isinstance(arr, np.ndarray) or arr.ndim != 4:
            raise ValueError(f"linear_pos array must be 4-D [1,8,128,T], got {type(arr)} {getattr(arr, 'shape', None)}")
        last = int(arr.shape[-1])
        if last == M and M < T_rel:
            self.stats["already_trimmed"] += 1
            return arr
        if last != T_rel:
            raise ValueError(f"linear_pos last dim {last} matches neither full T_rel={T_rel} nor trimmed M={M}")
        if M >= T_rel:
            self.stats["untrimmed"] += 1
            return arr
        if not force and (M / T_rel) > self.trim_ratio:
            self.stats["untrimmed"] += 1
            return arr
        key = (int(arr.ctypes.data), T_rel, M)
        ent = self._cache.get(key)
        if ent is not None and ent[0] is arr:
            self._cache.move_to_end(key)
            self.stats["hits"] += 1
            return ent[1]
        out = np.ascontiguousarray(arr[..., :M])
        if out.shape != (1, 8, 128, M) or out.dtype != np.float32:
            raise ValueError(f"unexpected trimmed layout {out.shape} {out.dtype}")
        if ent is not None:
            del self._cache[key]   # stale entry at the same address: replace and refresh LRU order
        self._cache[key] = (arr, out)
        self.stats["copies"] += 1
        self.stats["copy_bytes"] += int(out.nbytes)
        self.stats["trimmed"] += 1
        while len(self._cache) > self.max_arrays:
            self._cache.popitem(last=False)
        return out

    def trim_list(self, arrs: Sequence[np.ndarray], T_total: int, E: int, force: bool = False) -> list:
        return [self.trim_array(a, T_total, E, force=force) for a in arrs]


def build_patched_model(encoder_path: Union[str, Path, None] = None, *,
                        lookahead_q: int = 16, verbose: bool = False, check: bool = True,
                        graph_opts=DEFAULT_GRAPH_OPTS):
    """Apply the verified combined surgery in memory; return an ONNX ``ModelProto``.

    ``lookahead_q`` (Q) sets ``conv_state_next_k = Slice(conv_in_k, [Q : Q+4])``
    = depthwise-conv cache carried from the end of the core frames.  The ORT
    session built from these bytes must be driven with ``core_q == lookahead_q``
    (:class:`StatefulParakeetEncoder` checks the tag set by
    :func:`build_encoder_session`).

    ``graph_opts`` selects the bit-exact graph-level optimizations (default
    :data:`DEFAULT_GRAPH_OPTS` = ``("linpos_cache", "linpos_pt", "dw_exact",
    "nomask", "pre_nomask")``); pass ``None`` / ``False`` / ``()`` for the plain
    77-input / 74-output graph.  With ``linpos_cache`` the graph has 101 inputs
    (24 extra ``linear_pos_k``: ``[1, 8, 128, T_rel]`` with ``linpos_pt`` or
    ``[1, T_rel, 1024]`` without it) and needs a :class:`LinPosCache` (created
    automatically by :func:`build_encoder_session` with the matching layout).
    """
    m, _extras = _build_patched_model_ex(encoder_path, lookahead_q=lookahead_q, verbose=verbose, check=check,
                                         graph_opts=graph_opts)
    return m


def _build_patched_model_ex(encoder_path: Union[str, Path, None] = None, *,
                            lookahead_q: int = 16, verbose: bool = False, check: bool = True,
                            graph_opts=DEFAULT_GRAPH_OPTS):
    """Internal: build the patched model and return ``(model, extras)``.

    ``extras`` carries ``graph_opts`` (canonical tuple), ``lookahead_q`` and (when
    ``linpos_cache`` is active) ``linpos_params = (pos_buffer, params)`` extracted
    before the projection chains are pruned.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    src = Path(encoder_path) if encoder_path is not None else resolve_model_paths().encoder
    lookahead_q = int(lookahead_q)
    if lookahead_q < 1:
        raise ValueError("lookahead_q must be >= 1")
    opts = _normalize_graph_opts(graph_opts)
    t0 = time.time()
    m = onnx.load(str(src), load_external_data=False)
    g = m.graph
    if verbose:
        print(f"[build] loaded {src.name}: {len(g.node)} nodes, {len(g.input)} in, {len(g.output)} out "
              f"in {time.time() - t0:.1f}s", flush=True)
    assert [i.name for i in g.input] == ["audio_signal", "length"], [i.name for i in g.input]
    assert [o.name for o in g.output] == ["outputs", "encoded_lengths"], [o.name for o in g.output]

    # ===== PHASE 1: convsub cache + subsampling slice =====
    g.input.append(helper.make_tensor_value_info("sub_start", TensorProto.INT64, [1]))
    for k in range(NL):
        g.input.append(helper.make_tensor_value_info(f"conv_state_{k}", TensorProto.FLOAT, [1, 1024, 4]))

    _init_i64(g, "convsub/slice_ends", [INT64_MAX])
    _init_i64(g, "convsub/slice_axes", [1])
    _init_i64(g, "convsub/slice_steps", [1])

    raw_pre = "/pre_encode/out/Add_output_0"
    raw_prod = [n.name for n in g.node if raw_pre in n.output]
    assert len(raw_prod) == 1, raw_prod
    consumers = [n.name for n in g.node for x in n.input if x == raw_pre]
    assert "/Shape" in consumers, consumers
    slice_node = helper.make_node(
        "Slice", [raw_pre, "sub_start", "convsub/slice_ends", "convsub/slice_axes", "convsub/slice_steps"],
        ["convsub/pre_encode_out"], name="convsub/pre_encode_slice")
    inserts_after = {raw_prod[0]: [slice_node]}
    rewired = 0
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == raw_pre:
                n.input[i] = "convsub/pre_encode_out"
                rewired += 1
    assert rewired == len(consumers) and rewired == 3, (rewired, consumers)
    assert list(g.node[_find_node(g, "/Shape")].input) == ["convsub/pre_encode_out"]

    # encoded_lengths = raw_encoded_lengths - sub_start
    el_prod = [n for n in g.node if "encoded_lengths" in n.output]
    assert len(el_prod) == 1, el_prod
    eln = el_prod[0]
    eln.output[list(eln.output).index("encoded_lengths")] = "convsub/encoded_lengths_raw"
    g.node.append(helper.make_node("Sub", ["convsub/encoded_lengths_raw", "sub_start"], ["encoded_lengths"],
                                   name="convsub/encoded_lengths_sub"))

    # per-layer depthwise-conv left cache; state = conv_in[Q : Q+4] (core end)
    _init_i64(g, "convsub/state_starts", [lookahead_q])
    _init_i64(g, "convsub/state_ends", [lookahead_q + 4])
    _init_i64(g, "convsub/state_axes", [2])
    _init_i64(g, "convsub/state_steps", [1])
    g.initializer.append(numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 4], dtype=np.int64), "convsub/rightpad"))
    inserts_before: dict[str, list] = {}
    by_name = {n.name: n for n in g.node}
    for k in range(NL):
        where_out = f"/layers.{k}/conv/Where_output_0"
        pad_name = f"/layers.{k}/conv/depthwise_conv/Pad"
        pad = by_name[pad_name]
        assert pad.op_type == "Pad" and pad.input[0] == where_out, (k, pad.op_type, list(pad.input))
        inserts_before.setdefault(pad_name, []).append(helper.make_node(
            "Concat", [f"conv_state_{k}", where_out], [f"convsub/conv_in_{k}"],
            name=f"convsub/concat_cache_{k}", axis=2))
        pad.input[0] = f"convsub/conv_in_{k}"
        pad.input[1] = "convsub/rightpad"
        if len(pad.input) < 3:
            pad.input.append("")
        else:
            pad.input[2] = ""
        if not any(a.name == "mode" for a in pad.attribute):
            pad.attribute.append(helper.make_attribute("mode", "constant"))
        g.node.append(helper.make_node(
            "Slice", [f"convsub/conv_in_{k}", "convsub/state_starts", "convsub/state_ends",
                      "convsub/state_axes", "convsub/state_steps"],
            [f"conv_state_next_{k}"], name=f"convsub/state_slice_{k}"))
        g.output.append(helper.make_tensor_value_info(f"conv_state_next_{k}", TensorProto.FLOAT, [1, 1024, 4]))
    new_order = []
    for n in g.node:
        new_order.extend(inserts_before.get(n.name, []))
        new_order.append(n)
        new_order.extend(inserts_after.get(n.name, []))
    del g.node[:]
    g.node.extend(new_order)
    if verbose:
        print(f"[build] convsub patched: {NL} layers (lookahead_q={lookahead_q})", flush=True)

    # ===== PHASE 2: all-24-layer KV cache =====
    g.input.append(helper.make_tensor_value_info("attn_mask", TensorProto.BOOL, ["B", 1, "T_new", "T_total"]))
    g.input.append(helper.make_tensor_value_info("cache_len", TensorProto.INT64, []))
    for k in range(NL):
        g.input.append(helper.make_tensor_value_info(f"past_key_{k}", TensorProto.FLOAT, ["B", 8, 128, "T_past"]))
        g.input.append(helper.make_tensor_value_info(f"past_value_{k}", TensorProto.FLOAT, ["B", 8, "T_past", 128]))

    # T_total = T_new + cache_len, /Gather_output_0 == T_new == Q (post-slice)
    i_gather = _find_node(g, "/Gather")
    assert list(g.node[i_gather].input) == ["/Shape_output_0", "/Constant_output_0"], list(g.node[i_gather].input)
    g.node.insert(i_gather + 1, helper.make_node("Add", ["/Gather_output_0", "cache_len"], ["kvcache/T_total"],
                                                 name="kvcache/Add_total_len"))
    i_sub = _find_node(g, "/pos_enc/Sub")
    assert list(g.node[i_sub].input) == ["/pos_enc/Constant_output_0", "/Gather_output_0"], list(g.node[i_sub].input)
    g.node[i_sub].input[1] = "kvcache/T_total"
    i_add = _find_node(g, "/pos_enc/Add")
    assert list(g.node[i_add].input) == ["/pos_enc/Constant_1_output_0", "/Gather_output_0"], list(g.node[i_add].input)
    g.node[i_add].input[1] = "kvcache/T_total"

    stats = {"layers": 0, "casts": 0, "concat_key": 0, "concat_value": 0, "matmul1": 0, "matmul2": 0}
    for k in range(NL):
        p = f"/layers.{k}/self_attn/"
        for nm in ("Cast_1", "Cast_2"):
            n = g.node[_find_node(g, p + nm)]
            assert list(n.input) == ["/layers.0/self_attn/Unsqueeze_35_output_0"], (k, nm, list(n.input))
            n.input[0] = "attn_mask"
            stats["casts"] += 1
        i_mm1 = _find_node(g, p + "MatMul_1")
        n_mm1 = g.node[i_mm1]
        assert list(n_mm1.input) == [p + "Transpose_1_output_0", p + "Transpose_5_output_0"], (k, list(n_mm1.input))
        assert list(n_mm1.output) == [p + "MatMul_1_output_0"]
        k_in, v_in, k_out, v_out = f"past_key_{k}", f"past_value_{k}", f"present_key_{k}", f"present_value_{k}"
        g.node.insert(i_mm1, helper.make_node("Concat", [k_in, p + "Transpose_5_output_0"], [k_out],
                                              name=f"kvcache/Concat_key_{k}", axis=3))
        stats["concat_key"] += 1
        g.node.insert(i_mm1 + 1, helper.make_node("Concat", [v_in, p + "Transpose_output_0"], [v_out],
                                                  name=f"kvcache/Concat_value_{k}", axis=2))
        stats["concat_value"] += 1
        i_mm1 = _find_node(g, p + "MatMul_1")
        assert list(g.node[i_mm1].input) == [p + "Transpose_1_output_0", p + "Transpose_5_output_0"]
        g.node[i_mm1].input[1] = k_out
        stats["matmul1"] += 1
        i_mm2 = _find_node(g, p + "MatMul_2")
        n_mm2 = g.node[i_mm2]
        assert list(n_mm2.input) == [p + "Where_1_output_0", p + "Transpose_output_0"], (k, list(n_mm2.input))
        n_mm2.input[1] = v_out
        stats["matmul2"] += 1
        stats["layers"] += 1
    for k in range(NL):
        g.output.append(helper.make_tensor_value_info(f"present_key_{k}", TensorProto.FLOAT, ["B", 8, 128, "T_total"]))
        g.output.append(helper.make_tensor_value_info(f"present_value_{k}", TensorProto.FLOAT, ["B", 8, "T_total", 128]))

    # structural verification (same invariants as the verified build)
    assert len(g.input) == 77, len(g.input)
    assert len(g.output) == 74, len(g.output)
    assert stats == {"layers": 24, "casts": 48, "concat_key": 24, "concat_value": 24, "matmul1": 24, "matmul2": 24}, stats
    from collections import Counter
    cons = Counter(i for n in g.node for i in n.input if i)
    assert cons["attn_mask"] == 48, cons["attn_mask"]
    assert cons["/layers.0/self_attn/Unsqueeze_35_output_0"] == 0
    assert cons["convsub/pre_encode_out"] == 3, cons["convsub/pre_encode_out"]
    assert cons[raw_pre] == 1, cons[raw_pre]
    assert cons["kvcache/T_total"] == 2, cons["kvcache/T_total"]
    out_names = {o.name for o in g.output}
    in_names = {i.name for i in g.input}
    for k in range(NL):
        assert cons[f"present_key_{k}"] == 1 and cons[f"present_value_{k}"] == 1
        assert cons[f"past_key_{k}"] == 1 and cons[f"past_value_{k}"] == 1
        assert cons[f"conv_state_{k}"] == 1 and cons[f"conv_state_next_{k}"] == 0
        assert f"conv_state_next_{k}" in out_names and f"conv_state_{k}" in in_names
        assert f"present_key_{k}" in out_names and f"present_value_{k}" in out_names
        assert cons[f"convsub/conv_in_{k}"] == 2
    if verbose:
        print(f"[build] structural checks passed: inputs={len(g.input)} outputs={len(g.output)} stats={stats}", flush=True)

    extras = {"graph_opts": opts, "linpos_params": None, "lookahead_q": lookahead_q}
    if opts:
        # Application order is fixed (independent of the order in graph_opts):
        #   linpos_cache -> linpos_pt layout (inside _apply_linpos_cache) -> dw_exact -> conv_halo ->
        #   pre_nomask; nomask only touches self-attention mask nodes, pre_nomask only /pre_encode/conv mask Muls.
        if "linpos_cache" in opts:
            extras["linpos_params"] = _extract_linpos_params(m)
        if "nomask" in opts:
            _apply_nomask(m)
        if "dw_exact" in opts:
            _apply_dw_exact(m)
        if "conv_halo" in opts:
            _apply_conv_halo(m)
        if "linpos_cache" in opts:
            _apply_linpos_cache(m, pretranspose=("linpos_pt" in opts))
        if "pre_nomask" in opts:
            _apply_pre_nomask(m)
        _prune_dead(m)
        g = m.graph
        exp_in = (77 + (NL if "linpos_cache" in opts else 0)
                  + (1 if "conv_halo" in opts else 0))
        assert len(g.input) == exp_in, (len(g.input), exp_in)
        assert len(g.output) == 74, len(g.output)
        if verbose:
            print(f"[build] graph_opts={opts}: inputs={len(g.input)} outputs={len(g.output)} nodes={len(g.node)}",
                  flush=True)
    if check:
        t1 = time.time()
        onnx.checker.check_model(m)
        if verbose:
            print(f"[build] onnx.checker OK in {time.time() - t1:.1f}s", flush=True)
    return m, extras


def _cache_file(cache_dir: Union[str, Path], lookahead_q: int, src: Path, graph_opts: Sequence[str] = ()) -> Path:
    st = src.stat()
    tag = ("g" + hashlib.sha1("+".join(graph_opts).encode("utf-8")).hexdigest()[:10]) if graph_opts else "base"
    return Path(cache_dir) / f"stateful_encoder_la{int(lookahead_q)}_{tag}_src{st.st_size}_{st.st_mtime_ns}.onnx"


def _save_linpos_params(path: Union[str, Path], buf: np.ndarray, params: Sequence[dict]) -> None:
    d = {"pos_buffer": np.asarray(buf), "n_layers": np.array(len(params), dtype=np.int64)}
    for k, pr in enumerate(params):
        d[f"W_{k}"] = np.asarray(pr["W"])
        d[f"wzp_{k}"] = np.asarray(pr["wzp"])
        d[f"wscale_{k}"] = np.asarray(pr["wscale"])
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
    np.savez(str(tmp), **d)
    os.replace(tmp, path)


def _load_linpos_params(path: Union[str, Path]):
    with np.load(str(path), allow_pickle=False) as z:
        buf = np.ascontiguousarray(z["pos_buffer"])
        n = int(z["n_layers"])
        params = [{"W": np.ascontiguousarray(z[f"W_{k}"]), "wzp": np.ascontiguousarray(z[f"wzp_{k}"]),
                   "wscale": np.ascontiguousarray(z[f"wscale_{k}"])} for k in range(n)]
    return buf, params


def _extract_linpos_params_from_file(src: Path):
    import onnx

    m = onnx.load(str(src), load_external_data=False)
    try:
        return _extract_linpos_params(m)
    finally:
        del m
        gc.collect()


def _build_patched_encoder_bundle(encoder_path: Union[str, Path, None] = None, *,
                                  lookahead_q: int = 16, cache_dir: Union[str, Path, None] = None,
                                  verbose: bool = False, check: bool = True,
                                  graph_opts=DEFAULT_GRAPH_OPTS, direct_path: bool = False):
    """Build/load the patched encoder and return ``(bytes_or_cache_path, extras)``.

    ``direct_path`` affects only an already-valid cache hit: return its path
    instead of reading the ONNX into a second ~586 MB byte string.  Cache misses
    still build, check and cache the exact same in-memory serialized bytes.
    """
    paths = resolve_model_paths()
    src = Path(encoder_path) if encoder_path is not None else paths.encoder
    if not src.exists():
        raise FileNotFoundError(f"encoder model not found: {src}")
    opts = _normalize_graph_opts(graph_opts)
    lookahead_q = int(lookahead_q)
    cpath = None
    ppath = None
    if cache_dir is not None:
        cpath = _cache_file(cache_dir, lookahead_q, src, opts)
        ppath = cpath.with_suffix(".linpos.npz")
        if cpath.exists() and cpath.stat().st_size > 10_000_000:
            model = cpath if direct_path else cpath.read_bytes()
            extras = {"graph_opts": opts, "linpos_params": None, "lookahead_q": lookahead_q}
            if "linpos_cache" in opts:
                if ppath.exists() and ppath.stat().st_size > 1_000_000:
                    extras["linpos_params"] = _load_linpos_params(ppath)
                else:
                    extras["linpos_params"] = _extract_linpos_params_from_file(src)
            if verbose:
                print(f"[build] using cached patched encoder {cpath} ({cpath.stat().st_size / 1e6:.1f} MB, "
                      f"graph_opts={opts})", flush=True)
            return model, extras
    t0 = time.time()
    # NOTE: check the serialized bytes *after* releasing the ModelProto: checking the proto makes onnx
    # serialize a second ~590 MB copy internally, which pushed startup peak working set to ~2.75 GB.
    m, extras = _build_patched_model_ex(src, lookahead_q=lookahead_q, verbose=verbose, check=False, graph_opts=opts)
    b = m.SerializeToString()
    del m
    gc.collect()
    if verbose:
        print(f"[build] serialized {len(b) / 1e6:.1f} MB in-memory bytes, total {time.time() - t0:.1f}s", flush=True)
    if check:
        import onnx

        t1 = time.time()
        onnx.checker.check_model(b)
        if verbose:
            print(f"[build] onnx.checker OK in {time.time() - t1:.1f}s", flush=True)
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_name(cpath.name + f".tmp{os.getpid()}")
        tmp.write_bytes(b)
        os.replace(tmp, cpath)
        if extras.get("linpos_params") is not None:
            try:
                _save_linpos_params(ppath, *extras["linpos_params"])
            except Exception as e:  # noqa: BLE001 - companion cache is an optimization only
                if verbose:
                    print(f"[build] warning: could not cache linpos params: {e}", flush=True)
        if verbose:
            print(f"[build] cached patched encoder -> {cpath}", flush=True)
    return b, extras


def build_patched_encoder_bytes(encoder_path: Union[str, Path, None] = None, *,
                                lookahead_q: int = 16, cache_dir: Union[str, Path, None] = None,
                                verbose: bool = False, check: bool = True,
                                graph_opts=DEFAULT_GRAPH_OPTS) -> bytes:
    """Build the patched encoder in memory and return serialized ONNX bytes.

    Disk-safe by default: the ~590-650 MB byte string lives only in RAM and is
    deleted by the caller after ORT session creation.  If ``cache_dir`` is
    given, the bytes are cached there (atomically, keyed by lookahead_q, source
    stat and ``graph_opts``) and reused on later calls; for ``linpos_cache`` a
    companion ``*.linpos.npz`` (66 MB: pos buffer + 24 projection matrices) is
    cached alongside so a cache hit does not need to rebuild the model.

    ``graph_opts`` defaults to :data:`DEFAULT_GRAPH_OPTS`; pass ``None`` /
    ``False`` / ``()`` for the plain reference graph.  NOTE: bytes built with
    ``linpos_cache`` need a :class:`LinPosCache`; use :func:`build_encoder_session`
    (which creates and attaches one) rather than :func:`create_ort_session`
    directly on these bytes.
    """
    b, _extras = _build_patched_encoder_bundle(encoder_path, lookahead_q=lookahead_q, cache_dir=cache_dir,
                                               verbose=verbose, check=check, graph_opts=graph_opts)
    return b


def create_ort_session(model: Union[bytes, str, Path], *, threads: int = 2, arena: bool = True):
    """Create a CPU ORT session; ``model`` may be ONNX bytes or a file path."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = bool(arena)
    so.enable_mem_pattern = bool(arena)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # ERROR only: the patched graph emits benign tail-chunk warnings (conv_state_next
    # shape {1,1024,0} on the final partial chunk, and ORT buffer-reuse shape notices
    # for the raw-vs-sliced subsampling output). Outputs are verified bit-exact; keep
    # errors visible but stop the console from flooding with non-fatal warnings.
    so.log_severity_level = 3
    return ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])


def build_encoder_session(encoder_path: Union[str, Path, None] = None, *, lookahead_q: int = 16,
                          threads: int = 2, arena: bool = True,
                          cache_dir: Union[str, Path, None] = None, verbose: bool = False,
                          check: bool = True, graph_opts=DEFAULT_GRAPH_OPTS):
    """Build the patched encoder and return the ORT session.

    With ``cache_dir``, an existing patched ONNX cache is passed directly to
    ORT by path, avoiding the legacy ``read_bytes()`` copy.  A cache miss (and
    every call without ``cache_dir``) retains the in-memory serialized-bytes
    path exactly, including cache creation for subsequent runs.

    The returned session carries ``_frost_core_q = lookahead_q`` so
    :class:`StatefulParakeetEncoder` refuses a mismatched ``core_q``,
    ``_frost_graph_opts`` (canonical tuple of active graph options), and (when
    ``linpos_cache`` is active) ``_frost_linpos_cache`` — a :class:`LinPosCache`
    whose small prefix ORT session is built here from the extracted pos buffer
    and 24 linear_pos weights.  The cache starts empty (lazy per-T_total
    compute: ~33 ms once at T=168, 8-16 ms at T=40; first use is attributed to
    the chunk's ``enc_s``) and pins the U24 ramp/steady values
    ``{40, 56, ..., 168}`` plus a 2-entry LRU for tail values (~183-240 MB).

    ``graph_opts`` defaults to :data:`DEFAULT_GRAPH_OPTS`; pass ``None`` /
    ``False`` / ``()`` for the unoptimized 77-input reference graph (for
    masked / sliding / unbounded-cache configurations, or for A/B reference).
    An explicit RuntimeError is raised if the linear_pos prefix session cannot
    be built (no silent fallback to the reference graph).

    One encoder session at a time is recommended on 8 GB machines.
    """
    opts = _normalize_graph_opts(graph_opts)
    model, extras = _build_patched_encoder_bundle(encoder_path, lookahead_q=lookahead_q, cache_dir=cache_dir,
                                                  verbose=verbose, check=check, graph_opts=opts, direct_path=True)
    sess = create_ort_session(str(model) if isinstance(model, Path) else model, threads=threads, arena=arena)
    del model
    gc.collect()
    cache = None
    if extras.get("linpos_params") is not None:
        buf, params = extras["linpos_params"]
        extras["linpos_params"] = None
        try:
            t0 = time.perf_counter()
            try:
                pm = _build_linpos_prefix_model(buf, params, pretranspose=("linpos_pt" in opts))
                prefix_bytes = pm.SerializeToString()
                del pm
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"failed to build the linear_pos prefix model (graph_opts={opts}): {e}") from e
            finally:
                del buf, params
                gc.collect()
            try:
                cache = LinPosCache(prefix_bytes, threads=threads, pin_base=int(lookahead_q) + 24,
                                    pin_mod=int(lookahead_q), pretranspose=("linpos_pt" in opts))
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"failed to create the linear_pos prefix ORT session (graph_opts={opts}): {e}") from e
            finally:
                del prefix_bytes
                gc.collect()
            if verbose:
                print(f"[build] linpos prefix session ready in {time.perf_counter() - t0:.2f}s "
                      f"(pinned T_total = {lookahead_q + 24} + k*{lookahead_q}, tail LRU {cache.max_tail_entries})", flush=True)
        except Exception:
            # do not leak the main session reference when prefix build fails
            del sess
            gc.collect()
            raise
    try:
        sess._frost_core_q = int(lookahead_q)  # tag: conv_state_next slice is built for this Q
        sess._frost_graph_opts = tuple(opts)
        sess._frost_linpos_cache = cache
    except Exception:  # noqa: BLE001 - tagging is best effort only
        pass
    return sess


def make_attn_mask(T_new: int, cache_len: int, left_cache: Optional[int] = DEFAULT_LEFT_WINDOW,
                   mode: str = "chunk_full") -> np.ndarray:
    """Attention mask ``[1, 1, T_new, T_total]`` bool, True = masked.

    Global (relative) key positions ``0..T_total-1``; query positions
    ``q = cache_len + i`` where ``cache_len`` is the number of KV frames passed
    as past (bounded by the runner's cache window).  ``chunk_full``: every
    query sees all current-chunk keys plus cached keys ``k >= cache_len -
    left_cache`` (``None``/``-1`` = everything).  ``sliding``: per-query causal
    window ``q - L <= k <= q``.
    """
    T_total = cache_len + T_new
    k = np.arange(T_total, dtype=np.int64)[None, :]
    if mode == "chunk_full":
        if left_cache is None or left_cache < 0:
            allow = np.ones((T_new, T_total), dtype=bool)
        else:
            allow = np.broadcast_to(k >= (cache_len - left_cache), (T_new, T_total))
    elif mode == "sliding":
        q = (cache_len + np.arange(T_new, dtype=np.int64))[:, None]
        allow = k <= q
        if left_cache is not None and left_cache >= 0:
            allow = allow & (k >= q - left_cache)
    else:
        raise ValueError(f"unknown mask mode {mode}")
    return (~allow)[None, None, :, :].astype(np.bool_)


def single_shot_encode(encoder_session, mel_norm: np.ndarray) -> np.ndarray:
    """One graph call over the whole utterance -> encoder frames ``[T_new, 1024]``.

    Uses ``cache_len=0``, empty KV past, zero conv states, ``sub_start=0`` and
    an all-False mask; on the patched graph this is bit-exact with the original
    ``encoder.int8.onnx`` (verified: max_abs 0.0).
    """
    in_names = [i.name for i in encoder_session.get_inputs()]
    out_names = [o.name for o in encoder_session.get_outputs()]
    use_linpos = "linear_pos_0" in in_names
    has_halo = "halo_scale" in in_names
    expected_in = 77 + (NL if use_linpos else 0) + (1 if has_halo else 0)
    if len(in_names) != expected_in or len(out_names) != 74:
        raise ValueError(f"encoder_session is not the patched combined graph "
                         f"(expected {expected_in} in / 74 out, got {len(in_names)} / {len(out_names)})")
    gopts = tuple(getattr(encoder_session, "_frost_graph_opts", ()) or ())
    pre_nomask = "pre_nomask" in gopts
    use_linpos_pt = bool(use_linpos and "linpos_pt" in gopts)
    if use_linpos:
        lp_info = next(i for i in encoder_session.get_inputs() if i.name == "linear_pos_0")
        if len(lp_info.shape) == 4:
            use_linpos_pt = True   # graph input layout [1, 8, 128, T_rel] is authoritative
        elif use_linpos_pt:
            raise RuntimeError("encoder_session is tagged linpos_pt but its linear_pos_0 input is not 4-D [1,8,128,T_rel]")
    mel = np.ascontiguousarray(mel_norm, dtype=np.float32)
    if mel.ndim != 2 or mel.shape[0] != N_MELS:
        raise ValueError(f"mel_norm must be [128, T], got {mel.shape}")
    T_mel = int(mel.shape[1])
    audio = np.ascontiguousarray(mel[None].astype(np.float32))
    length_val = [T_mel]
    if pre_nomask and int(audio.shape[2]) != int(length_val[0]):
        # pre_nomask removes the pre_encode padding masks: exact only when length == audio_signal width
        raise RuntimeError(f"pre_nomask graph requires length == audio width (got length={length_val[0]}, "
                           f"audio width={audio.shape[2]})")
    T_new = (T_mel + SUBSAMPLE - 1) // SUBSAMPLE
    feeds = {
        "audio_signal": audio,
        "length": np.array(length_val, dtype=np.int64),
        "sub_start": np.array([0], dtype=np.int64),
        "attn_mask": np.zeros((1, 1, T_new, T_new), dtype=np.bool_),
        "cache_len": np.array(0, dtype=np.int64),
    }
    if has_halo:
        # whole-file single-shot = the true utterance end: zero pad (original offline-encoder semantics)
        feeds["halo_scale"] = np.array(0.0, dtype=np.float32)
    for k in range(NL):
        feeds[f"conv_state_{k}"] = np.zeros((1, ENC_DIM, 4), dtype=np.float32)
        feeds[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        feeds[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
    if use_linpos:
        cache = getattr(encoder_session, "_frost_linpos_cache", None)
        if cache is None:
            raise RuntimeError(
                "encoder_session was built with the linear_pos cache graph option but carries no LinPosCache; "
                "build the session with build_encoder_session(...) (which attaches _frost_linpos_cache) or "
                "rebuild with graph_opts=None for the 77-input reference graph")
        lpo = cache.get(T_new)   # T_total = T_new (cache_len = 0)
        T_rel = 2 * T_new - 1
        want = (1, 8, 128, T_rel) if use_linpos_pt else (1, T_rel, 1024)
        for k in range(NL):
            arr = lpo[k]
            if tuple(arr.shape) != want:
                raise RuntimeError(
                    f"linear_pos cache layout mismatch at layer {k}: got {arr.shape}, expected {want} "
                    f"(T_total={T_new}; linpos_pt={use_linpos_pt}). Build the session/LinPosCache with matching "
                    f"graph_opts (linpos_pt pre-transposed layout [1,8,128,T_rel] vs plain [1,T_rel,1024]).")
            feeds[f"linear_pos_{k}"] = arr
    outs = encoder_session.run(None, feeds)
    d = dict(zip(out_names, outs))
    out = d["outputs"]
    assert out.shape == (1, ENC_DIM, T_new), (out.shape, T_new)
    assert int(d["encoded_lengths"][0]) == T_new, (d["encoded_lengths"], T_new)
    return np.ascontiguousarray(out[0].T)  # [T_new, 1024] float32


# ===========================================================================
# Greedy TDT decoder (batch + incremental with carried predictor state)
# ===========================================================================
class TDTDecoder:
    """Persistent ORT decoder + joiner sessions and the greedy TDT rule."""

    VOCAB = VOCAB
    BLANK = BLANK_ID
    N_DUR = N_DUR
    MAX_TOK = MAX_TOKENS_PER_FRAME

    def __init__(self, model_dir: Union[str, Path, None] = None, *, threads: int = 2,
                 decoder: Union[str, Path, None] = None, joiner: Union[str, Path, None] = None,
                 tokens: Union[str, Path, None] = None):
        import onnxruntime as ort

        p = resolve_model_paths(model_dir, decoder=decoder, joiner=joiner, tokens=tokens)
        for f in (p.decoder, p.joiner, p.tokens):
            if not f.exists():
                raise FileNotFoundError(f"TDT model file not found: {f}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.log_severity_level = 3  # ERROR only (same rationale as create_ort_session)
        self.dec = ort.InferenceSession(str(p.decoder), sess_options=so, providers=["CPUExecutionProvider"])
        self.joi = ort.InferenceSession(str(p.joiner), sess_options=so, providers=["CPUExecutionProvider"])
        self.dec_names = [i.name for i in self.dec.get_inputs()]
        self.joi_names = [i.name for i in self.joi.get_inputs()]
        self.tokens = [ln.split()[0] for ln in Path(p.tokens).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(self.tokens) < VOCAB:
            raise ValueError(f"tokens.txt has {len(self.tokens)} entries, expected {VOCAB}")

    def run_dec(self, token: int, states):
        feeds = {self.dec_names[0]: np.array([[token]], dtype=np.int32),
                 self.dec_names[1]: np.array([1], dtype=np.int32)}
        for nm, st in zip(self.dec_names[2:], states):
            feeds[nm] = st
        outs = self.dec.run(None, feeds)
        return outs[0], [outs[2], outs[3]]

    def join(self, enc_frame: np.ndarray, dec_out: np.ndarray) -> np.ndarray:
        logits = self.joi.run(None, {self.joi_names[0]: enc_frame, self.joi_names[1]: dec_out})[0]
        return logits.ravel()

    @staticmethod
    def pieces_to_text(pieces: Sequence[str]) -> str:
        return "".join(pieces).replace("\u2581", " ").strip()


class IncrementalTDT:
    """Greedy TDT fed encoder frames in arrival chunks.

    Carries predictor ``dec_out`` + LSTM ``(h, c)`` states, the token-run
    counter ``tf`` and ``next_frame`` across chunks; tokens are append-only.
    ``feed(frames)`` returns the newly emitted token records, each with:
    ``index`` (0-based token index), ``frame`` (global encoder frame),
    ``token`` (vocab id), ``piece`` (raw sentencepiece piece, '▁' = space),
    ``t_s`` (audio end time of the frame = ``(frame + 1) * 0.08``).

    Optional read-only join statistics (default off, bit-identical decode):
    when ``collect_join_stats=True``, :meth:`feed` additionally records
    :attr:`last_join_stats` from the *already computed* joiner logits without
    any extra ORT call or change to token selection:
    ``p_blank_mean`` (mean softmax P(blank) over the 1025-way vocab head across
    all joins in the feed), ``token_logprob_mean`` (mean log softmax probability
    of emitted tokens; ``None`` when no token was emitted), ``token_logprob_min``
    and ``n_tokens``.  Default ``False`` keeps :attr:`last_join_stats` ``None``
    and the decode path exactly as before (see ``tests/test_feature_dump.py``).
    """

    def __init__(self, tdt: TDTDecoder, *, collect_join_stats: bool = False):
        self.decoder = tdt          # original TDTDecoder (kept for the whole-file fallback's batch_tdt)
        self._run_dec = tdt.run_dec
        self._join = tdt.join
        self._tokens = tdt.tokens
        self.collect_join_stats = bool(collect_join_stats)
        self.reset()

    def reset(self) -> None:
        self.states = [np.zeros((2, 1, 640), dtype=np.float32),
                       np.zeros((2, 1, 640), dtype=np.float32)]
        self.dec_out, self.states = self._run_dec(TDTDecoder.BLANK, self.states)
        self.tf = 0
        self.next_frame = 0
        self.n_frames = 0
        self.joins = 0
        self.pieces: list[str] = []
        self.trace: list[dict] = []
        self.last_feed_stats: Optional[dict] = None
        self.last_join_stats: Optional[dict] = None

    def snapshot_state(self) -> dict:
        """Capture lightweight incremental-TDT state for a wave-14 rewind rescue.

        ``dec_out`` and ``states`` arrays are treated as immutable-by-convention (``feed`` rebinds
        them on every non-blank emission), so the snapshot stores references, not copies.
        """
        return {
            "dec_out": self.dec_out, "states": list(self.states),
            "tf": int(self.tf), "next_frame": int(self.next_frame), "n_frames": int(self.n_frames),
            "joins": int(self.joins), "n_pieces": len(self.pieces), "n_trace": len(self.trace),
        }

    def restore_state(self, state: dict) -> None:
        """Roll back to a :meth:`snapshot_state` capture (truncates emitted pieces/trace)."""
        self.dec_out = state["dec_out"]
        self.states = list(state["states"])
        self.tf = int(state["tf"])
        self.next_frame = int(state["next_frame"])
        self.n_frames = int(state["n_frames"])
        self.joins = int(state["joins"])
        del self.pieces[int(state["n_pieces"]):]
        del self.trace[int(state["n_trace"]):]
        self.last_feed_stats = None
        self.last_join_stats = None

    def feed(self, frames: np.ndarray) -> list[dict]:
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        assert frames.ndim == 2 and frames.shape[1] == ENC_DIM, frames.shape
        start = self.n_frames
        self.n_frames += len(frames)
        assert self.next_frame >= start, (self.next_frame, start)
        emitted: list[dict] = []
        joins0 = self.joins
        next0 = self.next_frame
        blanks = 0
        collect = bool(self.collect_join_stats)
        pb_sum = 0.0
        pb_n = 0
        lp_sum = 0.0
        lp_min: Optional[float] = None
        lp_n = 0
        while self.next_frame < self.n_frames:
            t = self.next_frame
            enc_f = np.ascontiguousarray(frames[t - start].reshape(1, ENC_DIM, 1))
            logits = self._join(enc_f, self.dec_out)
            self.joins += 1
            if collect:
                # read-only statistics from the logits already computed for greedy decode;
                # no mutation of ``logits`` and no change to the argmax decisions below.
                lv = logits[:TDTDecoder.VOCAB]
                m = float(lv.max())
                lse = m + math.log(float(np.exp(lv - m).sum(dtype=np.float64)))
                pb_sum += math.exp(float(lv[TDTDecoder.BLANK]) - lse)
                pb_n += 1
            y = int(np.argmax(logits[:TDTDecoder.VOCAB]))
            skip = int(np.argmax(logits[TDTDecoder.VOCAB:TDTDecoder.VOCAB + TDTDecoder.N_DUR]))
            if y == TDTDecoder.BLANK:
                blanks += 1
            if y != TDTDecoder.BLANK:
                piece = self._tokens[y]
                idx = len(self.pieces)
                self.pieces.append(piece)
                rec = {"index": idx, "frame": t, "token": y, "piece": piece, "t_s": (t + 1) * FRAME_S}
                self.trace.append(rec)
                emitted.append(rec)
                if collect:
                    lp = float(lv[y]) - lse
                    lp_sum += lp
                    lp_n += 1
                    lp_min = lp if lp_min is None or lp < lp_min else lp_min
                self.dec_out, self.states = self._run_dec(y, self.states)
                self.tf += 1
            if skip > 0:
                self.tf = 0
            if self.tf >= TDTDecoder.MAX_TOK:
                self.tf = 0
                skip = 1
            if y == TDTDecoder.BLANK and skip == 0:
                self.tf = 0
                skip = 1
            self.next_frame = t + skip
        self.last_feed_stats = {"n_joins": self.joins - joins0, "n_blank_joins": blanks,
                                "frames_advanced": self.next_frame - next0}
        if collect:
            self.last_join_stats = {
                "n_joins": pb_n,
                "n_blank_joins": blanks,
                "p_blank_mean": (pb_sum / pb_n) if pb_n else None,
                "n_tokens": lp_n,
                "token_logprob_mean": (lp_sum / lp_n) if lp_n else None,
                "token_logprob_min": lp_min,
            }
        else:
            self.last_join_stats = None
        return emitted

    @property
    def raw(self) -> str:
        return "".join(self.pieces)

    @property
    def text(self) -> str:
        return self.raw.replace("\u2581", " ").strip()


def batch_tdt(tdt: TDTDecoder, enc_frames: np.ndarray, *, return_trace: bool = False):
    """Reference batch greedy TDT over stitched frames (same rule as IncrementalTDT).

    Returns ``(text, joins)`` or ``(text, joins, trace)`` when ``return_trace``.
    """
    enc = np.ascontiguousarray(enc_frames, dtype=np.float32)
    T = len(enc)
    states = [np.zeros((2, 1, 640), dtype=np.float32), np.zeros((2, 1, 640), dtype=np.float32)]
    dec_out, states = tdt.run_dec(TDTDecoder.BLANK, states)
    pieces: list[str] = []
    trace: list[dict] = []
    tf = 0
    t = 0
    joins = 0
    while t < T:
        enc_f = np.ascontiguousarray(enc[t].reshape(1, ENC_DIM, 1), dtype=np.float32)
        logits = tdt.join(enc_f, dec_out)
        joins += 1
        y = int(np.argmax(logits[:TDTDecoder.VOCAB]))
        skip = int(np.argmax(logits[TDTDecoder.VOCAB:TDTDecoder.VOCAB + TDTDecoder.N_DUR]))
        if y != TDTDecoder.BLANK:
            piece = tdt.tokens[y]
            trace.append({"index": len(pieces), "frame": t, "token": y, "piece": piece, "t_s": (t + 1) * FRAME_S})
            pieces.append(piece)
            dec_out, states = tdt.run_dec(y, states)
            tf += 1
        if skip > 0:
            tf = 0
        if tf >= TDTDecoder.MAX_TOK:
            tf = 0
            skip = 1
        if y == TDTDecoder.BLANK and skip == 0:
            tf = 0
            skip = 1
        t += skip
    text = "".join(pieces).replace("\u2581", " ").strip()
    if return_trace:
        return text, joins, trace
    return text, joins
# ===========================================================================
# Mel frontend (incremental + offline) and normalization
# ===========================================================================
_FB_CACHE = None


def get_mel_filterbank() -> np.ndarray:
    """128-bin Slaney/librosa mel filterbank (cached; same as the sweep harness)."""
    global _FB_CACHE
    if _FB_CACHE is None:
        from frost.frontend.sherpa_mel import librosa_fb

        _FB_CACHE = librosa_fb(N_MELS)
    return _FB_CACHE


class StreamingLogMel:
    """Incremental 128-mel raw log-mel matching ``sherpa_logmel(..., normalize="none")``.

    Feed arbitrary-sized float audio chunks with :meth:`process` (returns the
    raw log-mel columns ``[128, n_new]`` that just became complete), then call
    :meth:`flush` at end of utterance for the remaining 1-2 frames (which need
    the offline frontend's trailing centre zero padding).  Input is treated as
    float32 (then float64 internally), exactly like the offline frontend.
    """

    def __init__(self, fb: Optional[np.ndarray] = None, *, preemph: float = 0.97,
                 periodic: bool = False, log_guard: Optional[float] = None):
        from frost.frontend.sherpa_mel import LOG_GUARD, _hann512

        self._fb = get_mel_filterbank() if fb is None else np.asarray(fb)
        self._win = _hann512(periodic=periodic)
        self._preemph = float(preemph)
        self._log_guard = float(LOG_GUARD if log_guard is None else log_guard)
        self.reset()

    def reset(self) -> None:
        self._prev_raw: Optional[float] = None
        self._total = 0
        self._buf = np.zeros(0, dtype=np.float64)   # pre-emphasized samples from absolute _buf_start
        self._buf_start = 0
        self._next_frame = 0
        self._finished = False

    @property
    def total_samples(self) -> int:
        return self._total

    @property
    def frames_emitted(self) -> int:
        return self._next_frame

    def _gather(self, first: int, n: int, limit: int) -> np.ndarray:
        from frost.frontend.sherpa_mel import N_FFT

        starts = (np.arange(first, first + n, dtype=np.int64) * MEL_HOP - N_FFT // 2)[:, None]
        idx = starts + np.arange(N_FFT, dtype=np.int64)[None, :]
        valid = (idx >= 0) & (idx < limit)
        if self._buf.size == 0:
            return np.zeros((n, N_FFT), dtype=np.float64)
        lo = self._buf_start
        hi = self._buf_start + self._buf.size - 1
        local = np.clip(idx, lo, hi) - lo
        return np.where(valid, self._buf[local], 0.0)

    def _to_logmel(self, frames: np.ndarray) -> np.ndarray:
        from frost.frontend.sherpa_mel import N_FFT

        spec = np.fft.rfft(frames * self._win[None, :], n=N_FFT, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).T  # (257, n)
        mel = np.asarray(self._fb, dtype=np.float64) @ power
        logmel = np.log(mel + self._log_guard)
        return logmel.astype(np.float32)

    def _trim(self) -> None:
        from frost.frontend.sherpa_mel import N_FFT

        keep_from = max(self._buf_start, self._next_frame * MEL_HOP - N_FFT // 2)
        drop = keep_from - self._buf_start
        if drop > 0:
            if drop >= self._buf.size:
                self._buf = np.zeros(0, dtype=np.float64)
            else:
                self._buf = np.ascontiguousarray(self._buf[drop:])
            self._buf_start = keep_from

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Consume audio samples; return raw log-mel frames ``[128, n_new]``."""
        from frost.frontend.sherpa_mel import N_FFT

        if self._finished:
            raise RuntimeError("StreamingLogMel already flushed; call reset() for a new utterance")
        x32 = np.asarray(samples, dtype=np.float32).ravel()
        if x32.size == 0:
            return np.zeros((N_MELS, 0), dtype=np.float32)
        x = x32.astype(np.float64)
        y = x.copy()
        if self._preemph:
            if self._prev_raw is not None:
                y[0] -= self._preemph * self._prev_raw
            if x.size > 1:
                y[1:] -= self._preemph * x[:-1]
        self._prev_raw = float(x[-1])
        self._total += int(x.size)
        self._buf = np.concatenate([self._buf, y]) if self._buf.size else y
        # frame i is complete (no future samples needed) iff i*HOP + N_FFT//2 <= total
        ready_upto = (self._total - N_FFT // 2) // MEL_HOP + 1 if self._total >= N_FFT // 2 else 0
        n_new = ready_upto - self._next_frame
        if n_new <= 0:
            self._trim()
            return np.zeros((N_MELS, 0), dtype=np.float32)
        first = self._next_frame
        frames = self._gather(first, n_new, self._total)
        out = self._to_logmel(frames)
        self._next_frame = ready_upto
        self._trim()
        return out

    def flush(self) -> np.ndarray:
        """End of utterance: emit remaining frames (with trailing zero padding)."""
        if self._finished:
            return np.zeros((N_MELS, 0), dtype=np.float32)
        total_frames = self._total // MEL_HOP + 1
        first = self._next_frame
        n_rem = total_frames - first
        if n_rem > 0:
            frames = self._gather(first, n_rem, self._total)
            out = self._to_logmel(frames)
        else:
            out = np.zeros((N_MELS, 0), dtype=np.float32)
        self._next_frame = total_frames
        self._finished = True
        self._buf = np.zeros(0, dtype=np.float64)
        self._buf_start = self._total
        return out


def raw_logmel_offline(wave: np.ndarray) -> np.ndarray:
    """Whole-utterance raw 128-mel log-mel ``[128, T_mel]`` float32 (sherpa exact)."""
    from frost.frontend.sherpa_mel import sherpa_logmel

    return sherpa_logmel(np.asarray(wave, dtype=np.float32), fb=get_mel_filterbank(), normalize="none")


def normalize_utterance_raw(raw: np.ndarray) -> np.ndarray:
    """Per-feature population normalization over the whole utterance (sweep harness)."""
    raw = np.asarray(raw, dtype=np.float32)
    mean = raw.mean(axis=1, keepdims=True)
    var = raw.var(axis=1, keepdims=True)
    return ((raw - mean) / (np.sqrt(var) + 1e-5)).astype(np.float32)


def mel_frontend(wave: np.ndarray) -> np.ndarray:
    """Whole-utterance frontend: raw 128-mel log-mel + utterance per-feature norm.

    Bit-identical to the sweep harness ``combined_lib.mel_frontend``.
    """
    return normalize_utterance_raw(raw_logmel_offline(wave))


class Normalizer(abc.ABC):
    """Interface mapping raw log-mel chunks ``[128, n]`` to normalized chunks.

    Protocol used by :class:`StatefulParakeetSession`:

    * causal normalizers (``causal = True``): ``reset()`` at utterance start;
      ``update(raw_chunk)`` for every new raw-mel chunk in order, returning
      normalized frames for exactly those columns;
    * non-causal normalizers (``causal = False``): the session buffers the
      utterance's audio and, at ``finish()``, calls
      ``transform(raw_all_frames)`` once with the complete raw log-mel.

    Subclass this to plug in a different streaming normalization scheme and
    pass the instance as ``StatefulParakeetSession(..., normalizer=MyNorm())``.
    """

    name: str = "base"
    causal: bool = True

    @abc.abstractmethod
    def reset(self) -> None:
        """Forget all per-utterance state."""

    @abc.abstractmethod
    def update(self, raw_mel: np.ndarray) -> np.ndarray:
        """Consume raw frames ``[128, n]``; return normalized frames ``[128, n]``."""

    def transform(self, raw_mel: np.ndarray) -> np.ndarray:
        """Whole-utterance path for non-causal normalizers (default: reset+update)."""
        self.reset()
        return self.update(raw_mel)


class RunningNormalizer(Normalizer):
    """Block-causal per-feature running normalization with Welford statistics.

    The raw mel stream is normalized in fixed causal blocks aligned to the
    streaming encoder windows: the first blocks end at mel frames
    ``128, 192, 256, 320`` (so the first window of U24 = 320 mel and of the
    M8/U8 provisional configs = 192 mel are available exactly when the encoder
    needs them, with zero added latency), and every subsequent 128-mel core
    stride boundary (448, 576, ...).  For each block the per-feature count,
    mean and M2 are updated *including the whole block*, then every frame in
    that block is normalized with the updated cumulative statistics::

        bmean, bm2 over block; parallel Welford update of (count, mean, M2)
        y[:, i] = (x[:, i] - mean) / (sqrt(M2 / count) + eps)

    This is causal at block granularity (a block only depends on frames up to
    and including itself; no future blocks are used) and chunk-split invariant:
    the pending partial block is buffered across ``update()`` calls and emitted
    when its boundary is reached, or by :meth:`flush` at end of utterance.
    The best block schedule matches the utterance-normalized accuracy on the
    full LibriSpeech test splits (see docs/LIBRI_FULL_BENCH_REPORT.md), whereas
    the previous per-frame inclusive Welford collapsed the first frames to ~0
    and degraded WER badly on short read-speech utterances.

    :meth:`set_encoder_geometry` generalizes the schedule to any ``(Q, A)``
    geometry (legacy U24/U20H/U22H/M8/U8 schedules stay bit-identical), and
    :meth:`preview_normalize` applies the current spine statistics to a raw
    mel tail without mutating any state (read-only ephemeral view for MT-KV).
    """

    name = "running"
    causal = True
    # block end boundaries (absolute mel-frame indices): 128, 192, 256, 320, 448, 576, ...
    _ALIGN_BOUNDARIES = (128, 192, 256, 320)
    _ALIGN_BASE = 320
    _BLOCK = 128

    def __init__(self, eps: float = 1e-5):
        self.eps = float(eps)
        self._align_boundaries = self._ALIGN_BOUNDARIES
        self._align_base = self._ALIGN_BASE
        self._align_block = self._BLOCK
        self.reset()

    @staticmethod
    def geometry_schedule(core_q: int, lookahead: int) -> tuple[tuple[int, ...], int, int]:
        """Return ``(early_boundaries, base, block)`` for encoder geometry ``(Q, A)``.

        Encoder subsampling is :data:`SUBSAMPLE` = 8 mel frames per encoder frame,
        so chunk ``c`` (0-based) needs normalized mel up to::

            end_mel(c) = 8 * ((c + 1) * Q + A)
                       = T0 + c * (8 * Q)
            T0         = 8 * (Q + A)    # first full window (cache_len == 0)
            stride     = 8 * Q          # steady-state chunk cadence in mel frames

        The normalizer releases whole blocks only at boundaries.  To get zero
        added wait (``delta_norm(c) == 0`` for every chunk) every ``end_mel(c)``
        must be a release boundary.  We set ``base = T0`` and choose a steady
        block size dividing the cadence ``stride``::

            block = gcd(8 * Q, 128)

        (128 is the historical block size), so ``base + k * block`` hits
        ``base + c * (8 * Q)`` exactly for every chunk ``c``.  For the supported
        Q values ``block in {16, 32, 64, 128}`` (Q=24 -> 64, Q=32 -> 128, ...).

        The exact historical schedules are preserved for the validated configs
        U24 (16,24), U20H/U20M (16,20), U22H (16,22) and the provisional M8/U8
        presets (16,8), so their normalized output stays bit-identical.  For any
        other geometry the historical early anchors ``(128, 192, 256, 320)``
        below ``base`` are kept, followed by the ``block`` grid aligned at
        ``base`` (ending with ``base`` itself).
        """
        q, a = int(core_q), int(lookahead)
        if q < 1 or a < 0:
            raise ValueError(f"invalid encoder geometry core_q={q}, lookahead={a}")
        # Exact legacy schedules (bit-exact normalized output for existing configs).
        if q == 16 and a == 24:      # U24 / U24H / U24M
            return (128, 192, 256, 320), 320, 128
        if q == 16 and a == 20:      # U20H / U20M
            return (128, 192, 256, 288), 288, 128
        if q == 16 and a == 22:      # U22H
            return (128, 192, 256, 304), 304, 128
        if q == 16 and a == 8:       # M8 / U8 provisional presets
            return (128, 192, 256, 320), 320, 128
        base = SUBSAMPLE * (q + a)
        block = math.gcd(SUBSAMPLE * q, 128)
        anchors = [b for b in (128, 192, 256, 320) if b < base]
        grid_start = anchors[-1] if anchors else 0
        # Aligned grid points strictly between grid_start and base, ascending.
        n_grid = (base - grid_start - 1) // block if base > grid_start else 0
        grid = [base - k * block for k in range(n_grid, 0, -1)]
        boundaries = tuple(anchors + grid + [base])
        return boundaries, base, block

    def set_encoder_geometry(self, core_q: int, lookahead: int) -> None:
        """Align Welford block boundaries to any encoder geometry ``(Q, A)``.

        Uses :meth:`geometry_schedule`: first boundary = ``8 * (Q + A)`` mel
        frames (the first full encoder window), steady block = ``gcd(8 * Q, 128)``
        which divides the chunk cadence ``8 * Q``, giving ``delta_norm(c) == 0``
        for every chunk.  Legacy schedules for U24/U20H/U22H/M8/U8 are preserved
        exactly (stock early boundaries ``128,192,256,320`` / ``...288`` /
        ``...304`` and 128-mel steady blocks).
        """
        self._align_boundaries, self._align_base, self._align_block = self.geometry_schedule(core_q, lookahead)

    def reset(self) -> None:
        self.count = 0
        self.mean = np.zeros(N_MELS, dtype=np.float64)
        self.m2 = np.zeros(N_MELS, dtype=np.float64)
        self._pending = np.zeros((N_MELS, 0), dtype=np.float32)

    @property
    def var(self) -> np.ndarray:
        return self.m2 / self.count if self.count else np.zeros(N_MELS, dtype=np.float64)

    def _next_boundary(self, pos: int) -> int:
        for b in self._align_boundaries:
            if pos < b:
                return b
        return self._align_base + ((pos - self._align_base) // self._align_block + 1) * self._align_block

    def _process_block(self, block: np.ndarray) -> np.ndarray:
        blk = np.asarray(block, dtype=np.float64)
        m = blk.shape[1]
        bmean = blk.mean(axis=1)
        bm2 = ((blk - bmean[:, None]) ** 2).sum(axis=1)
        n0 = self.count
        n1 = n0 + m
        delta = bmean - self.mean
        self.mean = self.mean + delta * (m / n1)
        self.m2 = self.m2 + bm2 + delta * delta * (n0 * m / n1)
        self.count = n1
        var = self.m2 / self.count
        out = ((blk - self.mean[:, None]) / (np.sqrt(np.maximum(var, 0.0))[:, None] + self.eps)).astype(np.float32)
        return out

    def update(self, raw_mel: np.ndarray) -> np.ndarray:
        """Buffer raw frames and return normalized frames of every completed block.

        May return fewer frames than ``raw_mel`` (possibly 0) when the current
        block is not complete yet; call :meth:`flush` at end of utterance.
        """
        raw = np.asarray(raw_mel)
        if raw.ndim != 2 or raw.shape[0] != N_MELS:
            raise ValueError(f"raw_mel must be [128, n], got {raw.shape}")
        n = raw.shape[1]
        if n == 0:
            return np.zeros((N_MELS, 0), dtype=np.float32)
        if self._pending.size == 0:
            self._pending = np.ascontiguousarray(raw, dtype=np.float32)
        else:
            self._pending = np.ascontiguousarray(np.concatenate([self._pending, raw], axis=1), dtype=np.float32)
        outs: list[np.ndarray] = []
        while self._pending.shape[1] > 0:
            need = self._next_boundary(self.count) - self.count
            if self._pending.shape[1] < need:
                break
            blk = self._pending[:, :need]
            self._pending = np.ascontiguousarray(self._pending[:, need:], dtype=np.float32)
            outs.append(self._process_block(blk))
        if not outs:
            return np.zeros((N_MELS, 0), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(outs, axis=1), dtype=np.float32)

    def flush(self) -> np.ndarray:
        """Flush the pending partial final block (inclusive stats) and clear it."""
        if self._pending.shape[1] == 0:
            return np.zeros((N_MELS, 0), dtype=np.float32)
        blk = self._pending
        self._pending = np.zeros((N_MELS, 0), dtype=np.float32)
        return self._process_block(blk)

    def stats_snapshot(self) -> dict:
        """Return read-only copies of the current cumulative Welford statistics.

        Keys: ``count`` (int), ``mean``, ``m2`` and ``var`` (float64 arrays of
        shape ``[128]``).  Arrays are copies, so callers may mutate them freely.
        """
        return {
            "count": int(self.count),
            "mean": self.mean.copy(),
            "m2": self.m2.copy(),
            "var": self.var.copy(),
        }

    def preview_normalize(self, raw_mel_tail: np.ndarray, *, blend_tail: bool = False) -> np.ndarray:
        """Read-only ephemeral normalization of a raw mel tail with spine stats.

        Parameters
        ----------
        raw_mel_tail : array_like
            Raw (unnormalized) log-mel frames ``[128, n]``, same convention as
            :meth:`update`.
        blend_tail : bool, default False
            * ``False``: normalize the tail with the frozen current spine
              statistics ``(count, mean, m2)``.
            * ``True``: compute a local copy of the cumulative Welford update
              including the tail's block stats (same parallel-Welford math as
              :meth:`_process_block`) and normalize the tail with those locally
              blended statistics.

        Returns
        -------
        np.ndarray
            ``float32 [128, n]`` normalized frames (``[128, 0]`` for an empty
            tail).  Per-feature formula matches :meth:`_process_block`::

                y = (x - mean) / (sqrt(max(var, 0)) + eps)

            evaluated in float64 and cast to float32.

        Notes
        -----
        Never mutates ``count``, ``mean``, ``m2``, ``_pending`` or geometry
        fields (safe for MT-KV probe ticks).  When ``count == 0`` and
        ``blend_tail=False`` the prior is mean 0 / variance 1, so an
        uninitialized normalizer returns ``x / (1 + eps)``.
        """
        raw = np.asarray(raw_mel_tail)
        if raw.ndim != 2 or raw.shape[0] != N_MELS:
            raise ValueError(f"raw_mel_tail must be [128, n], got {raw.shape}")
        if raw.shape[1] == 0:
            return np.zeros((N_MELS, 0), dtype=np.float32)
        blk = np.asarray(raw, dtype=np.float64)
        if blend_tail:
            n0 = int(self.count)
            mean = self.mean.copy()
            m2 = self.m2.copy()
            m = int(blk.shape[1])
            bmean = blk.mean(axis=1)
            bm2 = ((blk - bmean[:, None]) ** 2).sum(axis=1)
            n1 = n0 + m
            delta = bmean - mean
            mean = mean + delta * (m / n1)
            m2 = m2 + bm2 + delta * delta * (n0 * m / n1)
            var = m2 / n1
        elif self.count > 0:
            mean = self.mean
            var = self.m2 / self.count
        else:
            mean = np.zeros(N_MELS, dtype=np.float64)
            var = np.ones(N_MELS, dtype=np.float64)
        denom = np.sqrt(np.maximum(var, 0.0))[:, None] + self.eps
        return ((blk - mean[:, None]) / denom).astype(np.float32)


class UtteranceNormalizer(Normalizer):
    """Non-causal per-feature normalization over the complete utterance.

    Used for parity tests / the sweep harness.  :meth:`update` is intentionally
    unsupported (raises); the session buffers audio in this mode and calls
    :meth:`transform` once at ``finish()``.
    """

    name = "utterance"
    causal = False

    def reset(self) -> None:
        pass

    def update(self, raw_mel: np.ndarray) -> np.ndarray:
        raise RuntimeError(
            "UtteranceNormalizer is non-causal: call transform(raw_all) on the complete "
            "utterance (StatefulParakeetSession buffers audio in this mode and applies it in finish())")

    def transform(self, raw_mel: np.ndarray) -> np.ndarray:
        return normalize_utterance_raw(raw_mel)


DEFAULT_NORMALIZER = "running"


def make_normalizer(normalizer: Union[str, Normalizer] = DEFAULT_NORMALIZER, **kwargs) -> Normalizer:
    """Resolve a normalizer name (``"running"`` / ``"utterance"``) or pass an instance."""
    if isinstance(normalizer, Normalizer):
        if kwargs:
            raise TypeError("kwargs are not valid when passing a Normalizer instance")
        return normalizer
    if not isinstance(normalizer, str):
        raise TypeError(f"normalizer must be a str or a Normalizer instance, got {type(normalizer).__name__}")
    key = normalizer.lower()
    if key in ("running", "causal", "welford"):
        return RunningNormalizer(**kwargs)
    if key == "utterance":
        if kwargs:
            raise TypeError("UtteranceNormalizer takes no kwargs")
        return UtteranceNormalizer()
    raise ValueError(f"unknown normalizer {normalizer!r}; use 'running', 'utterance' or a Normalizer instance")
# ===========================================================================
# Stateful lookahead encoder
# ===========================================================================
@dataclass
class ChunkResult:
    """One graph call of :class:`StatefulParakeetEncoder` (+ decode stats/tokens).

    KV-cache fields: ``cache_len_before`` is the number of KV frames fed as past
    this call (``past_len``; the graph's ``cache_len`` input),
    ``cache_len_after`` is the number kept afterwards
    (``min(cache_len_before + core, kv_window)``), and
    ``T_total = cache_len_before + T_new``.  Absolute emitted-frame counters are
    ``emitted_before`` / ``emitted_after``; ``pos_core = 8 * emitted_before``.
    """
    chunk: int                    # 0-based chunk index within the utterance
    frames: np.ndarray            # [core, 1024] float32 core encoder frames
    core: int                     # core frames kept this call (<= core_q)
    T_new: int                    # E: encoder frames computed this call (core + lookahead)
    sub_start: int                # 0 on chunk 0, 1 afterwards (drops the 8-frame raw-mel cache)
    cache_len_before: int         # KV frames fed as past (past_len; graph cache_len input)
    cache_len_after: int          # KV frames kept after this call (past_len for the next call)
    pos_core: int                 # mel index of first core frame (8 * emitted_before)
    T_total: int                  # KV length during this call (cache_len_before + T_new)
    window_start_mel: int         # absolute mel slice [window_start_mel, window_end_mel)
    window_end_mel: int
    window_mel: int               # number of mel frames fed in this call
    audio_ready_s: float          # audio duration needed to have produced the window mel
    masked_frac: float            # fraction of attn_mask entries that are True (masked)
    enc_s: float                  # encoder ORT run time (seconds, incl. linear_pos cache-miss compute)
    dec_s: float = 0.0            # TDT joiner/decoder time for this chunk's core frames
    tokens: list = field(default_factory=list)  # list[TokenEvent] emitted by this chunk
    emitted_before: int = 0       # absolute core encoder frames emitted before this chunk
    emitted_after: int = 0        # absolute core encoder frames emitted after this chunk
    # -- detector / fallback signals (filled by StatefulParakeetSession._decode_chunks)
    raw_mel_max: Optional[float] = None   # max raw log-mel over this chunk's core frames (None if no raw mel)
    tokens_cumulative: int = 0    # streaming tokens emitted up to and including this chunk
    joiner: Optional[dict] = None  # {"n_joins", "n_blank_joins", "frames_advanced"} (diagnostics)
    conv_halo_scale: float = 0.0  # halo_scale fed to the encoder graph (0 = zero pad / no halo)
    join_stats: Optional[dict] = None  # optional IncrementalTDT.last_join_stats (None unless collect_join_stats=True)

    # -- convenience accessors (collapse-detector / reporting hooks) ----------
    @property
    def n_tokens(self) -> int:
        """Number of tokens emitted while decoding this chunk's core frames."""
        return len(self.tokens)

    @property
    def tokens_emitted(self) -> int:
        """Tokens emitted by this chunk (== len(self.tokens))."""
        return len(self.tokens)

    @property
    def token_pieces(self) -> list[str]:
        return [t.piece for t in self.tokens]

    @property
    def speech_active(self) -> bool:
        """True iff the chunk's core raw-mel max exceeds ``GATE_RAW_MEL_MAX`` (-12.0)."""
        return self.raw_mel_max is not None and self.raw_mel_max > GATE_RAW_MEL_MAX

    @property
    def core_start_s(self) -> float:
        """Audio-clock start time of this chunk's core frames (seconds)."""
        return (self.pos_core / float(SUBSAMPLE)) * FRAME_S

    @property
    def core_end_s(self) -> float:
        """Audio-clock end time of this chunk's core frames (seconds)."""
        return (self.pos_core / float(SUBSAMPLE) + self.core) * FRAME_S

    @property
    def zero_token(self) -> bool:
        """True when the chunk emitted no tokens (blank-run indicator)."""
        return len(self.tokens) == 0


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds of the streaming collapse detector (docs/STATEFUL_HARDEN_REPORT.md, docs/WAVE9_NOVEL_REPORT.md).

    ``tail_cancel=True`` (default, wave-9/10 **Z1**): alert provisionally at the FIRST speech-active
    zero-token chunk after >= ``min_prior_tokens`` tokens; at ``finish()`` cancel it if no later
    speech-active chunk followed (normal blank tail) or keep it confirmed if one did; then run the
    finish belt if no alert remains.  Final fallback semantics equal the legacy Z_K2 rule.
    ``tail_cancel=False`` keeps the legacy **Z_K2** rule (``zero_run_k`` consecutive speech-active
    zero-token chunks; no cancellation); used for the display-only provisional detector.
    """
    gate_raw_mel_max: float = GATE_RAW_MEL_MAX
    min_prior_tokens: int = MIN_PRIOR_TOKENS
    zero_run_k: int = ZERO_RUN_K
    fin_w: int = FIN_W
    fin_min_speech_s: float = FIN_MIN_SPEECH_S
    fin_rate: float = FIN_RATE
    tail_cancel: bool = True


class CollapseDetector:
    """Streaming greedy-TDT blank-run collapse detector (reference-free, rule **Z1** tail-cancelled + finish belt).

    Per chunk (``update(chunk)``), with ``chunk`` exposing ``chunk`` index,
    ``core`` frames, ``core_end_s``, ``tokens_emitted`` and ``speech_active``:

    * **Z1 online rule** (``tail_cancel=True``, default): while fewer than
      ``min_prior_tokens`` (3) tokens have been emitted nothing fires; at the FIRST
      speech-active zero-token chunk afterwards a *provisional* alert
      ``{"chunk", "audio_end_s", "reason": "zero_speech_tail_cancelled",
      "tokens_cumulative", "speech_sec", "tail_cancel": True, "state": "provisional"}``
      is emitted (1 chunk / 1.28 s earlier than Z_K2).  Any later speech-active
      chunk confirms it (``state="confirmed"``, ``confirmed_chunk``,
      ``confirmed_audio_end_s``); :meth:`finish` then keeps the alert.  If instead
      ``finish()`` arrives with no later speech-active chunk, the zero chunk was a
      normal blank tail: the alert is cancelled (``cancelled_alert`` keeps a copy,
      :attr:`alert` becomes ``None``) and the finish belt is evaluated normally.
    * **legacy Z_K2** (``tail_cancel=False``): ``zero_run_k`` (2) consecutive
      speech-active zero-token chunks emit
      ``{"chunk", "audio_end_s", "reason": "zero_run_2", "tokens_cumulative", "speech_sec"}``.
    * finish belt (``finish(chunks)``, only if no alert remains): over the last
      ``fin_w`` (4) chunks, if cumulative tokens >= 3, speech-active seconds >=
      ``fin_min_speech_s`` (2.0) and tokens / speech-second < ``fin_rate`` (0.3),
      emit an alert with reason ``"finish_rate_W4<0.3"``.

    ``update`` returns the alert only on the call where it first fires;
    :attr:`alert` stays set afterwards (a confirmed alert stays set across
    ``finish()``; a provisional one may be cancelled there).  ``reset()`` clears all state.
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        self.config = config or DetectorConfig()
        self.reset()

    def reset(self) -> None:
        self.zero_speech_run = 0
        self.tokens_total = 0
        self.speech_sec = 0.0
        self.alert: Optional[dict] = None
        self.confirmed = False
        self.cancelled_alert: Optional[dict] = None
        self._awaiting_confirmation = False

    def snapshot_state(self) -> dict:
        """Capture detector state for a wave-14 rewind rescue."""
        return {
            "zero_speech_run": int(self.zero_speech_run), "tokens_total": int(self.tokens_total),
            "speech_sec": float(self.speech_sec), "alert": copy.deepcopy(self.alert),
            "confirmed": bool(self.confirmed), "cancelled_alert": copy.deepcopy(self.cancelled_alert),
            "_awaiting_confirmation": bool(self._awaiting_confirmation),
        }

    def restore_state(self, state: dict) -> None:
        """Roll back to a :meth:`snapshot_state` capture."""
        self.zero_speech_run = int(state["zero_speech_run"])
        self.tokens_total = int(state["tokens_total"])
        self.speech_sec = float(state["speech_sec"])
        self.alert = copy.deepcopy(state["alert"])
        self.confirmed = bool(state["confirmed"])
        self.cancelled_alert = copy.deepcopy(state["cancelled_alert"])
        self._awaiting_confirmation = bool(state["_awaiting_confirmation"])

    @property
    def flagged(self) -> bool:
        return self.alert is not None

    def _make_alert(self, chunk, reason: str, **extra) -> dict:
        d = {
            "chunk": int(chunk.chunk),
            "audio_end_s": round(float(chunk.core_end_s), 4),
            "reason": reason,
            "tokens_cumulative": int(self.tokens_total),
            "speech_sec": round(float(self.speech_sec), 3),
        }
        d.update(extra)
        return d

    def update(self, chunk) -> Optional[dict]:
        """Consume one decoded chunk; return the alert dict when the online rule first fires."""
        cfg = self.config
        tok = int(chunk.tokens_emitted)
        speech = bool(chunk.speech_active)
        if tok == 0 and speech:
            self.zero_speech_run += 1
        else:
            self.zero_speech_run = 0
        # Z1: any speech-active chunk AFTER the alerting chunk confirms the provisional alert
        if (self._awaiting_confirmation and speech and self.alert is not None
                and int(chunk.chunk) != int(self.alert["chunk"])):
            self._awaiting_confirmation = False
            self.confirmed = True
            self.alert["state"] = "confirmed"
            self.alert["confirmed_chunk"] = int(chunk.chunk)
            self.alert["confirmed_audio_end_s"] = round(float(chunk.core_end_s), 4)
        self.tokens_total += tok
        if speech:
            self.speech_sec += float(chunk.core) * FRAME_S
        if self.alert is not None:
            return None
        if cfg.tail_cancel:
            # tok == 0 here, so tokens_total >= min_prior_tokens means >= 3 PRIOR tokens
            if speech and tok == 0 and self.tokens_total >= cfg.min_prior_tokens:
                self.alert = self._make_alert(chunk, "zero_speech_tail_cancelled",
                                              tail_cancel=True, state="provisional")
                self._awaiting_confirmation = True
                self.confirmed = False
                return self.alert
            return None
        if self.tokens_total >= cfg.min_prior_tokens and self.zero_speech_run >= cfg.zero_run_k:
            self.alert = self._make_alert(chunk, f"zero_run_{cfg.zero_run_k}")
            return self.alert
        return None

    def finish(self, chunks: Sequence) -> Optional[dict]:
        """End of utterance: cancel an unconfirmed Z1 alert (blank tail), then the trailing-rate belt.

        Returns an alert only if the finish belt newly flags (a confirmed online alert is kept, and
        the belt does not run); a cancelled provisional alert leaves :attr:`alert` ``None`` and a
        copy in :attr:`cancelled_alert`.
        """
        if self.alert is not None:
            if self._awaiting_confirmation:
                self.cancelled_alert = dict(self.alert)
                self.alert = None
                self._awaiting_confirmation = False
                self.confirmed = False
            else:
                return None
        cfg = self.config
        if not chunks or self.tokens_total < cfg.min_prior_tokens:
            return None
        win = list(chunks)[-cfg.fin_w:] if cfg.fin_w > 0 else []
        if not win:
            return None
        speech_win_s = sum(float(c.core) * FRAME_S for c in win if c.speech_active)
        tok_w = sum(int(c.tokens_emitted) for c in win)
        if speech_win_s >= cfg.fin_min_speech_s and (tok_w / speech_win_s) < cfg.fin_rate:
            self.alert = self._make_alert(win[-1], f"finish_rate_W{cfg.fin_w}<{cfg.fin_rate}")
            return self.alert
        return None


class StatefulParakeetEncoder:
    """State-cached Parakeet encoder driven with the verified lookahead schedule.

    ``feed_mel(mel_new)`` appends newly available *normalized* mel frames
    ``[128, n]`` and runs every chunk whose full lookahead window is available;
    ``finish()`` runs the remaining tail chunks (fewer than ``A`` lookahead
    frames, no extra mel padding).  ``process_mel_window(chunk_mel, final=False)``
    is a convenience wrapper returning the concatenated core frames.

    Defaults are the fixed U24 configuration: ``core_q=16``, ``lookahead=24``,
    ``left_cache=128`` (L), ``cache_window=128`` (W).  State carried between
    calls: the 8-frame raw-mel cache before ``pos_core``, per-layer
    depthwise-conv state, all-24-layer KV cache (bounded to the last ``W``
    frames) and absolute emitted-frame counter ``cache_len``.  Only the first
    ``core`` frames' outputs and KV entries are kept; lookahead outputs/KV are
    dropped and recomputed as core frames in the next call.  ``reset()`` clears
    everything for a new utterance.

    ``lookahead < 20`` (legacy U16 A=16) is unreliable on long clips and emits
    a :class:`UserWarning`.

    Graph options: sessions built by :func:`build_encoder_session` default to
    the bit-exact optimized graph (:data:`DEFAULT_GRAPH_OPTS`, 101 inputs,
    5007 nodes, 24 cached pre-transposed ``linear_pos_k [1,8,128,T_rel]`` fed
    from ``session._frost_linpos_cache``, ``pre_nomask``).  Cache-miss compute
    for a T_total is included in ``ChunkResult.enc_s`` (and accumulated
    in ``linpos_prefix_s``); cache hits cost only the feed-dict entries.  On
    the 4-D ``linpos_pt`` layout the encoder also feeds only the first
    ``M = T_total + E - 1`` columns of each ``linear_pos_k`` (wave-12
    ``relpos_trim`` via :class:`LinPosTrimmer`, bit-exact; steady U24 207 vs
    335 columns, -38% rel-pos MatMul columns).  Trimmed copies are cached in a
    2-geometry LRU that is kept across utterances (``_relpos_trimmer``); set
    ``_relpos_trim_enabled = False`` for A/B runs or inspect
    :attr:`relpos_trim_stats`.  3-D ``linpos_cache`` graphs are never trimmed.
    The ``nomask`` graph option is rejected (``ValueError``) for configurations
    whose attention mask can be non-trivial (``sliding``,
    ``hide_lookahead_keys=True``, or unbounded KV cache with a finite ``L``).
    ``pre_nomask`` is about the pre_encode padding masks, not attention: it is
    valid whenever ``length == audio_signal width`` (guarded on every call) and
    independent of ``nomask``/``hide_lookahead_keys``.  The session's ORT calls
    use IOBinding with preallocated double-buffered shape-keyed output buffers
    (``use_iobinding=False`` forces ``session.run``; failures fall back safely;
    see :attr:`iobinding_stats`).
    """

    def __init__(self, session, *, core_q: int = 16, lookahead: int = 24,
                 left_cache: Optional[int] = DEFAULT_LEFT_WINDOW,
                 cache_window: Optional[int] = DEFAULT_CACHE_WINDOW,
                 mask_mode: str = "chunk_full", hide_lookahead_keys: bool = False,
                 use_iobinding: bool = True,
                 conv_halo: str = DEFAULT_HALO_MODE,
                 relpos_single_max: bool = False,
                 chunk0_lookahead: Optional[int] = None,
                 chunk0_conv_halo: Optional[str] = None):
        self.session = session
        self.in_names = [i.name for i in session.get_inputs()]
        self.out_names = [o.name for o in session.get_outputs()]
        self.use_linpos = "linear_pos_0" in self.in_names
        self._has_halo_graph = "halo_scale" in self.in_names
        expected_in = 77 + (NL if self.use_linpos else 0) + (1 if self._has_halo_graph else 0)
        if len(self.in_names) != expected_in or len(self.out_names) != 74:
            raise ValueError(f"session is not the patched combined encoder graph (got {len(self.in_names)} in / "
                             f"{len(self.out_names)} out, expected {expected_in} / 74)")
        if self.use_linpos and any(f"linear_pos_{k}" not in self.in_names for k in range(NL)):
            raise ValueError("encoder session is missing one or more linear_pos_k inputs")
        self.conv_halo = normalize_halo_mode(conv_halo)
        self.chunk0_conv_halo = (None if chunk0_conv_halo is None
                                 else normalize_halo_mode(chunk0_conv_halo))
        if ((self.conv_halo != "none" or self.chunk0_conv_halo not in (None, "none"))
                and not self._has_halo_graph):
            raise ValueError(
                f"conv_halo={self.conv_halo!r}, chunk0_conv_halo={self.chunk0_conv_halo!r} requires an encoder "
                "session built with the 'conv_halo' graph option "
                "(e.g. graph_opts=('linpos_cache','linpos_pt','dw_exact','nomask','pre_nomask','conv_halo') or "
                "StatefulParakeetSession.from_pretrained(..., conv_halo=...))")
        self.graph_opts = tuple(getattr(session, "_frost_graph_opts", ()) or ())
        self.linpos_cache = None
        self.linpos_pretransposed = False
        if self.use_linpos:
            cache = getattr(session, "_frost_linpos_cache", None)
            if cache is None or not hasattr(cache, "get_with_timing"):
                raise RuntimeError(
                    "encoder session was built with the linear_pos cache graph option but carries no LinPosCache; "
                    "build it with build_encoder_session(...) (which creates and attaches _frost_linpos_cache) or "
                    "rebuild with graph_opts=('dw_exact','nomask') / graph_opts=None")
            self.linpos_cache = cache
            lp_info = next((i for i in session.get_inputs() if i.name == "linear_pos_0"), None)
            self.linpos_pretransposed = bool(lp_info is not None and len(lp_info.shape) == 4)
            cache_pt = bool(getattr(cache, "pretranspose", False))
            if cache_pt != self.linpos_pretransposed:
                raise RuntimeError(
                    f"encoder graph / LinPosCache layout mismatch: graph linear_pos inputs are "
                    f"{'[1,8,128,T_rel] (linpos_pt)' if self.linpos_pretransposed else '[1,T_rel,1024]'} but the "
                    f"attached LinPosCache pretranspose={cache_pt}; build the session with build_encoder_session(...) "
                    f"so the graph and prefix model use the same graph_opts (linpos_cache+linpos_pt or linpos_cache)")
        # Wave-12 runner-side rel-pos column trim: only when the graph inputs are the 4-D linpos_pt
        # layout; 3-D linpos_cache graphs (or graphs without linpos_cache) are never trimmed.
        self._relpos_trim_enabled = bool(self.linpos_pretransposed)
        self._relpos_trimmer = LinPosTrimmer() if self._relpos_trim_enabled else None
        built_q = getattr(session, "_frost_core_q", None)
        if built_q is not None and int(built_q) != int(core_q):
            raise ValueError(f"encoder session was built for lookahead_q/core_q={built_q}; "
                             f"got core_q={core_q}. Rebuild with lookahead_q={core_q}.")
        self.core_q = int(core_q)
        self.lookahead = int(lookahead)
        self.chunk0_lookahead = None if chunk0_lookahead is None else int(chunk0_lookahead)
        if self.core_q < 1 or self.lookahead < 0:
            raise ValueError(f"invalid core_q/lookahead {core_q}/{lookahead}")
        if self.chunk0_lookahead is not None and self.chunk0_lookahead < 0:
            raise ValueError(f"invalid chunk0_lookahead {chunk0_lookahead}")
        if self.lookahead < MIN_SAFE_LOOKAHEAD:
            warnings.warn(
                f"lookahead={self.lookahead} (< {MIN_SAFE_LOOKAHEAD}) is experimental/unreliable: A=16 lookahead "
                "collapses on several 10-20 s clips even with L=128 / unlimited cache; use U24 (A=24) or A>=20",
                UserWarning, stacklevel=2)
        self.left_cache = None if left_cache is None else int(left_cache)
        if cache_window is not None:
            cache_window = int(cache_window)
            if cache_window <= 0:
                raise ValueError("cache_window must be a positive int or None")
            if self.left_cache is not None and self.left_cache >= 0:
                # never slice away keys the windowed mask would still attend to
                cache_window = max(cache_window, self.left_cache)
        self.cache_window = cache_window   # effective W: max KV frames kept as past (None = unbounded)
        # Exp 1D.1: opt-in single-max rel-pos source.  One P_max is acquired lazily;
        # smaller T_total feeds are exact used-prefix slices instead of new prefix runs.
        self._relpos_single_max = bool(relpos_single_max)
        self._relpos_slice_cache = None
        self._relpos_slice_tmax = None
        if self._relpos_single_max:
            if not self.linpos_pretransposed:
                raise ValueError("relpos_single_max=True requires linpos_cache+linpos_pt (4-D linear_pos inputs)")
            if self.cache_window is None:
                raise ValueError("relpos_single_max=True requires a bounded cache_window so T_max is known")
            self._relpos_slice_tmax = int(self.cache_window + self.core_q + self.lookahead)
            if self._relpos_slice_tmax < MIN_BIT_EXACT_T_TOTAL:
                raise ValueError(f"relpos_single_max T_max={self._relpos_slice_tmax} is below the bit-exact floor 8")
        self.mask_mode = mask_mode
        self.hide_lookahead_keys = bool(hide_lookahead_keys)
        if "nomask" in self.graph_opts:
            # The nomask graph ignores attn_mask (mask Where/Cast removed): only exact when the mask is all-False
            # for every chunk -> chunk_full, no hidden lookahead keys, and either L unlimited or effective W <= L.
            mask_always_false = ((not self.hide_lookahead_keys) and self.mask_mode == "chunk_full" and (
                self.left_cache is None or self.left_cache < 0 or
                (self.cache_window is not None and self.cache_window <= self.left_cache)))
            if not mask_always_false:
                raise ValueError(
                    "encoder session was built with the 'nomask' graph option (self-attention mask Where/Cast "
                    "removed), which is only valid when attn_mask is all-False for every chunk (chunk_full, "
                    "hide_lookahead_keys=False, and L unlimited or L >= W); got "
                    f"mask_mode={self.mask_mode!r}, hide_lookahead_keys={self.hide_lookahead_keys}, "
                    f"left_cache={self.left_cache}, cache_window={self.cache_window}. Rebuild the session with "
                    "graph_opts=('linpos_cache','linpos_pt','dw_exact','pre_nomask') (or graph_opts=None for the "
                    "reference graph).")
        self.pre_nomask = "pre_nomask" in self.graph_opts
        # pre_nomask removes the pre_encode padding-mask Muls: exact only when length == audio_signal width.
        # The guard is enforced in _run_chunk / single_shot_encode before every graph call; all feeds built by
        # this module satisfy length == audio width by construction (window/mel width is both).
        if self.linpos_cache is not None and hasattr(self.linpos_cache, "set_pin_policy"):
            # pin the ramp/steady T_total values for this encoder's core_q + lookahead
            self.linpos_cache.set_pin_policy(self.core_q + self.lookahead, self.core_q)
        # -- runtime (wave-9 engine report): IOBinding with preallocated, double-buffered, shape-keyed outputs --
        # 74 output OrtValues (~34 MB per buffer set at E=40/T_total=168) are allocated once per (E, T_total)
        # and reused; an LRU of 2 shape keys bounds memory (~68 MB steady, ~130 MB across the ramp).  Results
        # are bit-identical to session.run.  Any failure (OR API/shape/zero-size quirk, non-ORT session proxy)
        # leaves the encoder on the plain session.run path.
        self.use_iobinding = bool(use_iobinding)
        self.io_max_keys = 2
        self._io_enabled = False
        self._io_slots: "OrderedDict[tuple, list]" = OrderedDict()
        self._io_flip = 0
        self._io_stats = {"builds": 0, "evictions": 0, "calls": 0, "plain_calls": 0, "fallback": 0}
        self._io_fallback_reason: Optional[str] = None
        if self.use_iobinding:
            try:
                import onnxruntime as ort

                if isinstance(session, ort.InferenceSession):
                    self._io_enabled = True
            except Exception:  # noqa: BLE001 - IOBinding is an optimization only
                self._io_enabled = False
        self._chunk_halo_policy: Optional[Callable[[int], Optional[str]]] = None
        self.reset()

    @property
    def iobinding_stats(self) -> dict:
        """IOBinding runtime counters (enabled, active, builds, evictions, calls, plain_calls, fallback, keys)."""
        d = dict(self._io_stats)
        d.update({"requested": self.use_iobinding, "enabled": self._io_enabled, "active": self._io_enabled,
                  "fallback_reason": self._io_fallback_reason, "max_keys": self.io_max_keys,
                  "keys": [list(k) for k in self._io_slots.keys()]})
        return d

    @property
    def relpos_trim_stats(self) -> dict:
        """Runner-side rel-pos column-trim counters (``enabled`` + :class:`LinPosTrimmer` stats)."""
        trimmer = self._relpos_trimmer
        if not self._relpos_trim_enabled or trimmer is None:
            return {"enabled": False, "trim_ratio": None, "max_arrays": 0, "cache_bytes": 0,
                    "trimmed": 0, "untrimmed": 0, "copies": 0, "hits": 0,
                    "already_trimmed": 0, "copy_bytes": 0}
        d = dict(trimmer.stats)
        d.update({"enabled": True, "trim_ratio": trimmer.trim_ratio,
                  "max_arrays": trimmer.max_arrays, "cache_bytes": trimmer.cache_bytes()})
        return d

    @property
    def relpos_slice_stats(self) -> dict:
        """Exp 1D.1 single-max counters (empty/default-off unless explicitly enabled)."""
        if not self._relpos_single_max:
            return {"enabled": False}
        if self._relpos_slice_cache is None:
            return {"enabled": True, "initialized": False, "T_max": self._relpos_slice_tmax}
        d = self._relpos_slice_cache.stats()
        d.update({"enabled": True, "initialized": True, "T_max": self._relpos_slice_tmax})
        return d

    @property
    def kv_window(self) -> Optional[int]:
        """Effective KV past bound W (None = unbounded)."""
        return self.cache_window

    def set_chunk_halo_policy(self, fn: Optional[Callable[[int], Optional[str]]]) -> None:
        """Install a per-chunk conv-halo policy ``fn(chunk_index) -> None | 'none' | 'mean' | 'mean_tailgate'``.

        ``None`` clears the policy (use the static :attr:`conv_halo` mode).  The policy is consulted
        in :meth:`_run_chunk` before each chunk; returning ``None`` falls back to :attr:`conv_halo`.
        Requires the ``conv_halo`` graph input whenever a chunk resolves to a non-``none`` mode.
        """
        if fn is not None and not callable(fn):
            raise TypeError("halo policy must be callable or None")
        self._chunk_halo_policy = fn

    def _lookahead_for_chunk(self, chunk_index: Optional[int] = None) -> int:
        """Lookahead for ``chunk_index`` (default: the next chunk).

        H14 overrides only chunk 0; all legacy configs have
        ``chunk0_lookahead=None`` and therefore take the original fixed-A path.
        Deriving the ramp from ``n_chunks`` also makes rescue snapshot/restore
        select the correct geometry when it rewinds to chunk 0.
        """
        ci = int(self.n_chunks if chunk_index is None else chunk_index)
        if ci == 0 and self.chunk0_lookahead is not None:
            return int(self.chunk0_lookahead)
        return int(self.lookahead)

    def _halo_mode_for_chunk(self) -> str:
        mode = (self.chunk0_conv_halo
                if self.n_chunks == 0 and self.chunk0_conv_halo is not None else self.conv_halo)
        if self._chunk_halo_policy is not None:
            m = self._chunk_halo_policy(int(self.n_chunks))
            if m is not None:
                mode = normalize_halo_mode(m)
        if mode != "none" and not self._has_halo_graph:
            raise ValueError(
                f"conv_halo mode {mode!r} requested for chunk {self.n_chunks} but the encoder session has no "
                "'conv_halo' graph option (halo_scale input); rebuild with the 'conv_halo' option")
        return mode

    # -- state ---------------------------------------------------------------
    def reset(self) -> None:
        self._conv_state = {f"conv_state_{k}": np.zeros((1, ENC_DIM, 4), dtype=np.float32) for k in range(NL)}
        self._past_key = {f"past_key_{k}": np.zeros((1, 8, 128, 0), dtype=np.float32) for k in range(NL)}
        self._past_value = {f"past_value_{k}": np.zeros((1, 8, 0, 128), dtype=np.float32) for k in range(NL)}
        self._mel = np.zeros((N_MELS, 0), dtype=np.float32)   # normalized mel from _mel_start .. n_mel
        self._mel_start = 0
        self.n_mel = 0                                         # total normalized mel frames received
        self.cache_len = 0                                     # absolute core frames emitted (== 8*pos_core//8)
        self.past_len = 0                                      # KV frames currently held as past (<= cache_window)
        self.n_chunks = 0
        self._cache8 = np.zeros((N_MELS, 8), dtype=np.float32)  # last 8 raw-mel frames before pos_core
        self._finished = False
        # NOTE: _relpos_trimmer is intentionally NOT cleared here: its LRU is keyed by the
        # LinPosCache source arrays so steady-state chunks of later utterances reuse trimmed copies.
        self.linpos_prefix_s = 0.0                              # cumulative linear_pos cache-miss compute time (s)

    def snapshot_state(self) -> dict:
        """Capture encoder state before a chunk for wave-14 rewind rescue (copy-on-rebind safe).

        ``_conv_state`` / ``_past_key`` / ``_past_value`` dicts, ``_mel`` and ``_cache8`` are
        replaced with fresh arrays on every chunk (never mutated in place), so the snapshot stores
        shallow dict copies plus references to those arrays (~25 MB retained per snapshot).
        """
        return {
            "conv_state": dict(self._conv_state), "past_key": dict(self._past_key),
            "past_value": dict(self._past_value), "mel": self._mel, "mel_start": int(self._mel_start),
            "n_mel": int(self.n_mel), "cache_len": int(self.cache_len), "past_len": int(self.past_len),
            "n_chunks": int(self.n_chunks), "cache8": self._cache8,
            "finished": bool(self._finished), "linpos_prefix_s": float(self.linpos_prefix_s),
        }

    def restore_state(self, state: dict) -> None:
        """Restore a :meth:`snapshot_state` capture (encoder caches + windows scheduling state)."""
        self._conv_state = dict(state["conv_state"])
        self._past_key = dict(state["past_key"])
        self._past_value = dict(state["past_value"])
        self._mel = state["mel"]
        self._mel_start = int(state["mel_start"])
        self.n_mel = int(state["n_mel"])
        self.cache_len = int(state["cache_len"])
        self.past_len = int(state["past_len"])
        self.n_chunks = int(state["n_chunks"])
        self._cache8 = state["cache8"]
        self._finished = bool(state["finished"])
        self.linpos_prefix_s = float(state["linpos_prefix_s"])

    @property
    def cache8(self) -> np.ndarray:
        """8-frame raw-mel cache prepended to steady-state windows (debug/inspection)."""
        return self._cache8

    @property
    def frames(self) -> int:
        """Absolute core encoder frames emitted so far."""
        return self.cache_len

    @property
    def pending_mel(self) -> int:
        """Received normalized mel frames not yet consumed as core."""
        return self.n_mel - SUBSAMPLE * self.cache_len

    @property
    def T_expected(self) -> int:
        """ceil(n_mel / 8): encoder frames expected for the frames received so far."""
        return (self.n_mel + SUBSAMPLE - 1) // SUBSAMPLE

    def _full_window_ready(self) -> bool:
        return self.n_mel >= SUBSAMPLE * (self.cache_len + self.core_q + self._lookahead_for_chunk())

    # -- public API ----------------------------------------------------------
    def feed_mel(self, mel_new: np.ndarray) -> list[ChunkResult]:
        """Append normalized mel frames ``[128, n]``; run all ready full-window chunks."""
        if self._finished:
            raise RuntimeError("encoder utterance is finished; call reset() before feeding more mel")
        mel = np.asarray(mel_new, dtype=np.float32)
        if mel.ndim != 2 or mel.shape[0] != N_MELS:
            raise ValueError(f"mel_new must be [128, n], got {mel.shape}")
        n = int(mel.shape[1])
        if n:
            mel = np.ascontiguousarray(mel)
            self._mel = mel if self._mel.size == 0 else np.ascontiguousarray(np.concatenate([self._mel, mel], axis=1))
            self.n_mel += n
        out: list[ChunkResult] = []
        while self._full_window_ready():
            out.append(self._run_chunk(T_expected=None))
        return out

    def finish(self, *, max_chunks: Optional[int] = None) -> list[ChunkResult]:
        """End of utterance: emit all remaining frames as tail chunks (idempotent).

        With ``max_chunks`` set (wave-14 rescue driver), run at most that many tail chunks and
        leave ``_finished`` False until ``cache_len >= T_expected`` so the session can snapshot and
        decode each tail chunk individually.
        """
        if self._finished:
            return []
        if max_chunks is not None and int(max_chunks) < 1:
            raise ValueError("max_chunks must be >= 1 or None")
        if self.n_mel == 0:
            self._finished = True
            return []
        T_expected = self.T_expected
        out: list[ChunkResult] = []
        while self.cache_len < T_expected:
            out.append(self._run_chunk(T_expected=T_expected))
            if max_chunks is not None and len(out) >= int(max_chunks):
                break
        if self.cache_len >= T_expected:
            self._finished = True
        return out

    def process_mel_window(self, chunk_mel: np.ndarray, *, final: bool = False) -> np.ndarray:
        """Feed new normalized mel frames; return the concatenated core frames ``[n, 1024]``.

        With ``final=True`` also flushes tail chunks (end of utterance).
        """
        chunks = self.feed_mel(chunk_mel)
        if final:
            chunks = chunks + self.finish()
        if not chunks:
            return np.zeros((0, ENC_DIM), dtype=np.float32)
        return np.concatenate([c.frames for c in chunks], axis=0)

    # -- IOBinding (preallocated, double-buffered, shape-keyed output OrtValues) -------------
    def _io_output_spec(self, name: str, E: int, T_total: int):
        if name == "outputs":
            return [1, ENC_DIM, int(E)]
        if name == "encoded_lengths":
            return [1]                       # rank-1 [1] required by ORT IOBinding ("Invalid rank for output" if [])
        if name.startswith("conv_state_next_"):
            # conv_state_next_k = Slice(conv_in_k [1,1024,4+E], [Q:Q+4]).  The graph output is declared
            # [1,1024,4]; IOBinding's output-shape check rejects shorter tail outputs (E < Q, "Got: 3
            # Expected: 4"), so _run_chunk only uses IOBinding when E >= core_q (full-window chunks) and
            # keeps the plain session.run path for the partial final tail chunk(s), where width is
            # clamp(E + 4 - Q, 0, 4) (3 for E=Q-1 ... 0 for E<=Q-4).
            return [1, ENC_DIM, max(0, min(4, int(E) + 4 - int(self.core_q)))]
        if name.startswith("present_key_"):
            return [1, 8, 128, int(T_total)]
        if name.startswith("present_value_"):
            return [1, 8, int(T_total), 128]
        raise ValueError(f"unexpected encoder output {name!r}")

    def _io_make_slot(self, E: int, T_total: int, ort):
        """Allocate one full set of preallocated output OrtValues + an IOBinding with outputs bound."""
        dt_map = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(bool)": np.bool_}
        dt_by_name = {o.name: dt_map[o.type] for o in self.session.get_outputs()}
        io = self.session.io_binding()
        ovals = OrderedDict()
        for nm in self.out_names:
            shape = self._io_output_spec(nm, E, T_total)
            ov = ort.OrtValue.ortvalue_from_shape_and_type(shape, dt_by_name[nm])
            io.bind_ortvalue_output(nm, ov)
            ovals[nm] = ov
        return {"io": io, "ovals": ovals}

    def _io_get_slot(self, E: int, T_total: int, ort):
        key = (int(E), int(T_total))
        slots = self._io_slots.get(key)
        if slots is None:
            slots = [self._io_make_slot(E, T_total, ort), self._io_make_slot(E, T_total, ort)]
            self._io_slots[key] = slots
            self._io_stats["builds"] += 2
            while len(self._io_slots) > self.io_max_keys:
                self._io_slots.popitem(last=False)
                self._io_stats["evictions"] += 1
        else:
            self._io_slots.move_to_end(key)
        return slots

    def _io_run(self, feeds: dict, E: int, T_total: int) -> dict:
        """Run the encoder through IOBinding; returns ``{output_name: numpy_array}``."""
        import onnxruntime as ort

        slots = self._io_get_slot(E, T_total, ort)
        slot = slots[self._io_flip & 1]
        self._io_flip ^= 1
        io = slot["io"]
        try:
            io.clear_binding_inputs()
        except Exception:  # noqa: BLE001 - older/newer ORT API: rebuild the binding, outputs stay preallocated
            io = self.session.io_binding()
            for nm, ov in slot["ovals"].items():
                io.bind_ortvalue_output(nm, ov)
            slot["io"] = io
        for nm, arr in feeds.items():
            io.bind_cpu_input(nm, arr)
        self.session.run_with_iobinding(io)
        self._io_stats["calls"] += 1
        return {nm: ov.numpy() for nm, ov in slot["ovals"].items()}

    # -- one graph call ------------------------------------------------------
    def _run_chunk(self, T_expected: Optional[int]) -> ChunkResult:
        from frost.frontend.sherpa_mel import N_FFT

        lookahead = self._lookahead_for_chunk()
        emitted_before = self.cache_len
        pos_core = SUBSAMPLE * emitted_before
        if emitted_before == 0:
            start_mel, sub_start = 0, 0
        else:
            start_mel, sub_start = pos_core - SUBSAMPLE, 1   # prepend 8-frame raw-mel cache
        end_mel = min(self.n_mel, pos_core + SUBSAMPLE * (self.core_q + lookahead))
        a = start_mel - self._mel_start
        b = end_mel - self._mel_start
        if a < 0 or b > self._mel.shape[1] or b <= a:
            raise RuntimeError(f"internal mel buffer error: start={start_mel} end={end_mel} "
                               f"buf=[{self._mel_start},{self._mel_start + self._mel.shape[1]})")
        window = np.ascontiguousarray(self._mel[:, a:b])
        E = int(math.ceil(window.shape[1] / float(SUBSAMPLE))) - sub_start
        if T_expected is None:
            core = min(self.core_q, E)
        else:
            core = min(self.core_q, E, T_expected - emitted_before)
        if E <= 0 or core <= 0:
            raise RuntimeError(f"invalid chunk geometry: E={E} core={core} emitted={emitted_before}")
        past_len = self.past_len
        T_total = past_len + E
        mask = make_attn_mask(E, past_len, self.left_cache, self.mask_mode)
        if self.hide_lookahead_keys and E > core:
            mask = mask.copy()
            mask[:, :, :, past_len + core:] = True
        audio = np.ascontiguousarray(window[None].astype(np.float32))
        length_arr = np.array([window.shape[1]], dtype=np.int64)
        if self.pre_nomask and int(length_arr[0]) != int(audio.shape[2]):
            # pre_nomask graph: pre_encode padding masks removed -> exact only when length == audio width
            raise RuntimeError(f"pre_nomask graph requires length == audio width (length={int(length_arr[0])}, "
                               f"audio width={int(audio.shape[2])})")
        feeds = {
            "audio_signal": audio,
            "length": length_arr,
            "sub_start": np.array([sub_start], dtype=np.int64),
            "attn_mask": mask,
            "cache_len": np.array(past_len, dtype=np.int64),   # KV past length actually fed (bounded)
        }
        halo_scale = 0.0
        if self._has_halo_graph:
            halo_mode = self._halo_mode_for_chunk()
            if halo_mode == "mean":
                halo_scale = 1.0
            elif halo_mode == "mean_tailgate":
                # tail gate: halo on full-lookahead windows; exact zero pad on truncated tail windows
                # (finish() chunks where the window does not reach a+Q+A), matching wave-11 tiny report
                halo_scale = 0.0 if (T_expected is not None
                                     and (emitted_before + self.core_q + lookahead > T_expected)) else 1.0
            # conv_halo="none" with a halo-capable graph -> 0.0 (bit-exact zero pad)
            feeds["halo_scale"] = np.array(halo_scale, dtype=np.float32)
        feeds.update(self._conv_state)
        feeds.update(self._past_key)
        feeds.update(self._past_value)
        prefix_s = 0.0
        if self.linpos_cache is not None:
            # Default path is unchanged: direct full P_T, then the wave-12 used-prefix trimmer.
            T_rel = 2 * T_total - 1
            want = (1, 8, 128, T_rel) if self.linpos_pretransposed else (1, T_rel, 1024)
            trimmer = self._relpos_trimmer if self._relpos_trim_enabled else None
            lpo = None
            if (self._relpos_single_max and MIN_BIT_EXACT_T_TOTAL <= T_total <= self._relpos_slice_tmax):
                if self._relpos_slice_cache is None:
                    # The only prefix compute in the single-max path.  P_168 (U24/W128)
                    # covers every warmup, ramp, steady, and EOS geometry with T_total >= 8.
                    pmax, prefix_s = self.linpos_cache.get_with_timing(self._relpos_slice_tmax)
                    self._relpos_slice_cache = RelPosSliceCache(pmax, max_entries=4)
                sliced, direct_compute = self._relpos_slice_cache.get_with_status(E, T_total)
                if not direct_compute:
                    lpo = sliced
                    want = (1, 8, 128, T_total + E - 1)
                    trimmer = None  # RelPosSliceCache already returned the contiguous used prefix.
            if lpo is None:
                # Default-off path, plus exact direct fallback for T=6/7 or T_total>T_max.
                lpo, direct_s = self.linpos_cache.get_with_timing(T_total)
                prefix_s += direct_s
            for k in range(NL):
                arr = lpo[k]
                if tuple(arr.shape) != want:
                    raise RuntimeError(
                        f"linear_pos cache layout mismatch at layer {k}: got {arr.shape}, expected {want} "
                        f"(T_total={T_total}, linpos_pt={self.linpos_pretransposed}). Build the session with "
                        f"build_encoder_session(...) so graph and LinPosCache use matching graph_opts.")
                if trimmer is not None:
                    # wave-12: the rel-shift chain only reads the first M = T_total + E - 1 columns
                    # (bit-exact; cached contiguous copy, or arr unchanged when not worth trimming)
                    arr = trimmer.trim_array(arr, T_total, E)
                feeds[f"linear_pos_{k}"] = arr
        t0 = time.perf_counter()
        if self._io_enabled and E >= self.core_q:
            # Full-window (and E >= Q) chunks: conv_state_next_k has width 4 == declared graph output shape,
            # so preallocated output OrtValues pass ORT's IOBinding shape check.
            try:
                d = self._io_run(feeds, E, T_total)
            except Exception as e:  # noqa: BLE001 - safe fallback to plain session.run
                self._io_enabled = False
                self._io_stats["fallback"] += 1
                self._io_fallback_reason = f"{type(e).__name__}: {e}"
                self._io_slots.clear()
                warnings.warn(f"IOBinding failed ({self._io_fallback_reason}); falling back to session.run",
                              RuntimeWarning, stacklevel=2)
                outs = self.session.run(None, feeds)
                self._io_stats["plain_calls"] += 1
                d = dict(zip(self.out_names, outs))
        else:
            # Partial final tail chunk (E < core_q): plain session.run (the short conv_state_next_k
            # [1,1024,<4] output is kept/ignored by the existing tail-chunk handling; IOBinding stays
            # enabled for the next utterance's full-window chunks).
            outs = self.session.run(None, feeds)
            self._io_stats["plain_calls"] += 1
            d = dict(zip(self.out_names, outs))
        enc_s = time.perf_counter() - t0 + prefix_s
        self.linpos_prefix_s += prefix_s
        out = d["outputs"]
        if out.shape != (1, ENC_DIM, E):
            raise RuntimeError(f"encoder outputs shape {out.shape}, expected (1, {ENC_DIM}, {E})")
        if int(d["encoded_lengths"][0]) != E:
            raise RuntimeError(f"encoded_lengths {d['encoded_lengths']} != E={E}")
        frames = np.ascontiguousarray(out[0, :, :core].T)  # [core, 1024] float32
        emitted_after = emitted_before + core
        # Bounded KV cache: keep only the last `keep` frames of (past_len cached + core kept) frames.
        # lo..hi drops both the lookahead KV beyond core and the oldest cached frames beyond W.
        keep = past_len + core
        if self.cache_window is not None and keep > self.cache_window:
            keep = self.cache_window
        lo = past_len + core - keep
        hi = past_len + core
        if not (0 <= lo <= hi <= T_total and keep == hi - lo):
            raise RuntimeError(f"invalid KV slice lo={lo} hi={hi} keep={keep} T_total={T_total}")
        for k in range(NL):
            csn = d[f"conv_state_next_{k}"]
            if csn.shape == (1, ENC_DIM, 4):
                # copy: with IOBinding the returned array aliases a reusable preallocated buffer
                self._conv_state[f"conv_state_{k}"] = np.array(csn, dtype=np.float32, copy=True, order="C")
            else:
                # Partial final chunk (E < Q, last partial encoder frame): the graph's
                # conv_state_next = Slice(conv_in_k, [Q : Q+4]) has fewer than 4 frames
                # (conv_in has 4 + E frames).  As in the verified sweep runner, the previous
                # conv state is kept; this can only happen on the utterance's final chunk
                # (core == remaining frames), so no later call consumes it.
                if not (csn.ndim == 3 and csn.shape[0] == 1 and csn.shape[1] == ENC_DIM):
                    raise RuntimeError(f"conv_state_next_{k} shape {csn.shape}")
                if T_expected is None or emitted_after != T_expected:
                    raise RuntimeError(f"short conv_state_next_{k} shape {csn.shape} outside the final tail chunk "
                                       f"(E={E}, core={core}, emitted={emitted_before}, T_expected={T_expected})")
            pk = d[f"present_key_{k}"]
            pv = d[f"present_value_{k}"]
            if pk.shape != (1, 8, 128, T_total) or pv.shape != (1, 8, T_total, 128):
                raise RuntimeError(f"present KV shape {pk.shape}/{pv.shape}, expected T_total={T_total} at layer {k}")
            self._past_key[f"past_key_{k}"] = np.ascontiguousarray(pk[:, :, :, lo:hi])
            self._past_value[f"past_value_{k}"] = np.ascontiguousarray(pv[:, :, lo:hi, :])
        audio_ready_s = ((end_mel - 1) * MEL_HOP + N_FFT // 2) / float(SAMPLE_RATE)
        rec = ChunkResult(
            chunk=self.n_chunks, frames=frames, core=core, T_new=E, sub_start=sub_start,
            cache_len_before=past_len, cache_len_after=keep, pos_core=pos_core, T_total=T_total,
            window_start_mel=start_mel, window_end_mel=end_mel, window_mel=int(window.shape[1]),
            audio_ready_s=audio_ready_s, masked_frac=float(mask.mean()), enc_s=enc_s,
            emitted_before=emitted_before, emitted_after=emitted_after,
            conv_halo_scale=float(halo_scale))
        self.n_chunks += 1
        self.cache_len = emitted_after     # absolute scheduling position (mel windows)
        self.past_len = keep               # KV frames actually held as past for the next call
        # drop consumed mel history; keep last 8 frames before new pos_core + pending lookahead
        new_start = SUBSAMPLE * emitted_after - SUBSAMPLE
        drop = new_start - self._mel_start
        if drop > 0:
            self._mel = np.ascontiguousarray(self._mel[:, drop:])
            self._mel_start = new_start
        if self._mel.shape[1] >= SUBSAMPLE:
            self._cache8 = np.ascontiguousarray(self._mel[:, :SUBSAMPLE].copy())
        else:
            self._cache8 = np.zeros((N_MELS, SUBSAMPLE), dtype=np.float32)
            if self._mel.shape[1]:
                self._cache8[:, SUBSAMPLE - self._mel.shape[1]:] = self._mel
        del feeds, d
        return rec


# ===========================================================================
# Streaming session: audio -> mel -> normalizer -> encoder -> incremental TDT
# ===========================================================================
@dataclass
class TokenEvent:
    """A newly committed token (append-only) with its audio timing."""
    index: int                 # 0-based token index in the utterance
    frame: int                 # global encoder frame index (core frame)
    token: int                 # vocab id
    piece: str                 # raw sentencepiece piece ('▁' = word boundary)
    t_s: float                 # audio end time of the encoder frame = (frame + 1) * 0.08 s
    lag_s: float               # chunk audio_ready_s - t_s (how far behind the audio clock it commits)
    chunk: int                 # chunk index that emitted it
    chunk_audio_ready_s: float


@dataclass
class StepResult:
    """Returned by ``feed_audio`` / ``feed_mel`` / ``finish``.

    ``text`` is the current effective utterance text (after ``finish()`` with
    ``replaced_provisional=True`` it is the whole-file fallback transcript).
    ``provisional_text`` is the append-only streaming TDT text that was replaced
    (set on the flagged ``finish()`` result); ``collapse_alert`` is the detector
    alert that first fired on this step (for ``finish()``: the session alert,
    whether fired online earlier or by the finish belt).
    """
    tokens: list = field(default_factory=list)   # list[TokenEvent] newly committed (streaming/provisional)
    chunks: list = field(default_factory=list)   # list[ChunkResult] graph calls run
    audio_s: float = 0.0                         # total audio fed via feed_audio so far
    text: str = ""                               # effective text so far (fallback text after replacement)
    collapse_alert: Optional[dict] = None        # alert fired on this step / final alert on finish
    text_source: str = "streaming"               # "streaming" | "fallback_whole" | "final_pass_whole"
    replaced_provisional: bool = False           # True when finish() replaced streaming text with a different refined transcript
    provisional_text: Optional[str] = None       # old streaming text when a whole-file refinement was applied
    fallback_elapsed_s: Optional[float] = None   # whole-file refinement time (mel + single-shot encode + batch TDT)
    collapse_cancelled: bool = False             # True on finish() when a provisional Z1 alert was cancelled (normal blank tail)
    collapse_cancelled_alert: Optional[dict] = None   # the cancelled provisional alert (diagnostics)
    final_pass: Optional[dict] = None            # final-pass gate info (mode/applied/refined/reason/source/...)
    # -- wave-14 online collapse rescue (local rewind + conv-halo; modifies committed tokens in place) --
    rescued: bool = False                        # True when a rescue was applied during this step
    rescue_events: list = field(default_factory=list)  # rescue events applied during this step (latest timeline)
    # -- display-only provisional stream (provisional_enabled=True; never commit) --
    provisional_chunks: list = field(default_factory=list)   # list[ChunkResult] provisional chunks emitted this step
    provisional_tokens: list = field(default_factory=list)   # list[TokenEvent] provisional tokens emitted this step
    provisional_alert: Optional[dict] = None                 # provisional detector alert fired this step (clear dim)
    # -- derived structural view (structure_enabled=True; raw text/tokens untouched) --
    structured_blocks: list = field(default_factory=list)    # stable blocks snapshot after this step
    structured_markdown: str = ""
    structured_tail_raw: str = ""
    structured_version: int = 0

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    @property
    def chunk_token_counts(self) -> list[int]:
        """Tokens emitted per chunk in this step (zero entries = blank-run chunks)."""
        return [len(c.tokens) for c in self.chunks]


class StatefulParakeetSession:
    """End-to-end streaming session on top of :class:`StatefulParakeetEncoder`.

    ``feed_audio(samples)`` accepts raw 16 kHz float audio in any chunk sizes,
    incrementally computes raw 128-mel frames, normalizes them with the
    configured :class:`Normalizer` (``"running"`` causal Welford by default,
    or ``"utterance"`` for parity harnesses; custom ``Normalizer`` instances are
    accepted), feeds the stateful encoder and decodes newly emitted core frames
    with incremental greedy TDT.  Returns newly committed :class:`TokenEvent` s
    and :class:`ChunkResult` s as they commit.

    ``feed_mel(mel_norm)`` bypasses the frontend for pre-normalized mel streams
    (parity with the sweep harness); no raw mel/audio is available in that mode,
    so the collapse detector is inactive and no fallback can run.
    ``finish()`` flushes the mel and the tail chunks; ``reset()`` starts a fresh
    utterance on the same ORT sessions.

    Collapse detector + whole-file fallback (docs/STATEFUL_HARDEN_REPORT.md)
    -------------------------------------------------------------------------
    * Raw 16 kHz audio is buffered for the utterance (float32, ~64 KB/s) and so
      is the raw log-mel history.  Every decoded chunk gets ``raw_mel_max``,
      ``speech_active`` (``raw_mel_max > -12.0``), ``tokens_emitted``,
      ``tokens_cumulative`` and joiner counters; chunks are appended to
      :attr:`chunks` and, if set, passed to ``on_chunk(chunk)``.
    * :attr:`detector` (:class:`CollapseDetector`, Z1 tail-cancelled rule)
      alerts provisionally at the FIRST speech-active zero-token chunk after
      >= 3 prior tokens (alert ``{"chunk", "audio_end_s", "reason":
      "zero_speech_tail_cancelled", "tokens_cumulative", "speech_sec",
      "tail_cancel": True, "state": "provisional"}``).  A later speech-active
      chunk confirms it (``state="confirmed"``, :attr:`collapse_confirmed`);
      if ``finish()`` arrives with no later speech-active chunk the alert is
      cancelled as a normal blank tail (:attr:`collapse_cancelled_alert`,
      ``StepResult.collapse_cancelled=True``) and the finish trailing-rate belt
      is evaluated normally.  A remaining alert (confirmed online or finish
      belt) makes ``finish()`` run the fallback **once**: utterance-normalized
      mel from the buffered raw audio via :func:`mel_frontend`,
      :func:`single_shot_encode` on the same encoder session, :func:`batch_tdt`;
      returns ``text=fallback_text``, ``provisional_text=<old streaming text>``,
      ``replaced_provisional=True``, ``text_source="fallback_whole"``,
      ``collapse_alert``, ``fallback_elapsed_s``.  :attr:`text` / :attr:`raw`
      then return the fallback transcript (replacing, not concatenating, the
      provisional text); :attr:`provisional_text` / :attr:`stream_text` keep
      the streaming text.
    * Final pass (``final_pass="off"|"auto"|"always"|"smart"|"digit"``, default ``"off"``):
      see the module docstring; a collapse-flagged utterance is refined once by
      the fallback and never refined a second time, else auto (duration >= 6.0 s)
      / smart (digits or duration >= 6.0 s) / digit (digits only) / always run the same whole-file code path with ``text_source=
      "final_pass_whole"``.  ``finish(defer_refinement=True)`` + :meth:`apply_pending_refinement`
      split streaming finish from refinement (used by the live server).
    """

    def __init__(self, encoder: StatefulParakeetEncoder, tdt: Union[TDTDecoder, IncrementalTDT], *,
                 normalizer: Union[str, Normalizer] = DEFAULT_NORMALIZER,
                 on_chunk: Optional[Callable[[ChunkResult], None]] = None,
                 provisional_enabled: bool = False,
                 provisional_config: Union[str, StreamConfig, None] = None,
                 on_provisional_chunk: Optional[Callable[[ChunkResult], None]] = None,
                 structure_enabled: bool = False,
                 structure_config: Optional[StructureConfig] = None,
                 final_pass: Union[str, None] = DEFAULT_FINAL_PASS,
                 rescue: Union[str, bool, None] = DEFAULT_RESCUE):
        if not isinstance(encoder, StatefulParakeetEncoder):
            raise TypeError("encoder must be a StatefulParakeetEncoder")
        self.encoder = encoder
        if isinstance(tdt, TDTDecoder):
            self._tdt_decoder: Optional[TDTDecoder] = tdt
            self.tdt = IncrementalTDT(tdt)
        elif isinstance(tdt, IncrementalTDT):
            self._tdt_decoder = None
            self.tdt = tdt
        else:
            raise TypeError("tdt must be a TDTDecoder or IncrementalTDT")
        self.normalizer = make_normalizer(normalizer)
        if isinstance(self.normalizer, RunningNormalizer):
            # align early Welford blocks to U20H/U22H first windows (U24 remains 128/192/256/320)
            self.normalizer.set_encoder_geometry(encoder.core_q, encoder.lookahead)
        self.on_chunk: Optional[Callable[[ChunkResult], None]] = on_chunk
        self.final_pass: str = normalize_final_pass(final_pass)
        # wave-14 online collapse rescue (local rewind + conv-halo). "auto" enables it iff the encoder
        # session carries the conv-halo graph input (from_pretrained adds it by default).
        rescue_req = normalize_rescue(rescue)
        has_halo_graph = bool(getattr(encoder, "_has_halo_graph", False))
        if rescue_req == "auto":
            resolved_rescue = "rewind" if has_halo_graph else "off"
        elif rescue_req == "rewind":
            if not has_halo_graph:
                raise ValueError(
                    "rescue='rewind' requires an encoder session built with the 'conv_halo' graph option "
                    "(e.g. graph_opts=DEFAULT_GRAPH_OPTS + ('conv_halo',) or StatefulParakeetSession.from_pretrained(...))")
            resolved_rescue = "rewind"
        else:
            resolved_rescue = "off"
        self.rescue_mode: str = resolved_rescue
        self._rescue_enabled = (resolved_rescue == "rewind")
        if self._rescue_enabled:
            encoder.set_chunk_halo_policy(self._rescue_halo_policy)
        # committed collapse detector: Z1 tail-cancelled rule (alert at first speech-active zero-token chunk,
        # cancelled at finish if no later speech-active chunk confirms it).
        self.detector = CollapseDetector()
        # -- optional display-only provisional stream (default off: exact legacy path) ----
        if not isinstance(provisional_enabled, bool):
            raise TypeError(f"provisional_enabled must be a bool, got {type(provisional_enabled).__name__}")
        self._provisional_enabled = provisional_enabled
        self._provisional_cfg: Optional[StreamConfig] = None
        self._provisional_encoder: Optional[StatefulParakeetEncoder] = None
        self._provisional_tdt: Optional[IncrementalTDT] = None
        self.provisional_detector: Optional[CollapseDetector] = None
        self.on_provisional_chunk: Optional[Callable[[ChunkResult], None]] = on_provisional_chunk
        if provisional_enabled:
            cfg = get_provisional_config(provisional_config if provisional_config is not None
                                         else DEFAULT_PROVISIONAL_CONFIG)
            if cfg.core_q != encoder.core_q:
                raise ValueError(
                    f"provisional config {cfg.name!r} has core_q={cfg.core_q} but the encoder session was built for "
                    f"core_q={encoder.core_q}; provisional and committed streams must share the Q={encoder.core_q} grid")
            if cfg.mask_mode != "chunk_full":
                raise ValueError(f"provisional config {cfg.name!r} must use mask_mode='chunk_full', "
                                 f"got {cfg.mask_mode!r}")
            if self._tdt_decoder is None:
                raise ValueError("provisional streaming requires a TDTDecoder (the session needs a second "
                                 "IncrementalTDT sharing the stateless decoder/joiner); pass tdt=TDTDecoder(...)")
            # second encoder on the SAME ORT session (no extra session/graph); the A=8
            # experimental-lookahead warning is expected here and suppressed.
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    self._provisional_encoder = StatefulParakeetEncoder(
                        encoder.session, core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache,
                        cache_window=cfg.cache_window, mask_mode=cfg.mask_mode,
                        hide_lookahead_keys=cfg.hide_lookahead_keys, conv_halo=encoder.conv_halo)
            except ValueError as e:
                hint = ""
                graph_opts = getattr(encoder.session, "_frost_graph_opts", None)
                if graph_opts is not None and "nomask" in tuple(graph_opts):
                    hint = (" (the session was built with the 'nomask' graph option; M8 hides lookahead keys so its "
                            "attention mask is non-trivial - build the session with "
                            "graph_opts=('linpos_cache', 'linpos_pt', 'dw_exact', 'pre_nomask') instead, or use "
                            "provisional_config='U8')")
                raise ValueError(f"provisional config {cfg.name!r} cannot use this encoder session: {e}{hint}") from e
            self._provisional_cfg = cfg
            self._provisional_tdt = IncrementalTDT(self._tdt_decoder)
            # Display-only provisional detector keeps the legacy Z_K2 rule (2 consecutive speech-active
            # zero-token chunks, no tail-cancel): the provisional stream is never flushed at finish, so a
            # single blank tail chunk must not abort the dim display.
            self.provisional_detector = CollapseDetector(DetectorConfig(tail_cancel=False))
        elif provisional_config is not None:
            get_provisional_config(provisional_config)   # validate explicit config even when disabled
        # -- optional derived structural view over committed tokens (default off) ---------
        self._structure_enabled = bool(structure_enabled)
        self._structure_config: StructureConfig = structure_config or StructureConfig()
        self._structure_view: Optional[StreamingStructuredView] = (
            StreamingStructuredView(self._structure_config) if self._structure_enabled else None)
        self._structure_cache: Optional[dict] = None
        self._mel = StreamingLogMel()
        self.reset()

    @classmethod
    def from_pretrained(cls, config: Union[str, StreamConfig] = DEFAULT_CONFIG, *,
                        normalizer: Union[str, Normalizer] = DEFAULT_NORMALIZER, threads: int = 2,
                        model_dir: Union[str, Path, None] = None, cache_dir: Union[str, Path, None] = None,
                        verbose: bool = False, check: bool = True, arena: bool = True,
                        on_chunk: Optional[Callable[[ChunkResult], None]] = None,
                        graph_opts=DEFAULT_GRAPH_OPTS,
                        provisional_enabled: bool = False,
                        provisional_config: Union[str, StreamConfig, None] = None,
                        on_provisional_chunk: Optional[Callable[[ChunkResult], None]] = None,
                        structure_enabled: bool = False,
                        structure_config: Optional[StructureConfig] = None,
                        final_pass: Union[str, None] = DEFAULT_FINAL_PASS,
                        conv_halo: Optional[str] = None,
                        rescue: Union[str, bool, None] = DEFAULT_RESCUE) -> "StatefulParakeetSession":
        """Build patched encoder + TDT sessions (heavy; one per process recommended).

        Default config is the fixed ``U24`` (Q=16, A=24, L=128, W=128).  Choosing
        the legacy experimental ``U16`` emits a reliability warning.
        ``graph_opts`` defaults to :data:`DEFAULT_GRAPH_OPTS` (bit-exact optimized
        graph); pass ``None`` / ``False`` / ``()`` for the unoptimized reference
        graph, or e.g. ``("linpos_cache", "linpos_pt", "dw_exact", "pre_nomask")`` for configurations whose
        attention mask can be non-trivial.  NOTE: ``provisional_enabled=True``
        with the default ``M8`` provisional config needs a mask-capable graph
        (its hidden lookahead keys make the attention mask non-trivial), so pass
        ``graph_opts=("linpos_cache", "linpos_pt", "dw_exact", "pre_nomask")``;
        ``provisional_config="U8"`` also works on the default ``nomask`` graph.

        ``conv_halo`` selects the wave-11 conv right-edge halo mode
        (``none`` | ``mean`` | ``mean_tailgate``; None -> the StreamConfig's
        ``conv_halo``, default ``none``).  When non-``none`` the ``conv_halo``
        graph option is added automatically if missing (adds one scalar input
        ``halo_scale``; 102 input graph with linpos_cache).

        ``rescue`` selects the wave-14 online collapse rescue (``auto`` |
        ``off`` | ``rewind``; default ``auto``).  With ``auto``/``rewind`` the
        ``conv_halo`` graph option is added automatically when ``dw_exact`` is
        available, and a confirmed streaming collapse is recovered by restoring
        the snapshot 2 chunks before the first zero chunk and replaying the
        already-received normalized mel with mean conv-halo for the rest of the
        utterance (with a one-step deeper escalation if the replay still emits
        3+ consecutive speech-active zero chunks).  The streaming text is then
        final with no whole-file fallback; ``stream_text`` is the rescued
        committed timeline.  ``rescue='off'`` disables the rewind machinery.
        """
        cfg = get_stream_config(config)
        if cfg.experimental and cfg.lookahead >= MIN_SAFE_LOOKAHEAD:
            warnings.warn(f"config {cfg.name} is experimental/unreliable: {cfg.notes}", UserWarning, stacklevel=2)
        halo_mode = normalize_halo_mode(cfg.conv_halo if conv_halo is None else conv_halo)
        chunk0_halo = (None if cfg.chunk0_conv_halo is None
                       else normalize_halo_mode(cfg.chunk0_conv_halo))
        rescue_req = normalize_rescue(rescue)
        gopts = _normalize_graph_opts(graph_opts)
        if ((halo_mode != "none" or chunk0_halo not in (None, "none"))
                and "conv_halo" not in gopts):
            gopts = _normalize_graph_opts(tuple(gopts) + ("conv_halo",))
        # wave-14: rescue='rewind' (and the default 'auto') needs the conv-halo graph input so a triggered
        # chunk can feed halo_scale=1.0; halo_scale=0.0 remains bit-exact zero-pad U24.  The transform
        # requires dw_exact (it rewrites the post-dw Pad node); reference graphs without dw_exact cannot
        # carry it, so 'auto' resolves to off there and explicit 'rewind' raises.
        if rescue_req in ("auto", "rewind") and "conv_halo" not in gopts and "dw_exact" in gopts:
            gopts = _normalize_graph_opts(tuple(gopts) + ("conv_halo",))
        if rescue_req == "rewind" and "conv_halo" not in gopts:
            raise ValueError(
                "rescue='rewind' requires the 'conv_halo' graph option (needs dw_exact-enabled graph_opts, "
                "e.g. the default graph_opts or linpos_cache+linpos_pt+dw_exact+pre_nomask)")
        paths = resolve_model_paths(model_dir)
        sess = build_encoder_session(paths.encoder, lookahead_q=cfg.core_q, threads=threads, arena=arena,
                                     cache_dir=cache_dir, verbose=verbose, check=check, graph_opts=gopts)
        tdt = TDTDecoder(paths.model_dir, threads=threads, decoder=paths.decoder, joiner=paths.joiner,
                         tokens=paths.tokens)
        encoder = StatefulParakeetEncoder(
            sess, core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache,
            cache_window=cfg.cache_window, mask_mode=cfg.mask_mode,
            hide_lookahead_keys=cfg.hide_lookahead_keys, conv_halo=halo_mode,
            chunk0_lookahead=cfg.chunk0_lookahead, chunk0_conv_halo=chunk0_halo)
        return cls(encoder, tdt, normalizer=normalizer, on_chunk=on_chunk,
                   provisional_enabled=provisional_enabled, provisional_config=provisional_config,
                   on_provisional_chunk=on_provisional_chunk,
                   structure_enabled=structure_enabled, structure_config=structure_config,
                   final_pass=final_pass, rescue=rescue_req)

    # -- state ---------------------------------------------------------------
    def reset(self) -> None:
        """Reset encoder caches, mel/normalizer statistics, TDT predictor state, detector and fallback.

        Also resets the optional provisional encoder / incremental TDT / provisional
        detector / alert/abort flags and the derived structure view.
        """
        self.encoder.reset()
        if self._provisional_encoder is not None:
            self._provisional_encoder.reset()
            self._provisional_tdt.reset()
            self.provisional_detector.reset()
        self._mel.reset()
        self.normalizer.reset()
        self.tdt.reset()
        self.detector.reset()
        self._audio_buf: list[np.ndarray] = []              # ALL raw 16 kHz audio of the utterance (for fallback)
        self._raw_mel = np.zeros((N_MELS, 0), dtype=np.float32)  # raw log-mel history (detector speech gate)
        self.audio_s = 0.0
        self.tokens: list[TokenEvent] = []
        self._chunks: list[ChunkResult] = []
        self._collapse_alert: Optional[dict] = None
        self._collapse_cancelled_alert: Optional[dict] = None
        self._step_alert: Optional[dict] = None
        self._fallback_text: Optional[str] = None
        self._fallback_raw: Optional[str] = None
        self._fallback_source: Optional[str] = None    # "fallback_whole" | "final_pass_whole"
        self._fallback_trace: Optional[list] = None    # timed refined token trace (for rebuilt structure)
        self._fallback_elapsed_s: Optional[float] = None
        self._fallback_stats: Optional[dict] = None
        self._final_pass_info: Optional[dict] = None
        self._final_pass_changed: Optional[bool] = None
        self._pending_refinement = False
        self._pending_refinement_reason: Optional[str] = None
        self._finished = False
        self._mode: Optional[str] = None   # "audio" | "mel"
        self._finishing = False
        # wave-14 online collapse rescue state (snapshots + normalized-mel history + escalation pins)
        self._rescue_hist = np.zeros((N_MELS, 0), dtype=np.float32)  # all normalized mel frames received
        self._rescue_snaps: "OrderedDict[int, dict]" = OrderedDict()  # recent pre-chunk snapshots (ring)
        self._rescue_events: list[dict] = []
        self._rescue_count = 0
        self._rescue_active_from = 0
        self._rescue_rest_halo = False
        self._rescue_suppress_z1 = False
        self._rescue_confirm_handled = False
        self._rescue_pending: Optional[dict] = None
        self._rescue_deep_snap: Optional[dict] = None
        self._rescue_deep_target: Optional[int] = None
        self._rescue_esc_armed = False
        self._step_rewind_min_tokens: Optional[int] = None
        self._step_rewind_min_chunks: Optional[int] = None
        # display-only provisional stream state
        self._provisional_chunks: list[ChunkResult] = []
        self._provisional_tokens: list[TokenEvent] = []
        self._provisional_alert: Optional[dict] = None
        self._provisional_step_alert: Optional[dict] = None
        self._provisional_aborted = False
        self._provisional_abort_reason: Optional[str] = None
        # derived structural view state
        if self._structure_view is not None:
            self._structure_view = StreamingStructuredView(self._structure_config)
        self._structure_cache = None

    @property
    def chunks(self) -> list[ChunkResult]:
        """All decoded chunks of the current utterance (in order; tokens + detector signals attached)."""
        return list(self._chunks)

    @property
    def chunk_token_counts(self) -> list[int]:
        """Tokens emitted per chunk so far (0 entries flag blank-run chunks)."""
        return [len(c.tokens) for c in self._chunks]

    @property
    def collapse_flagged(self) -> bool:
        """True once the collapse detector (online rule or finish belt) has flagged this utterance."""
        return self._collapse_alert is not None

    @property
    def collapse_alert(self) -> Optional[dict]:
        """Copy of the detector alert dict, or None."""
        return dict(self._collapse_alert) if self._collapse_alert is not None else None

    @property
    def collapse_confirmed(self) -> bool:
        """True when the committed detector's Z1 alert was confirmed by a later speech-active chunk."""
        return bool(self.detector.confirmed and self.detector.alert is not None)

    @property
    def collapse_cancelled_alert(self) -> Optional[dict]:
        """Copy of a provisional Z1 alert that was cancelled at finish() (normal blank tail), or None."""
        return dict(self._collapse_cancelled_alert) if self._collapse_cancelled_alert is not None else None

    @property
    def text(self) -> str:
        """Effective utterance text: refined whole-file transcript once adopted, else streaming text so far."""
        return self._fallback_text if self._fallback_text is not None else self.tdt.text

    @property
    def raw(self) -> str:
        """Effective raw sentencepiece pieces (refined whole-file after adoption, else streaming)."""
        return self._fallback_raw if self._fallback_raw is not None else self.tdt.raw

    @property
    def provisional_text(self) -> str:
        """Append-only streaming TDT text (kept even when finish() replaces it with a whole-file transcript)."""
        return self.tdt.text

    @property
    def stream_text(self) -> str:
        """Alias of :attr:`provisional_text`: the append-only committed streaming text."""
        return self.tdt.text

    @property
    def stream_raw(self) -> str:
        """Raw sentencepiece pieces of the committed streaming pass."""
        return self.tdt.raw

    @property
    def text_source(self) -> str:
        """``"streaming"``, ``"fallback_whole"`` (collapse fallback) or ``"final_pass_whole"`` (final pass)."""
        if self._fallback_text is not None and self._fallback_source:
            return self._fallback_source
        return "streaming"

    @property
    def replaced_provisional(self) -> bool:
        """True iff a whole-file transcript replaced the streaming text with different content.

        Collapse fallback always reports True (it replaces the provisional text); the final pass reports
        True only when the refined text/raw differs from the streaming text (see :attr:`final_pass_changed`).
        """
        if self._fallback_text is None:
            return False
        if self._fallback_source == "fallback_whole":
            return True
        return bool(self._final_pass_changed)

    @property
    def final_pass_applied(self) -> bool:
        """True iff the final-pass toggle ran whole-file refinement (not the collapse fallback)."""
        return bool(self._fallback_text is not None and self._fallback_source == "final_pass_whole")

    @property
    def final_pass_changed(self) -> Optional[bool]:
        """Whether the refined transcript differs from the streaming transcript (None if not refined)."""
        return self._final_pass_changed

    @property
    def refinement_pending(self) -> bool:
        """True after ``finish(defer_refinement=True)`` when a whole-file refinement still has to run."""
        return bool(self._pending_refinement)

    @property
    def pending_refinement_reason(self) -> Optional[str]:
        return self._pending_refinement_reason

    @property
    def final_pass_stats(self) -> Optional[dict]:
        """Final-pass gate/provenance info (mode, applied, refined, reason, source, changed, elapsed_s...)."""
        return copy.deepcopy(self._final_pass_info) if self._final_pass_info is not None else None

    @property
    def fallback_elapsed_s(self) -> Optional[float]:
        return self._fallback_elapsed_s

    @property
    def fallback_stats(self) -> Optional[dict]:
        return dict(self._fallback_stats) if self._fallback_stats is not None else None

    @property
    def pieces(self) -> list[str]:
        return list(self.tdt.pieces)

    @property
    def trace(self) -> list[dict]:
        return self.tdt.trace

    @property
    def finished(self) -> bool:
        return self._finished

    # -- wave-14 online collapse rescue: properties + helpers --------------------
    @property
    def rescue_enabled(self) -> bool:
        """True when the session replays confirmed collapses locally (rescue='rewind' resolved)."""
        return bool(self._rescue_enabled)

    @property
    def rescued(self) -> bool:
        """True when at least one local rewind rescue ran on the current utterance."""
        return bool(self._rescue_events)

    @property
    def rescue_count(self) -> int:
        """Number of local rewind rescues applied to the current utterance (0, 1 or 2)."""
        return int(self._rescue_count)

    @property
    def rescue_events(self) -> list[dict]:
        """Copies of the rescue event dicts applied to the current utterance (in order)."""
        return [copy.deepcopy(e) for e in self._rescue_events]

    def _rescue_halo_policy(self, ci: int) -> Optional[str]:
        """Encoder per-chunk halo policy: mean halo on replayed/quarantined chunks after a rescue."""
        if not self._rescue_enabled:
            return None
        if self._rescue_count > 0 and int(ci) >= int(self._rescue_active_from):
            return RESCUE_QUARANTINE_MODE
        return None

    def _rescue_find_snap(self, key_le: int) -> Optional[dict]:
        """Latest retained snapshot with snapshot key <= key_le (None if none retained)."""
        best = None
        for k in self._rescue_snaps:
            if int(k) <= int(key_le) and (best is None or int(k) > int(best)):
                best = int(k)
        return None if best is None else self._rescue_snaps[best]

    def _rescue_capture_snapshot(self, ci: int) -> None:
        """Capture encoder + TDT + detector + session-position state before chunk ``ci`` runs."""
        if not self._rescue_enabled:
            return
        snap = {
            "key": int(ci), "enc": self.encoder.snapshot_state(), "tdt": self.tdt.snapshot_state(),
            "detector": self.detector.snapshot_state(),
            "n_tokens": len(self.tokens), "n_chunks": len(self._chunks),
            "collapse_alert": copy.deepcopy(self._collapse_alert),
            "collapse_cancelled_alert": copy.deepcopy(self._collapse_cancelled_alert),
        }
        self._rescue_snaps[int(ci)] = snap
        while len(self._rescue_snaps) > RESCUE_SNAPSHOT_KEEP:
            self._rescue_snaps.popitem(last=False)

    def _rescue_apply(self, snap: dict, *, source: str, fz: int, alert_chunk: int) -> None:
        """Restore snapshot ``snap`` and arm mean-halo quarantine for the replay (+ optional escalation)."""
        key = int(snap["key"])
        # keep/pin the deep escalation snapshot for a first rescue before the ring is cleared
        if self._rescue_count == 0:
            if self._rescue_pending is not None and self._rescue_pending.get("snap_deep") is not None:
                self._rescue_deep_snap = self._rescue_pending["snap_deep"]
                self._rescue_deep_target = int(self._rescue_deep_snap["key"])
            else:
                deep_target = max(0, int(fz) - RESCUE_DEEP_REWIND_BACK)
                sn = self._rescue_find_snap(deep_target)
                self._rescue_deep_snap = sn
                self._rescue_deep_target = (int(sn["key"]) if sn is not None else None)
        # restore streaming state
        self.encoder.restore_state(snap["enc"])
        self.tdt.restore_state(snap["tdt"])
        self.detector.restore_state(snap["detector"])
        del self.tokens[int(snap["n_tokens"]):]
        del self._chunks[int(snap["n_chunks"]):]
        self._collapse_alert = copy.deepcopy(snap.get("collapse_alert"))
        self._collapse_cancelled_alert = copy.deepcopy(snap.get("collapse_cancelled_alert"))
        self._step_alert = None
        # rebuild derived structure view from the rolled-back token list (if enabled)
        if self._structure_view is not None:
            v = StreamingStructuredView(self._structure_config)
            if self.tokens:
                v.append_tokens(list(self.tokens))
            self._structure_view = v
            self._structure_cache = None
        # display-only provisional stream cannot be reconciled with a retracted committed stream: abort it
        if self._provisional_enabled:
            self._provisional_aborted = True
            self._provisional_abort_reason = "committed_rescue"
            self._provisional_step_alert = None
        # arm quarantine from the restored chunk onward (halo_scale=1.0 for the rest of the utterance)
        self._rescue_count += 1
        self._rescue_active_from = key
        self._rescue_rest_halo = True
        self._rescue_suppress_z1 = True
        self._rescue_confirm_handled = True
        self._rescue_pending = None
        self._rescue_snaps.clear()
        self._rescue_esc_armed = bool(self._rescue_count == 1 and self._rescue_deep_snap is not None)
        if self._step_rewind_min_tokens is not None:
            self._step_rewind_min_tokens = min(int(self._step_rewind_min_tokens), int(snap["n_tokens"]))
        if self._step_rewind_min_chunks is not None:
            self._step_rewind_min_chunks = min(int(self._step_rewind_min_chunks), int(snap["n_chunks"]))
        ev = {
            "rescue_index": int(self._rescue_count), "source": str(source),
            "alert_chunk": int(alert_chunk), "first_zero": int(fz), "rewind_to": key,
            "quarantine_mode": RESCUE_QUARANTINE_MODE, "quarantine_chunks": None,
            "n_tokens_at_rewind": int(snap["n_tokens"]), "n_chunks_at_rewind": int(snap["n_chunks"]),
            "deep_target": (None if self._rescue_deep_target is None else int(self._rescue_deep_target)),
            "deep_rewind_to": (None if self._rescue_deep_snap is None else int(self._rescue_deep_snap["key"])),
        }
        self._rescue_events.append(ev)

    def _rescue_after_chunk(self, ch) -> bool:
        """Online rescue trigger state machine, called after each committed chunk is decoded.

        Returns True when a rescue restored an earlier snapshot (caller stops processing the stale
        chunk batch and lets the driver replay from the restored state).
        """
        if not self._rescue_enabled:
            return False
        det = self.detector
        # -- first rescue: confirmed Z1 alert (first speech-active zero chunk + a later speech-active chunk)
        if self._rescue_count == 0 and not self._rescue_suppress_z1:
            alert = det.alert
            if (alert is not None and alert.get("tail_cancel") and not det.confirmed
                    and self._rescue_pending is None):
                fz = int(alert.get("chunk", -1))
                if fz >= 0:
                    t0 = max(0, fz - RESCUE_REWIND_BACK)
                    deep = max(0, fz - RESCUE_DEEP_REWIND_BACK)
                    # pin references to both snapshots now (they may leave the ring before confirmation)
                    self._rescue_pending = {
                        "fz": fz, "t0": t0, "deep": deep,
                        "snap_t0": self._rescue_find_snap(t0), "snap_deep": self._rescue_find_snap(deep),
                    }
            if (self._rescue_pending is not None and det.confirmed and not self._rescue_confirm_handled
                    and alert is not None and alert.get("tail_cancel")):
                fz = int(self._rescue_pending["fz"])
                snap = self._rescue_pending.get("snap_t0")
                if snap is None:
                    snap = self._rescue_find_snap(max(0, fz - RESCUE_REWIND_BACK))
                if snap is not None:
                    self._rescue_apply(snap, source="z1_confirm", fz=fz, alert_chunk=int(getattr(ch, "chunk", -1)))
                    return True
                # cannot rewind (snapshot evicted): leave the confirmed Z1 alert in place -> fallback backup
                self._rescue_pending = None
                self._rescue_confirm_handled = True
        # -- escalation (second rescue) during a replay that still shows a sustained zero run
        if self._rescue_count == 1 and self._rescue_esc_armed:
            run = 0
            run_start = None
            for c in reversed(self._chunks):
                if int(c.chunk) < int(self._rescue_active_from):
                    break
                if bool(c.speech_active) and len(c.tokens) == 0:
                    run += 1
                    run_start = int(c.chunk)
                else:
                    break
            if run >= RESCUE_ESCALATE_ZERO_RUN:
                snap = self._rescue_deep_snap
                if snap is None:
                    target = max(0, int(run_start) - RESCUE_DEEP_REWIND_BACK)
                    snap = self._rescue_find_snap(target)
                if snap is not None:
                    self._rescue_esc_armed = False
                    self._rescue_apply(snap, source="z1_escalate", fz=int(run_start),
                                       alert_chunk=int(getattr(ch, "chunk", -1)))
                    return True
        return False

    def _rescue_validate_final(self) -> tuple[bool, str]:
        """Post-rescue acceptance check on the final (replayed) chunk timeline.

        Returns ``(ok, fail_reason)``.  A rescued timeline is accepted unless it still shows hard
        collapse evidence: >=2 trailing speech-active zero-token chunks, a failing finish rate belt
        (last FIN_W chunks), or no chunks/tokens at all.  Interior zero chunks that later recover
        (e.g. a single blank chunk inside normal speech) are accepted once the first rescue ran.
        """
        chunks = self._chunks
        if not chunks:
            return False, "no_chunks"
        trail = 0
        for c in reversed(chunks):
            if bool(c.speech_active) and len(c.tokens) == 0:
                trail += 1
            else:
                break
        if trail >= 2:
            return False, f"trailing_zero_run_{trail}"
        win = chunks[-FIN_W:] if FIN_W > 0 else []
        speech_win_s = sum(float(c.core) * FRAME_S for c in win if c.speech_active)
        tok_w = sum(len(c.tokens) for c in win)
        if speech_win_s >= FIN_MIN_SPEECH_S and (tok_w / speech_win_s) < FIN_RATE:
            return False, f"finish_rate_W{FIN_W}<{FIN_RATE}"
        if len(self.tokens) == 0:
            return False, "zero_tokens"
        return True, ""

    # -- display-only provisional stream properties ---------------------------
    @property
    def provisional_active(self) -> bool:
        """True when the provisional display stream can run: enabled, causal normalizer, audio mode,
        not aborted (provisional or committed collapse alert), not finished."""
        return bool(self._provisional_enabled and self._provisional_cfg is not None
                    and self.normalizer.causal and self._mode == "audio"
                    and not self._provisional_aborted and not self._finished)

    @property
    def provisional_config(self) -> Optional[StreamConfig]:
        """Resolved provisional :class:`StreamConfig` when enabled, else ``None``."""
        return self._provisional_cfg if self._provisional_enabled else None

    @property
    def provisional_chunks(self) -> list[ChunkResult]:
        """All display-only provisional chunks emitted during feed steps of this utterance (never tail)."""
        return list(self._provisional_chunks)

    @property
    def provisional_tokens(self) -> list[TokenEvent]:
        """All display-only provisional tokens emitted during feed steps (same Q=16 frame grid as committed)."""
        return list(self._provisional_tokens)

    @property
    def provisional_stream_text(self) -> str:
        """TDT text of the emitted feed-phase provisional tokens (debug/stats; never part of ``text``)."""
        return self._provisional_tdt.text if self._provisional_tdt is not None else ""

    @property
    def provisional_collapse_flagged(self) -> bool:
        """True once the provisional-only collapse detector has alerted on this utterance."""
        return self._provisional_alert is not None

    @property
    def provisional_collapse_alert(self) -> Optional[dict]:
        """Copy of the provisional detector alert dict, or ``None``."""
        return dict(self._provisional_alert) if self._provisional_alert is not None else None

    @property
    def provisional_aborted(self) -> bool:
        """True when provisional compute stopped for this utterance (provisional alert or committed collapse)."""
        return bool(self._provisional_aborted)

    @property
    def provisional_abort_reason(self) -> Optional[str]:
        return self._provisional_abort_reason

    def _provisional_stats(self) -> Optional[dict]:
        if not self._provisional_enabled:
            return None
        chunks = self._provisional_chunks
        enc_s = float(sum(c.enc_s for c in chunks))
        dec_s = float(sum(c.dec_s for c in chunks))
        ms = [((c.enc_s + c.dec_s) * 1000.0) for c in chunks]
        audio_s = float(self.audio_s)
        return {
            "config": self._provisional_cfg.name if self._provisional_cfg is not None else None,
            "enabled": True,
            "active": self.provisional_active,
            "aborted": bool(self._provisional_aborted),
            "abort_reason": self._provisional_abort_reason,
            "flagged": bool(self._provisional_alert is not None),
            "alert": dict(self._provisional_alert) if self._provisional_alert is not None else None,
            "feed_chunks": len(chunks),
            "feed_tokens": len(self._provisional_tokens),
            "chunk_n_tokens": [len(c.tokens) for c in chunks],
            "zero_token_chunks": sum(1 for c in chunks if len(c.tokens) == 0),
            "enc_s": round(enc_s, 4),
            "dec_s": round(dec_s, 4),
            "enc_rtf": round(enc_s / audio_s, 4) if audio_s > 0 else None,
            "chunk_ms_mean": round(float(np.mean(ms)), 1) if ms else 0.0,
            "chunk_ms_p95": round(float(np.percentile(ms, 95)), 1) if ms else 0.0,
        }

    @property
    def provisional_stats(self) -> Optional[dict]:
        """Compact provisional-stream stats for CLI/live summaries (``None`` when disabled)."""
        return self._provisional_stats()

    # -- derived structural view properties (structure_enabled=True) ---------
    @property
    def structure_enabled(self) -> bool:
        return self._structure_enabled

    def _structure_snapshot(self) -> Optional[dict]:
        v = self._structure_view
        if v is None:
            return None
        if self._structure_cache is None or self._structure_cache.get("version") != v.version:
            self._structure_cache = v.snapshot()
        return self._structure_cache

    def _structure_fields(self) -> tuple:
        snap = self._structure_snapshot()
        if snap is None:
            return [], "", "", 0
        return snap["blocks"], snap["markdown"], snap["tail_raw"], snap["version"]

    @property
    def structured(self) -> Optional[dict]:
        """Copy of the current structure snapshot (``None`` when structure is disabled)."""
        snap = self._structure_snapshot()
        return None if snap is None else copy.deepcopy(snap)

    @property
    def structure_blocks(self) -> list:
        snap = self._structure_snapshot()
        return [] if snap is None else snap["blocks"]

    @property
    def structure_markdown(self) -> str:
        snap = self._structure_snapshot()
        return "" if snap is None else snap["markdown"]

    @property
    def structure_tail_raw(self) -> str:
        snap = self._structure_snapshot()
        return "" if snap is None else snap["tail_raw"]

    @property
    def structure_version(self) -> int:
        snap = self._structure_snapshot()
        return 0 if snap is None else int(snap["version"])

    def structure_exports(self) -> Optional[dict]:
        """Export bundle ``{'txt','md','srt','vtt','json'}`` of the current blocks (``None`` if disabled)."""
        snap = self._structure_snapshot()
        if snap is None:
            return None
        return exports_from_blocks(snap["blocks"])

    # -- feeding -------------------------------------------------------------
    def feed_audio(self, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> StepResult:
        """Feed raw 16 kHz float audio samples; returns newly committed tokens/chunks (+ alert)."""
        if self._finished:
            raise RuntimeError("session is finished; call reset() for a new utterance")
        if int(sample_rate) != SAMPLE_RATE:
            raise ValueError(f"feed_audio expects 16 kHz audio, got sample_rate={sample_rate} (resample first)")
        if self._mode == "mel":
            raise RuntimeError("cannot mix feed_mel() and feed_audio() within one utterance")
        self._mode = "audio"
        self._step_alert = None
        self._provisional_step_alert = None
        x = np.asarray(samples, dtype=np.float32).ravel()
        if x.size == 0:
            return StepResult(audio_s=self.audio_s, text=self.text)
        self.audio_s += x.size / float(SAMPLE_RATE)
        self._audio_buf.append(x)          # always buffered (float32, ~64 KB/s): needed by the fallback
        if not self.normalizer.causal:
            # utterance normalization needs the whole utterance: buffer audio until finish()
            return StepResult(audio_s=self.audio_s, text=self.text)
        raw = self._mel.process(x)
        return self._process_raw(raw)

    def feed_mel(self, mel_norm: np.ndarray) -> StepResult:
        """Feed already-normalized mel frames ``[128, n]`` (harness / parity path; detector inactive)."""
        if self._finished:
            raise RuntimeError("session is finished; call reset() for a new utterance")
        if self._mode == "audio":
            raise RuntimeError("cannot mix feed_audio() and feed_mel() within one utterance")
        self._mode = "mel"
        self._step_alert = None
        self._provisional_step_alert = None
        mel = np.asarray(mel_norm, dtype=np.float32)
        if mel.ndim != 2 or mel.shape[0] != N_MELS:
            raise ValueError(f"mel_norm must be [128, n], got {mel.shape}")
        return self._feed_normalized(mel)

    def _process_raw(self, raw: np.ndarray) -> StepResult:
        if raw.shape[1] == 0:
            return StepResult(audio_s=self.audio_s, text=self.text)
        raw = np.ascontiguousarray(raw, dtype=np.float32)
        if self._raw_mel.size == 0:
            self._raw_mel = raw
        else:
            self._raw_mel = np.ascontiguousarray(np.concatenate([self._raw_mel, raw], axis=1))
        mel_norm = self.normalizer.update(raw)
        if mel_norm.ndim != 2 or mel_norm.shape[0] != N_MELS:
            raise RuntimeError(f"normalizer returned {mel_norm.shape} for input {raw.shape}")
        # block-causal RunningNormalizer buffers a partial block and returns only completed
        # blocks (possibly 0 frames or, across calls, more frames than this raw chunk);
        # legacy/custom normalizers return exactly raw.shape.
        return self._feed_normalized(mel_norm)

    def _rescue_hist_append(self, mel_norm: np.ndarray) -> None:
        """Append newly normalized mel frames to the utterance rescue history."""
        if mel_norm.shape[1] == 0:
            return
        m = np.ascontiguousarray(mel_norm, dtype=np.float32)
        self._rescue_hist = (m if self._rescue_hist.size == 0
                             else np.ascontiguousarray(np.concatenate([self._rescue_hist, m], axis=1)))

    def _rescue_process_chunks(self, chunks) -> None:
        """Decode produced chunk(s) and run the rescue state machine after each one."""
        for ch in chunks:
            self._decode_chunks([ch])
            if self._rescue_enabled and self._mode == "audio":
                if self._rescue_after_chunk(ch):
                    break   # snapshot restored; remaining chunks (if any) belong to the abandoned timeline

    def _rescue_drive_available(self) -> None:
        """Drive full-window encoder chunks one at a time from the utterance normalized-mel history.

        At most one chunk is run per call (feeding the exact slice up to the full-window boundary
        ``8*(cache_len + Q + A)``), with a pre-chunk snapshot captured for rescue.  After a rescue
        restores an earlier snapshot, ``encoder.n_mel`` steps back and the loop replays the
        already-received normalized frames with the halo policy active.
        """
        enc = self.encoder
        hist = self._rescue_hist
        Q = int(enc.core_q)
        while not enc._finished:
            A = enc._lookahead_for_chunk()
            total = int(hist.shape[1])
            need_end = SUBSAMPLE * (int(enc.cache_len) + Q + A)
            if enc._full_window_ready():
                block = np.zeros((N_MELS, 0), dtype=np.float32)
                will_chunk = True
            else:
                n_mel = int(enc.n_mel)
                if total <= n_mel:
                    break
                feed_end = min(total, need_end)
                if feed_end <= n_mel:
                    break
                block = hist[:, n_mel:feed_end]
                will_chunk = bool(feed_end >= need_end)
            ci = int(enc.n_chunks)
            if will_chunk:
                self._rescue_capture_snapshot(ci)
            chunks = enc.feed_mel(block)
            if not chunks:
                break   # fed partial lookahead frames; wait for more audio
            self._rescue_process_chunks(chunks)

    def _rescue_finish_tail(self) -> None:
        """Emit tail chunks one at a time (with snapshots/rescue) at finish(); replays if rewound."""
        enc = self.encoder
        while not enc._finished:
            self._rescue_drive_available()
            if enc._finished:
                break
            ci = int(enc.n_chunks)
            self._rescue_capture_snapshot(ci)
            chunks = enc.finish(max_chunks=1)
            if chunks:
                self._rescue_process_chunks(chunks)
            elif not enc._finished:
                raise RuntimeError("encoder tail loop stalled without producing a chunk")

    def _feed_normalized(self, mel_norm: np.ndarray) -> StepResult:
        if not (self._rescue_enabled and self._mode == "audio"):
            # 1) committed stream ALWAYS runs first (priority: committed timing/cadence/text unchanged)
            chunks = self.encoder.feed_mel(mel_norm)
            tokens = self._decode_chunks(chunks)
            # 2) display-only provisional stream (same normalized mel, same ORT session, separate state)
            p_chunks, p_tokens, p_alert = self._feed_provisional(mel_norm)
            blocks, md, tail_raw, ver = self._structure_fields()
            return StepResult(tokens=tokens, chunks=chunks, audio_s=self.audio_s, text=self.text,
                              collapse_alert=self._step_alert,
                              provisional_chunks=p_chunks, provisional_tokens=p_tokens, provisional_alert=p_alert,
                              structured_blocks=blocks, structured_markdown=md, structured_tail_raw=tail_raw,
                              structured_version=ver)
        # wave-14 rescue path: drive commits chunk-by-chunk with snapshots + local rewind
        tok0 = len(self.tokens)
        ch0 = len(self._chunks)
        ev0 = len(self._rescue_events)
        if not self._finishing:
            self._step_rewind_min_tokens = tok0
            self._step_rewind_min_chunks = ch0
        elif self._step_rewind_min_tokens is None:
            self._step_rewind_min_tokens = tok0
            self._step_rewind_min_chunks = ch0
        self._rescue_hist_append(mel_norm)
        self._rescue_drive_available()
        start_tok = min(tok0, int(self._step_rewind_min_tokens if self._step_rewind_min_tokens is not None else tok0))
        start_ch = min(ch0, int(self._step_rewind_min_chunks if self._step_rewind_min_chunks is not None else ch0))
        tokens = list(self.tokens[start_tok:])
        chunks = list(self._chunks[start_ch:])
        step_events = [copy.deepcopy(e) for e in self._rescue_events[ev0:]]
        rescued_step = bool(step_events or start_tok < tok0 or start_ch < ch0)
        # display-only provisional stream (aborted permanently if a committed rescue ran)
        p_chunks, p_tokens, p_alert = self._feed_provisional(mel_norm)
        blocks, md, tail_raw, ver = self._structure_fields()
        return StepResult(tokens=tokens, chunks=chunks, audio_s=self.audio_s, text=self.text,
                          collapse_alert=self._step_alert,
                          provisional_chunks=p_chunks, provisional_tokens=p_tokens, provisional_alert=p_alert,
                          structured_blocks=blocks, structured_markdown=md, structured_tail_raw=tail_raw,
                          structured_version=ver, rescued=rescued_step, rescue_events=step_events)

    def _feed_provisional(self, mel_norm: np.ndarray):
        """Display-only provisional stream step (same normalized mel, separate encoder/TDT state)."""
        p_chunks: list[ChunkResult] = []
        p_tokens: list[TokenEvent] = []
        p_alert: Optional[dict] = None
        if (self._provisional_enabled and not self._provisional_aborted and not self._finishing
                and self._mode == "audio" and self.normalizer.causal):
            if self._step_alert is not None:
                # committed online collapse: whole-file fallback replaces the utterance at finish();
                # dim display is moot -> stop provisional compute for the rest of this utterance.
                self._provisional_aborted = True
                self._provisional_abort_reason = "committed_collapse"
            else:
                p_raw = self._provisional_encoder.feed_mel(mel_norm)
                p_chunks, p_tokens, p_alert = self._decode_provisional_chunks(p_raw)
        return p_chunks, p_tokens, p_alert

    def _chunk_raw_mel_max(self, ch: ChunkResult) -> Optional[float]:
        """Max raw log-mel value over this chunk's core mel frames (None when no raw mel is known)."""
        n_raw = int(self._raw_mel.shape[1]) if self._raw_mel.ndim == 2 else 0
        a0 = SUBSAMPLE * ch.emitted_before
        a1 = min(n_raw, SUBSAMPLE * (ch.emitted_before + ch.core))
        if a1 <= a0:
            return None
        return float(self._raw_mel[:, a0:a1].max())

    def _decode_chunks(self, chunks: Sequence[ChunkResult]) -> list[TokenEvent]:
        events: list[TokenEvent] = []
        for ch in chunks:
            t0 = time.perf_counter()
            recs = self.tdt.feed(ch.frames)
            ch.dec_s = time.perf_counter() - t0
            toks: list[TokenEvent] = []
            for r in recs:
                ev = TokenEvent(
                    index=int(r["index"]), frame=int(r["frame"]), token=int(r["token"]), piece=str(r["piece"]),
                    t_s=float(r["t_s"]), lag_s=float(ch.audio_ready_s - r["t_s"]), chunk=int(ch.chunk),
                    chunk_audio_ready_s=float(ch.audio_ready_s))
                toks.append(ev)
                events.append(ev)
            ch.tokens = toks
            self.tokens.extend(toks)
            # -- per-chunk detector signals (docs/STATEFUL_HARDEN_REPORT.md) --
            ch.tokens_cumulative = len(self.tokens)
            ch.raw_mel_max = self._chunk_raw_mel_max(ch)
            ch.joiner = dict(self.tdt.last_feed_stats) if self.tdt.last_feed_stats is not None else None
            if self.tdt.last_join_stats is not None:
                ch.join_stats = dict(self.tdt.last_join_stats)
            self._chunks.append(ch)
            if self._rescue_count == 0:
                # wave-14: on a rescued/replayed timeline the CollapseDetector is bypassed; post-rescue
                # acceptance/escalation is handled by _rescue_validate_final / _rescue_after_chunk.
                alert = self.detector.update(ch)
                if alert is not None and self._step_alert is None:
                    self._step_alert = alert
                    self._collapse_alert = alert
            if self._structure_view is not None and toks:
                # derived structural view: fed ONLY committed tokens (raw text/tokens untouched)
                self._structure_view.append_tokens(toks)
            if self.on_chunk is not None:
                self.on_chunk(ch)   # per-chunk hook (custom detector / logging / fallback layer)
        return events

    def _decode_provisional_chunks(self, chunks: Sequence[ChunkResult]):
        """Decode display-only provisional chunks: separate IncrementalTDT + provisional CollapseDetector.

        Committed state (``self.tdt`` / ``self.tokens`` / ``self.detector`` / fallback) is never touched.
        On a provisional detector alert the alerting chunk is still returned (with its tokens) and the
        provisional stream is aborted for the rest of the utterance.
        Returns ``(chunks, tokens, alert_or_None)``.
        """
        p_chunks: list[ChunkResult] = []
        p_tokens: list[TokenEvent] = []
        alert_out: Optional[dict] = None
        for ch in chunks:
            t0 = time.perf_counter()
            recs = self._provisional_tdt.feed(ch.frames)
            ch.dec_s = time.perf_counter() - t0
            toks: list[TokenEvent] = []
            for r in recs:
                ev = TokenEvent(
                    index=int(r["index"]), frame=int(r["frame"]), token=int(r["token"]), piece=str(r["piece"]),
                    t_s=float(r["t_s"]), lag_s=float(ch.audio_ready_s - r["t_s"]), chunk=int(ch.chunk),
                    chunk_audio_ready_s=float(ch.audio_ready_s))
                toks.append(ev)
                p_tokens.append(ev)
            ch.tokens = toks
            self._provisional_tokens.extend(toks)
            ch.tokens_cumulative = len(self._provisional_tokens)
            ch.raw_mel_max = self._chunk_raw_mel_max(ch)
            ch.joiner = (dict(self._provisional_tdt.last_feed_stats)
                         if self._provisional_tdt.last_feed_stats is not None else None)
            if self._provisional_tdt.last_join_stats is not None:
                ch.join_stats = dict(self._provisional_tdt.last_join_stats)
            self._provisional_chunks.append(ch)
            p_chunks.append(ch)
            alert = self.provisional_detector.update(ch)
            if alert is not None:
                self._provisional_alert = alert
                self._provisional_step_alert = alert
                self._provisional_aborted = True
                self._provisional_abort_reason = str(alert.get("reason", "provisional_collapse"))
                alert_out = dict(alert)
            if self.on_provisional_chunk is not None:
                self.on_provisional_chunk(ch)
            if alert is not None:
                break   # abort provisional stream; remaining chunks (if any) are discarded
        return p_chunks, p_tokens, alert_out

    def _run_whole_file_refinement(self, source: str = "fallback_whole") -> None:
        """Whole-file single-shot encode + batch greedy TDT over the buffered utterance audio.

        Shared by the collapse fallback (``source="fallback_whole"``) and the final pass
        (``source="final_pass_whole"``): utterance-normalized mel from the buffered raw audio via
        :func:`mel_frontend` -> :func:`single_shot_encode` on the same optimized encoder session/cache ->
        :func:`batch_tdt`.  Runs at most once per utterance (never double-refines).
        """
        t0 = time.perf_counter()
        decoder = self._tdt_decoder if self._tdt_decoder is not None else getattr(self.tdt, "decoder", None)
        if decoder is None:
            raise RuntimeError("whole-file refinement requires the session's TDTDecoder reference")
        x = np.concatenate(self._audio_buf) if self._audio_buf else np.zeros(0, dtype=np.float32)
        mel_fb = mel_frontend(x)                       # utterance-normalized raw log-mel from raw audio
        frames_fb = single_shot_encode(self.encoder.session, mel_fb)
        fb_text, fb_joins, fb_trace = batch_tdt(decoder, frames_fb, return_trace=True)
        self._fallback_elapsed_s = float(time.perf_counter() - t0)
        fb_raw = "".join(t["piece"] for t in fb_trace)
        self._final_pass_changed = bool(fb_text != self.tdt.text or fb_raw != self.tdt.raw)
        self._fallback_text = fb_text
        self._fallback_raw = fb_raw
        self._fallback_source = source
        # timed refined token trace (batch TDT dicts: piece, t_s, frame, ...) -> rebuilt structure keeps
        # timings so TXT/MD/SRT/VTT exports of the refined transcript stay complete (SRT/VTT need cues)
        self._fallback_trace = [dict(t) for t in fb_trace]
        self._fallback_stats = {"mel_frames": int(mel_fb.shape[1]), "frames": int(frames_fb.shape[0]),
                                "n_tokens": len(fb_trace), "n_joins": int(fb_joins),
                                "elapsed_s": self._fallback_elapsed_s, "source": source}

    # backward-compatible alias (the collapse fallback and final pass share this code path)
    _run_whole_file_fallback = _run_whole_file_refinement

    def _set_final_pass_info(self, *, reason: str, applied: bool, refined: bool, pending: bool,
                             elapsed_s: Optional[float], n_tokens: Optional[int]) -> None:
        self._final_pass_info = {
            "mode": self.final_pass,
            "applied": bool(applied),
            "refined": bool(refined),
            "reason": str(reason),
            "source": self.text_source,
            "pending": bool(pending),
            "changed": self._final_pass_changed,
            "dur_s": round(float(self.audio_s), 3),
            "auto_min_dur_s": FINAL_PASS_AUTO_MIN_DUR_S,
            "elapsed_s": (round(float(elapsed_s), 4) if elapsed_s is not None else None),
            "n_tokens": n_tokens,
        }

    def _refinement_reason(self) -> str:
        """Decide at finish() whether whole-file refinement runs and why.

        Collapse-flagged utterances always refine once (fallback safety, even with final_pass="off" and
        no second pass when final_pass is auto/always).  Otherwise: off -> "off"; auto -> refine when
        ``audio_s >= FINAL_PASS_AUTO_MIN_DUR_S`` (6.0 s); smart -> digits or duration >= 6.0 s;
        digit -> digits only; always -> refine every utterance.  feed_mel mode
        has no buffered audio -> "no_audio".
        """
        if self._collapse_alert is not None and self._mode == "audio" and self._audio_buf:
            return "collapse_fallback"
        # zero-output guard: streaming emitted no tokens at all on non-silent audio
        # (the collapse detector needs >=3 prior tokens, so an utterance that stays
        # blank from the start would otherwise never be rescued).
        if (self._mode == "audio" and self._audio_buf and len(self.tokens) == 0
                and self._raw_mel.size > 0 and float(self._raw_mel.max()) > GATE_RAW_MEL_MAX):
            return "zero_output_guard"
        mode = self.final_pass
        if mode == "off":
            return "off"
        has_audio = bool(self._mode == "audio" and self._audio_buf
                         and any(int(a.size) > 0 for a in self._audio_buf))
        if not has_audio:
            return "no_audio"
        if mode == "always":
            return "always"
        if mode == "digit":
            text = self.tdt.text or ""
            if any(ch.isdigit() for ch in text):
                return "digit_gate"
            return "digit_skip"
        if mode == "smart":
            text = self.tdt.text or ""
            if any(ch.isdigit() for ch in text):
                return "smart_digit"
            if float(self.audio_s) >= FINAL_PASS_AUTO_MIN_DUR_S:
                return "auto_duration"
            return "smart_skip"
        if float(self.audio_s) >= FINAL_PASS_AUTO_MIN_DUR_S:
            return "auto_duration"
        return "auto_skip"

    def _apply_refinement(self, reason: str) -> None:
        """Run the whole-file refinement once, adopt it and rebuild/finalize the structural view."""
        source = "fallback_whole" if reason in ("collapse_fallback", "zero_output_guard") else "final_pass_whole"
        self._run_whole_file_refinement(source)
        if self._structure_view is not None:
            # refined transcript replaces streaming text: rebuild the structural view from the refined
            # tokens (with their batch-TDT timings, so SRT/VTT cues remain populated; replacement, not
            # append), finalize it and invalidate the cached snapshot.
            v = StreamingStructuredView(self._structure_config)
            if self._fallback_trace:
                v.append_tokens(self._fallback_trace)
            else:
                fb_raw = (self._fallback_raw or "").replace("\u2581", " ").strip()
                if fb_raw:
                    v.append_text(fb_raw)
            v.finalize()
            self._structure_view = v
            self._structure_cache = None
        self._pending_refinement = False
        self._pending_refinement_reason = None
        self._set_final_pass_info(
            reason=reason, applied=(source == "final_pass_whole"), refined=True, pending=False,
            elapsed_s=self._fallback_elapsed_s,
            n_tokens=(self._fallback_stats or {}).get("n_tokens"))

    def apply_pending_refinement(self) -> bool:
        """Run the deferred whole-file refinement queued by ``finish(defer_refinement=True)``.

        Returns True if a refinement ran, False if nothing was pending.  Idempotent.
        """
        if not self._pending_refinement or self._pending_refinement_reason is None:
            return False
        self._apply_refinement(self._pending_refinement_reason)
        return True

    def _finish_result(self, tokens: list, chunks: list, *, rescued: bool = False,
                       rescue_events: Optional[list] = None) -> StepResult:
        replaced = self.replaced_provisional
        blocks, md, tail_raw, ver = self._structure_fields()
        return StepResult(
            tokens=tokens, chunks=chunks, audio_s=self.audio_s, text=self.text,
            collapse_alert=self.collapse_alert, text_source=self.text_source,
            replaced_provisional=replaced,
            provisional_text=(self.tdt.text if self._fallback_text is not None else None),
            fallback_elapsed_s=self._fallback_elapsed_s,
            collapse_cancelled=bool(self._collapse_cancelled_alert is not None),
            collapse_cancelled_alert=(dict(self._collapse_cancelled_alert)
                                      if self._collapse_cancelled_alert is not None else None),
            final_pass=self.final_pass_stats,
            rescued=bool(rescued), rescue_events=list(rescue_events or []),
            structured_blocks=blocks, structured_markdown=md, structured_tail_raw=tail_raw,
            structured_version=ver)

    def finish(self, *, defer_refinement: bool = False) -> StepResult:
        """End of utterance: flush mel, tail chunks, decoder, detector finish/cancel/belt and refinement.

        The display-only provisional stream is NEVER flushed here: the committed tail chunks and any
        whole-file refinement run exactly as without provisional streaming, and no provisional chunks
        are returned.  With ``structure_enabled=True`` the structural view is finalized here (and
        rebuilt from the refined transcript when a whole-file refinement is adopted).

        Whole-file refinement at finish (single-shot encode over buffered utterance audio + batch TDT):
        * collapse flagged (Z1 alert confirmed or finish belt) -> collapse fallback (``text_source=
          "fallback_whole"``) even with ``final_pass="off"``; it runs once and is never refined again by
          the final pass;
        * else ``final_pass="auto"`` -> refine when utterance duration >= 6.0 s (``text_source=
          "final_pass_whole"``); ``"smart"`` -> digits or duration >= 6.0 s; ``"digit"`` -> digits only;
          ``"always"`` -> refine every utterance; ``"off"`` -> no refinement.
        With ``defer_refinement=True`` the streaming part finishes immediately and, if a whole-file
        refinement is due, it is queued (:attr:`refinement_pending`) until :meth:`apply_pending_refinement`
        is called (live server: emits the streaming ``final`` first, then refines asynchronously).
        """
        if self._finished:
            if self._pending_refinement and not defer_refinement:
                self._apply_refinement(self._pending_refinement_reason)
            return self._finish_result([], [])
        self._step_alert = None
        self._provisional_step_alert = None
        self._finishing = True
        if self._mode is None:
            self._mode = "audio"
        chunks_all: list[ChunkResult] = []
        tokens_all: list[TokenEvent] = []
        tok0 = len(self.tokens)
        ch0 = len(self._chunks)
        ev0 = len(self._rescue_events)
        self._step_rewind_min_tokens = tok0
        self._step_rewind_min_chunks = ch0
        rescue_path = bool(self._rescue_enabled and self._mode == "audio")
        if self._mode == "audio":
            if self.normalizer.causal:
                raw_tail = self._mel.flush()
                if raw_tail.shape[1]:
                    r = self._process_raw(raw_tail)   # _finishing=True -> committed only, no provisional work
                    chunks_all += r.chunks
                    tokens_all += r.tokens
                # flush any pending partial block of the block-causal normalizer
                if hasattr(self.normalizer, "flush"):
                    rem_norm = self.normalizer.flush()
                    if rem_norm is not None and getattr(rem_norm, "shape", (0, 0))[1] > 0:
                        r2 = self._feed_normalized(rem_norm)
                        chunks_all += r2.chunks
                        tokens_all += r2.tokens
            else:
                x = np.concatenate(self._audio_buf) if self._audio_buf else np.zeros(0, dtype=np.float32)
                raw = raw_logmel_offline(x)
                self._raw_mel = np.ascontiguousarray(raw, dtype=np.float32)   # full raw log-mel (speech gate)
                mel_norm = self.normalizer.transform(raw)
                r = self._feed_normalized(mel_norm)
                chunks_all += r.chunks
                tokens_all += r.tokens
        if rescue_path:
            # wave-14: tail chunks run one at a time with snapshots/rescue; report net tokens/chunks below
            self._rescue_finish_tail()
        else:
            tail = self.encoder.finish()
            if tail:
                tokens_all += self._decode_chunks(tail)
                chunks_all += tail
        # finish: Z1 tail-cancel (a provisional alert with no later speech-active chunk is a normal blank
        # tail -> cancelled; a confirmed alert stays) or the trailing-rate belt.  Final semantics equal the
        # legacy Z_K2 rule: the belt is evaluated whenever no alert remains.
        if rescue_path and self._rescue_count > 0:
            # Rescued timeline: the Z1 interior-zero rule is replaced by an explicit post-rescue check
            # (trailing speech-active zero run / finish rate belt / zero tokens).  Passing yields clean
            # streaming text with no whole-file fallback; failing leaves a synthetic alert so the rare
            # last-resort whole-file fallback backup runs in _refinement_reason().
            ok, fail_reason = self._rescue_validate_final()
            if ok:
                self._collapse_alert = None
                self._collapse_cancelled_alert = None
                self.detector.alert = None
                self.detector.cancelled_alert = None
            else:
                last = self._chunks[-1] if self._chunks else None
                speech_sec = float(sum(float(c.core) * FRAME_S for c in self._chunks if c.speech_active))
                self._collapse_alert = {
                    "chunk": (int(last.chunk) if last is not None else -1),
                    "audio_end_s": (round(float(last.core_end_s), 4) if last is not None
                                    else round(float(self.audio_s), 4)),
                    "reason": f"rescue_failed:{fail_reason}",
                    "tokens_cumulative": int(len(self.tokens)),
                    "speech_sec": round(speech_sec, 3),
                    "rescue_failed": True, "rescue_fail_reason": str(fail_reason),
                }
                self._collapse_cancelled_alert = None
        else:
            belt = self.detector.finish(self._chunks)
            cancelled = getattr(self.detector, "cancelled_alert", None)
            if cancelled is not None and self._collapse_cancelled_alert is None:
                self._collapse_cancelled_alert = dict(cancelled)
            if belt is not None:
                self._collapse_alert = belt
                if self._step_alert is None:
                    self._step_alert = belt
            elif self.detector.alert is not None:
                self._collapse_alert = self.detector.alert
            elif cancelled is not None:
                self._collapse_alert = None
        # finalize the streaming structural view first; a refinement rebuilds it from the refined tokens
        if self._structure_view is not None:
            self._structure_view.finalize()
            self._structure_cache = None
        self._finished = True
        reason = self._refinement_reason()
        self._pending_refinement = False
        self._pending_refinement_reason = None
        will_refine = reason in ("collapse_fallback", "zero_output_guard", "auto_duration", "always", "smart_digit", "digit_gate")
        if defer_refinement and will_refine:
            self._pending_refinement = True
            self._pending_refinement_reason = reason
            self._set_final_pass_info(reason=reason, applied=False, refined=False, pending=True,
                                      elapsed_s=None, n_tokens=None)
        elif will_refine:
            self._apply_refinement(reason)
        else:
            self._set_final_pass_info(reason=reason, applied=False, refined=False, pending=False,
                                      elapsed_s=None, n_tokens=None)
        step_events: list[dict] = []
        if rescue_path:
            start_tok = min(tok0, int(self._step_rewind_min_tokens
                                      if self._step_rewind_min_tokens is not None else tok0))
            start_ch = min(ch0, int(self._step_rewind_min_chunks
                                    if self._step_rewind_min_chunks is not None else ch0))
            tokens_all = list(self.tokens[start_tok:])
            chunks_all = list(self._chunks[start_ch:])
            step_events = [copy.deepcopy(e) for e in self._rescue_events[ev0:]]
        return self._finish_result(tokens_all, chunks_all, rescued=bool(step_events),
                                   rescue_events=step_events)


__all__ = [
    "NL", "ENC_DIM", "N_MELS", "SAMPLE_RATE", "FRAME_S", "VOCAB", "BLANK_ID",
    "DEFAULT_CONFIG", "STREAM_CONFIGS", "StreamConfig", "get_stream_config",
    "PROVISIONAL_CONFIGS", "DEFAULT_PROVISIONAL_CONFIG", "get_provisional_config",
    "DEFAULT_LEFT_WINDOW", "DEFAULT_CACHE_WINDOW", "MIN_SAFE_LOOKAHEAD",
    "DEFAULT_GRAPH_OPTS", "LINPOS_MAX_T_TOTAL", "LinPosCache",
    "HALO_MODES", "DEFAULT_HALO_MODE", "normalize_halo_mode",
    "FINAL_PASS_MODES", "DEFAULT_FINAL_PASS", "FINAL_PASS_AUTO_MIN_DUR_S", "normalize_final_pass",
    "RESCUE_MODES", "DEFAULT_RESCUE", "RESCUE_REWIND_BACK", "RESCUE_DEEP_REWIND_BACK",
    "RESCUE_ESCALATE_ZERO_RUN", "RESCUE_QUARANTINE_MODE", "RESCUE_SNAPSHOT_KEEP", "normalize_rescue",
    "GATE_RAW_MEL_MAX", "MIN_PRIOR_TOKENS", "ZERO_RUN_K", "FIN_W", "FIN_MIN_SPEECH_S", "FIN_RATE",
    "DEFAULT_NORMALIZER", "ModelPaths", "default_model_dir", "resolve_model_paths",
    "build_patched_model", "build_patched_encoder_bytes", "build_encoder_session",
    "create_ort_session", "make_attn_mask", "single_shot_encode",
    "TDTDecoder", "IncrementalTDT", "batch_tdt",
    "get_mel_filterbank", "StreamingLogMel", "raw_logmel_offline", "normalize_utterance_raw",
    "mel_frontend", "Normalizer", "RunningNormalizer", "UtteranceNormalizer", "make_normalizer",
    "ChunkResult", "DetectorConfig", "CollapseDetector", "StatefulParakeetEncoder",
    "TokenEvent", "StepResult", "StatefulParakeetSession",
]

