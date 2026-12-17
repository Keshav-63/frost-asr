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
  :class:`StatefulParakeetSession` now runs the validated streaming detector
  (:class:`CollapseDetector`: 2 consecutive speech-active zero-token chunks
  after >= 3 tokens, plus a finish trailing-rate belt) and, when flagged, a
  whole-file single-shot fallback once in ``finish()`` (replacing the
  provisional streaming text; see ``docs/STATEFUL_HARDEN_REPORT.md``).  Per
  chunk signals are exposed on :class:`ChunkResult` (``tokens_emitted``,
  ``tokens_cumulative``, ``raw_mel_max``, ``speech_active``, ``joiner``),
  ``session.chunks``, ``StepResult`` fields and ``on_chunk`` callback.
  ``feed_mel`` mode has no raw mel/audio, so the detector is inactive there.
* TDT greedy decoding is append-only; there is no provisional/partial text
  inside the stateful engine - "partial" in the live server means tokens
  committed so far for the current utterance.
* ``running`` normalization is causal and differs from the utterance-normalized
  WER numbers; use ``normalizer="utterance"`` (or ``feed_mel`` with
  :func:`mel_frontend`) to reproduce the reported numbers exactly.
* Model paths default to ``<repo>/models-native/parakeet06b-v2``; override with
  ``FROST_STATEFUL_MODEL_DIR`` (or legacy ``FROST_06B_DIR``) or explicit
  arguments.  Build one encoder session at a time (~2 GB RAM peak during build).
"""
from __future__ import annotations

import abc
import gc
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np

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

# Collapse-detector thresholds (docs/STATEFUL_HARDEN_REPORT.md: Z_K2 + finish belt)
GATE_RAW_MEL_MAX = -12.0    # speech-active chunk iff core raw-mel max > this (dB log-mel)
MIN_PRIOR_TOKENS = 3        # require >= 3 streaming tokens before flagging (excludes silence / pure noise)
ZERO_RUN_K = 2              # online: consecutive speech-active zero-token chunks that trigger the flag
FIN_W = 4                   # finish belt: trailing window of chunks
FIN_MIN_SPEECH_S = 2.0      # finish belt: minimum speech-active seconds inside the window
FIN_RATE = 0.3              # finish belt: tokens per speech-second below this flags a collapse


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
    """
    name: str
    core_q: int
    lookahead: int
    left_cache: Optional[int] = DEFAULT_LEFT_WINDOW
    mask_mode: str = "chunk_full"
    hide_lookahead_keys: bool = False
    cache_window: Optional[int] = DEFAULT_CACHE_WINDOW
    experimental: bool = False
    notes: str = ""

    @property
    def left_window(self) -> Optional[int]:
        """Alias for ``left_cache`` (the L of the mask)."""
        return self.left_cache


STREAM_CONFIGS = {
    # Verified fixed default: Q=16 core, A=24 lookahead, L=128 left window, W=128 bounded KV cache.
    # Libri 180 clean/other WER 2.46/3.31, Libri 60+30 2.63/3.13, TV 3.66/1.00, Monsoon6 6.38/2.43.
    "U24": StreamConfig("U24", core_q=16, lookahead=24, left_cache=128, cache_window=128),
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


def build_patched_model(encoder_path: Union[str, Path, None] = None, *,
                        lookahead_q: int = 16, verbose: bool = False, check: bool = True):
    """Apply the verified combined surgery in memory; return an ONNX ``ModelProto``.

    ``lookahead_q`` (Q) sets ``conv_state_next_k = Slice(conv_in_k, [Q : Q+4])``
    = depthwise-conv cache carried from the end of the core frames.  The ORT
    session built from these bytes must be driven with ``core_q == lookahead_q``
    (:class:`StatefulParakeetEncoder` checks the tag set by
    :func:`build_encoder_session`).
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    src = Path(encoder_path) if encoder_path is not None else resolve_model_paths().encoder
    lookahead_q = int(lookahead_q)
    if lookahead_q < 1:
        raise ValueError("lookahead_q must be >= 1")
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

    if check:
        t1 = time.time()
        onnx.checker.check_model(m)
        if verbose:
            print(f"[build] onnx.checker OK in {time.time() - t1:.1f}s", flush=True)
    return m
def _cache_file(cache_dir: Union[str, Path], lookahead_q: int, src: Path) -> Path:
    st = src.stat()
    return Path(cache_dir) / f"stateful_encoder_la{int(lookahead_q)}_src{st.st_size}_{st.st_mtime_ns}.onnx"


def build_patched_encoder_bytes(encoder_path: Union[str, Path, None] = None, *,
                                lookahead_q: int = 16, cache_dir: Union[str, Path, None] = None,
                                verbose: bool = False, check: bool = True) -> bytes:
    """Build the patched encoder in memory and return serialized ONNX bytes.

    Disk-safe by default: the ~650 MB byte string lives only in RAM and is
    deleted by the caller after ORT session creation.  If ``cache_dir`` is
    given, the bytes are cached there (atomically, keyed by lookahead_q and
    source stat) and reused on later calls.
    """
    paths = resolve_model_paths()
    src = Path(encoder_path) if encoder_path is not None else paths.encoder
    if not src.exists():
        raise FileNotFoundError(f"encoder model not found: {src}")
    cpath = None
    if cache_dir is not None:
        cpath = _cache_file(cache_dir, lookahead_q, src)
        if cpath.exists() and cpath.stat().st_size > 10_000_000:
            if verbose:
                print(f"[build] using cached patched encoder {cpath} ({cpath.stat().st_size / 1e6:.1f} MB)", flush=True)
            return cpath.read_bytes()
    t0 = time.time()
    m = build_patched_model(src, lookahead_q=lookahead_q, verbose=verbose, check=check)
    b = m.SerializeToString()
    del m
    gc.collect()
    if verbose:
        print(f"[build] serialized {len(b) / 1e6:.1f} MB in-memory bytes, total {time.time() - t0:.1f}s", flush=True)
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_name(cpath.name + f".tmp{os.getpid()}")
        tmp.write_bytes(b)
        os.replace(tmp, cpath)
        if verbose:
            print(f"[build] cached patched encoder -> {cpath}", flush=True)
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
                          check: bool = True):
    """Build patched encoder bytes in memory and return the ORT session.

    The returned session carries ``_frost_core_q = lookahead_q`` so
    :class:`StatefulParakeetEncoder` refuses a mismatched ``core_q``.
    One encoder session at a time is recommended on 8 GB machines.
    """
    b = build_patched_encoder_bytes(encoder_path, lookahead_q=lookahead_q, cache_dir=cache_dir,
                                    verbose=verbose, check=check)
    sess = create_ort_session(b, threads=threads, arena=arena)
    del b
    gc.collect()
    try:
        sess._frost_core_q = int(lookahead_q)  # tag: conv_state_next slice is built for this Q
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
    if len(in_names) != 77 or len(out_names) != 74:
        raise ValueError("encoder_session is not the patched combined graph (expected 77 in / 74 out)")
    mel = np.ascontiguousarray(mel_norm, dtype=np.float32)
    if mel.ndim != 2 or mel.shape[0] != N_MELS:
        raise ValueError(f"mel_norm must be [128, T], got {mel.shape}")
    T_mel = int(mel.shape[1])
    T_new = (T_mel + SUBSAMPLE - 1) // SUBSAMPLE
    feeds = {
        "audio_signal": np.ascontiguousarray(mel[None].astype(np.float32)),
        "length": np.array([T_mel], dtype=np.int64),
        "sub_start": np.array([0], dtype=np.int64),
        "attn_mask": np.zeros((1, 1, T_new, T_new), dtype=np.bool_),
        "cache_len": np.array(0, dtype=np.int64),
    }
    for k in range(NL):
        feeds[f"conv_state_{k}"] = np.zeros((1, ENC_DIM, 4), dtype=np.float32)
        feeds[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        feeds[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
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
    """

    def __init__(self, tdt: TDTDecoder):
        self.decoder = tdt          # original TDTDecoder (kept for the whole-file fallback's batch_tdt)
        self._run_dec = tdt.run_dec
        self._join = tdt.join
        self._tokens = tdt.tokens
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
        while self.next_frame < self.n_frames:
            t = self.next_frame
            enc_f = np.ascontiguousarray(frames[t - start].reshape(1, ENC_DIM, 1))
            logits = self._join(enc_f, self.dec_out)
            self.joins += 1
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
    """Causal per-feature running normalization with Welford statistics.

    For every new frame (in order) the per-feature count, mean and M2 are
    updated *including that frame*, then the frame is normalized with the
    updated statistics::

        count += 1; mean += (x - mean) / count; M2 += (x - mean_old) * (x - mean_new)
        y = (x - mean) / (sqrt(M2 / count) + eps)

    This is strictly causal (frame t uses frames 0..t only) and chunk-size
    invariant (statistics are float64, output float32).  It is the default for
    live audio.  The first frame normalizes to 0 (zero variance), early frames
    have large relative swing until statistics settle - inherent to any causal
    per-feature normalization.
    """

    name = "running"
    causal = True

    def __init__(self, eps: float = 1e-5):
        self.eps = float(eps)
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.mean = np.zeros(N_MELS, dtype=np.float64)
        self.m2 = np.zeros(N_MELS, dtype=np.float64)

    @property
    def var(self) -> np.ndarray:
        return self.m2 / self.count if self.count else np.zeros(N_MELS, dtype=np.float64)

    def update(self, raw_mel: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_mel)
        if raw.ndim != 2 or raw.shape[0] != N_MELS:
            raise ValueError(f"raw_mel must be [128, n], got {raw.shape}")
        out = np.empty((N_MELS, raw.shape[1]), dtype=np.float32)
        eps = self.eps
        for i in range(raw.shape[1]):
            x = raw[:, i].astype(np.float64)
            self.count += 1
            delta = x - self.mean
            self.mean = self.mean + delta / self.count
            delta2 = x - self.mean
            self.m2 = self.m2 + delta * delta2
            var = self.m2 / self.count
            out[:, i] = ((x - self.mean) / (np.sqrt(np.maximum(var, 0.0)) + eps)).astype(np.float32)
        return out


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
    enc_s: float                  # encoder ORT run time (seconds)
    dec_s: float = 0.0            # TDT joiner/decoder time for this chunk's core frames
    tokens: list = field(default_factory=list)  # list[TokenEvent] emitted by this chunk
    emitted_before: int = 0       # absolute core encoder frames emitted before this chunk
    emitted_after: int = 0        # absolute core encoder frames emitted after this chunk
    # -- detector / fallback signals (filled by StatefulParakeetSession._decode_chunks)
    raw_mel_max: Optional[float] = None   # max raw log-mel over this chunk's core frames (None if no raw mel)
    tokens_cumulative: int = 0    # streaming tokens emitted up to and including this chunk
    joiner: Optional[dict] = None  # {"n_joins", "n_blank_joins", "frames_advanced"} (diagnostics)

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
    """Thresholds of the streaming collapse detector (validated in docs/STATEFUL_HARDEN_REPORT.md)."""
    gate_raw_mel_max: float = GATE_RAW_MEL_MAX
    min_prior_tokens: int = MIN_PRIOR_TOKENS
    zero_run_k: int = ZERO_RUN_K
    fin_w: int = FIN_W
    fin_min_speech_s: float = FIN_MIN_SPEECH_S
    fin_rate: float = FIN_RATE


class CollapseDetector:
    """Streaming greedy-TDT blank-run collapse detector (reference-free, rule ``Z_K2`` + finish belt).

    Per chunk (``update(chunk)``), with ``chunk`` exposing ``chunk`` index,
    ``core`` frames, ``core_end_s``, ``tokens_emitted`` and ``speech_active``:

    * online rule: while fewer than ``min_prior_tokens`` (3) tokens have been
      emitted, nothing is flagged; afterwards ``zero_run_k`` (2) consecutive
      speech-active chunks with zero tokens emit an alert
      ``{"chunk", "audio_end_s", "reason": "zero_run_2", "tokens_cumulative", "speech_sec"}``;
    * finish belt (``finish(chunks)``, only if not already flagged): over the
      last ``fin_w`` (4) chunks, if cumulative tokens >= 3, speech-active
      seconds >= ``fin_min_speech_s`` (2.0) and tokens / speech-second <
      ``fin_rate`` (0.3), emit an alert with reason ``"finish_rate_W4<0.3"``.

    ``update`` returns the alert only on the call where it first fires;
    :attr:`alert` stays set afterwards.  ``reset()`` clears all state.
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        self.config = config or DetectorConfig()
        self.reset()

    def reset(self) -> None:
        self.zero_speech_run = 0
        self.tokens_total = 0
        self.speech_sec = 0.0
        self.alert: Optional[dict] = None

    @property
    def flagged(self) -> bool:
        return self.alert is not None

    def _make_alert(self, chunk, reason: str) -> dict:
        return {
            "chunk": int(chunk.chunk),
            "audio_end_s": round(float(chunk.core_end_s), 4),
            "reason": reason,
            "tokens_cumulative": int(self.tokens_total),
            "speech_sec": round(float(self.speech_sec), 3),
        }

    def update(self, chunk) -> Optional[dict]:
        """Consume one decoded chunk; return the alert dict when the online rule first fires."""
        cfg = self.config
        tok = int(chunk.tokens_emitted)
        speech = bool(chunk.speech_active)
        if tok == 0 and speech:
            self.zero_speech_run += 1
        else:
            self.zero_speech_run = 0
        self.tokens_total += tok
        if speech:
            self.speech_sec += float(chunk.core) * FRAME_S
        if self.alert is None and self.tokens_total >= cfg.min_prior_tokens and self.zero_speech_run >= cfg.zero_run_k:
            self.alert = self._make_alert(chunk, f"zero_run_{cfg.zero_run_k}")
            return self.alert
        return None

    def finish(self, chunks: Sequence) -> Optional[dict]:
        """End-of-utterance trailing-rate belt; returns an alert only if not flagged online."""
        if self.alert is not None:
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
    """

    def __init__(self, session, *, core_q: int = 16, lookahead: int = 24,
                 left_cache: Optional[int] = DEFAULT_LEFT_WINDOW,
                 cache_window: Optional[int] = DEFAULT_CACHE_WINDOW,
                 mask_mode: str = "chunk_full", hide_lookahead_keys: bool = False):
        self.session = session
        self.in_names = [i.name for i in session.get_inputs()]
        self.out_names = [o.name for o in session.get_outputs()]
        if len(self.in_names) != 77 or len(self.out_names) != 74:
            raise ValueError(f"session is not the patched combined encoder graph (got {len(self.in_names)} in / "
                             f"{len(self.out_names)} out, expected 77 / 74)")
        built_q = getattr(session, "_frost_core_q", None)
        if built_q is not None and int(built_q) != int(core_q):
            raise ValueError(f"encoder session was built for lookahead_q/core_q={built_q}; "
                             f"got core_q={core_q}. Rebuild with lookahead_q={core_q}.")
        self.core_q = int(core_q)
        self.lookahead = int(lookahead)
        if self.core_q < 1 or self.lookahead < 0:
            raise ValueError(f"invalid core_q/lookahead {core_q}/{lookahead}")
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
        self.mask_mode = mask_mode
        self.hide_lookahead_keys = bool(hide_lookahead_keys)
        self.reset()

    @property
    def kv_window(self) -> Optional[int]:
        """Effective KV past bound W (None = unbounded)."""
        return self.cache_window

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
        return self.n_mel >= SUBSAMPLE * (self.cache_len + self.core_q + self.lookahead)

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

    def finish(self) -> list[ChunkResult]:
        """End of utterance: emit all remaining frames as tail chunks (idempotent)."""
        if self._finished:
            return []
        if self.n_mel == 0:
            self._finished = True
            return []
        T_expected = self.T_expected
        out: list[ChunkResult] = []
        while self.cache_len < T_expected:
            out.append(self._run_chunk(T_expected=T_expected))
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

    # -- one graph call ------------------------------------------------------
    def _run_chunk(self, T_expected: Optional[int]) -> ChunkResult:
        from frost.frontend.sherpa_mel import N_FFT

        emitted_before = self.cache_len
        pos_core = SUBSAMPLE * emitted_before
        if emitted_before == 0:
            start_mel, sub_start = 0, 0
        else:
            start_mel, sub_start = pos_core - SUBSAMPLE, 1   # prepend 8-frame raw-mel cache
        end_mel = min(self.n_mel, pos_core + SUBSAMPLE * (self.core_q + self.lookahead))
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
        feeds = {
            "audio_signal": np.ascontiguousarray(window[None].astype(np.float32)),
            "length": np.array([window.shape[1]], dtype=np.int64),
            "sub_start": np.array([sub_start], dtype=np.int64),
            "attn_mask": mask,
            "cache_len": np.array(past_len, dtype=np.int64),   # KV past length actually fed (bounded)
        }
        feeds.update(self._conv_state)
        feeds.update(self._past_key)
        feeds.update(self._past_value)
        t0 = time.perf_counter()
        outs = self.session.run(None, feeds)
        enc_s = time.perf_counter() - t0
        d = dict(zip(self.out_names, outs))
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
                self._conv_state[f"conv_state_{k}"] = csn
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
            emitted_before=emitted_before, emitted_after=emitted_after)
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
        del feeds, outs, d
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
    text_source: str = "streaming"               # "streaming" or "fallback_whole"
    replaced_provisional: bool = False           # True when finish() replaced streaming text with the fallback
    provisional_text: Optional[str] = None       # old streaming text when replaced_provisional
    fallback_elapsed_s: Optional[float] = None   # whole-file fallback time (mel + single-shot encode + batch TDT)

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
    * :attr:`detector` (:class:`CollapseDetector`) flags a collapse online when
      >= 3 tokens were emitted and two consecutive speech-active chunks emit
      zero tokens (alert ``{"chunk", "audio_end_s", "reason": "zero_run_2",
      "tokens_cumulative", "speech_sec"}``), or at ``finish()`` via the trailing
      belt (last 4 chunks tokens/speech-second < 0.3).  While streaming, tokens
      remain append-only provisional commits; the alert is exposed on the
      firing ``StepResult.collapse_alert`` and via :attr:`collapse_flagged` /
      :attr:`collapse_alert`.
    * If flagged (online or by the finish belt), ``finish()`` runs the fallback
      **once**: utterance-normalized mel from the buffered raw audio via
      :func:`mel_frontend`, :func:`single_shot_encode` on the same encoder
      session, :func:`batch_tdt`; returns ``text=fallback_text``,
      ``provisional_text=<old streaming text>``, ``replaced_provisional=True``,
      ``text_source="fallback_whole"``, ``collapse_alert``,
      ``fallback_elapsed_s``.  :attr:`text` / :attr:`raw` then return the
      fallback transcript (replacing, not concatenating, the provisional text);
      :attr:`provisional_text` keeps the streaming text.
    """

    def __init__(self, encoder: StatefulParakeetEncoder, tdt: Union[TDTDecoder, IncrementalTDT], *,
                 normalizer: Union[str, Normalizer] = DEFAULT_NORMALIZER,
                 on_chunk: Optional[Callable[[ChunkResult], None]] = None):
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
        self.on_chunk: Optional[Callable[[ChunkResult], None]] = on_chunk
        self.detector = CollapseDetector()
        self._mel = StreamingLogMel()
        self.reset()

    @classmethod
    def from_pretrained(cls, config: Union[str, StreamConfig] = DEFAULT_CONFIG, *,
                        normalizer: Union[str, Normalizer] = DEFAULT_NORMALIZER, threads: int = 2,
                        model_dir: Union[str, Path, None] = None, cache_dir: Union[str, Path, None] = None,
                        verbose: bool = False, check: bool = True, arena: bool = True,
                        on_chunk: Optional[Callable[[ChunkResult], None]] = None) -> "StatefulParakeetSession":
        """Build patched encoder + TDT sessions (heavy; one per process recommended).

        Default config is the fixed ``U24`` (Q=16, A=24, L=128, W=128).  Choosing
        the legacy experimental ``U16`` emits a reliability warning.
        """
        cfg = get_stream_config(config)
        if cfg.experimental and cfg.lookahead >= MIN_SAFE_LOOKAHEAD:
            warnings.warn(f"config {cfg.name} is experimental/unreliable: {cfg.notes}", UserWarning, stacklevel=2)
        paths = resolve_model_paths(model_dir)
        sess = build_encoder_session(paths.encoder, lookahead_q=cfg.core_q, threads=threads, arena=arena,
                                     cache_dir=cache_dir, verbose=verbose, check=check)
        tdt = TDTDecoder(paths.model_dir, threads=threads, decoder=paths.decoder, joiner=paths.joiner,
                         tokens=paths.tokens)
        encoder = StatefulParakeetEncoder(
            sess, core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache,
            cache_window=cfg.cache_window, mask_mode=cfg.mask_mode,
            hide_lookahead_keys=cfg.hide_lookahead_keys)
        return cls(encoder, tdt, normalizer=normalizer, on_chunk=on_chunk)

    # -- state ---------------------------------------------------------------
    def reset(self) -> None:
        """Reset encoder caches, mel/normalizer statistics, TDT predictor state, detector and fallback."""
        self.encoder.reset()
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
        self._step_alert: Optional[dict] = None
        self._fallback_text: Optional[str] = None
        self._fallback_raw: Optional[str] = None
        self._fallback_elapsed_s: Optional[float] = None
        self._fallback_stats: Optional[dict] = None
        self._finished = False
        self._mode: Optional[str] = None   # "audio" | "mel"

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
    def text(self) -> str:
        """Effective utterance text: fallback transcript once replaced, else streaming text so far."""
        return self._fallback_text if self._fallback_text is not None else self.tdt.text

    @property
    def raw(self) -> str:
        """Effective raw sentencepiece pieces (fallback after replacement, else streaming)."""
        return self._fallback_raw if self._fallback_raw is not None else self.tdt.raw

    @property
    def provisional_text(self) -> str:
        """Append-only streaming TDT text (kept even when finish() replaces it with the fallback)."""
        return self.tdt.text

    @property
    def text_source(self) -> str:
        """``"streaming"`` or ``"fallback_whole"`` (after a flagged finish())."""
        return "fallback_whole" if self._fallback_text is not None else "streaming"

    @property
    def replaced_provisional(self) -> bool:
        """True iff finish() replaced the provisional streaming text with the whole-file fallback."""
        return self._fallback_text is not None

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
        if mel_norm.shape != raw.shape:
            raise RuntimeError(f"normalizer returned {mel_norm.shape} for input {raw.shape}")
        return self._feed_normalized(mel_norm)

    def _feed_normalized(self, mel_norm: np.ndarray) -> StepResult:
        chunks = self.encoder.feed_mel(mel_norm)
        tokens = self._decode_chunks(chunks)
        return StepResult(tokens=tokens, chunks=chunks, audio_s=self.audio_s, text=self.text,
                          collapse_alert=self._step_alert)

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
            self._chunks.append(ch)
            alert = self.detector.update(ch)
            if alert is not None and self._step_alert is None:
                self._step_alert = alert
                self._collapse_alert = alert
            if self.on_chunk is not None:
                self.on_chunk(ch)   # per-chunk hook (custom detector / logging / fallback layer)
        return events

    def _run_whole_file_fallback(self) -> None:
        """Whole-file single-shot encode + batch greedy TDT over the buffered utterance audio."""
        t0 = time.perf_counter()
        decoder = self._tdt_decoder if self._tdt_decoder is not None else getattr(self.tdt, "decoder", None)
        if decoder is None:
            raise RuntimeError("whole-file fallback requires the session's TDTDecoder reference")
        x = np.concatenate(self._audio_buf) if self._audio_buf else np.zeros(0, dtype=np.float32)
        mel_fb = mel_frontend(x)                       # utterance-normalized raw log-mel from raw audio
        frames_fb = single_shot_encode(self.encoder.session, mel_fb)
        fb_text, fb_joins, fb_trace = batch_tdt(decoder, frames_fb, return_trace=True)
        self._fallback_elapsed_s = float(time.perf_counter() - t0)
        self._fallback_text = fb_text
        self._fallback_raw = "".join(t["piece"] for t in fb_trace)
        self._fallback_stats = {"mel_frames": int(mel_fb.shape[1]), "frames": int(frames_fb.shape[0]),
                                "n_tokens": len(fb_trace), "n_joins": int(fb_joins),
                                "elapsed_s": self._fallback_elapsed_s}

    def _finish_result(self, tokens: list, chunks: list) -> StepResult:
        replaced = self.replaced_provisional
        return StepResult(
            tokens=tokens, chunks=chunks, audio_s=self.audio_s, text=self.text,
            collapse_alert=self.collapse_alert, text_source=self.text_source,
            replaced_provisional=replaced,
            provisional_text=(self.tdt.text if replaced else None),
            fallback_elapsed_s=self._fallback_elapsed_s)

    def finish(self) -> StepResult:
        """End of utterance: flush mel, tail chunks, decoder, detector belt and (if flagged) fallback."""
        if self._finished:
            return self._finish_result([], [])
        self._step_alert = None
        if self._mode is None:
            self._mode = "audio"
        chunks_all: list[ChunkResult] = []
        tokens_all: list[TokenEvent] = []
        if self._mode == "audio":
            if self.normalizer.causal:
                raw_tail = self._mel.flush()
                if raw_tail.shape[1]:
                    r = self._process_raw(raw_tail)
                    chunks_all += r.chunks
                    tokens_all += r.tokens
            else:
                x = np.concatenate(self._audio_buf) if self._audio_buf else np.zeros(0, dtype=np.float32)
                raw = raw_logmel_offline(x)
                self._raw_mel = np.ascontiguousarray(raw, dtype=np.float32)   # full raw log-mel (speech gate)
                mel_norm = self.normalizer.transform(raw)
                r = self._feed_normalized(mel_norm)
                chunks_all += r.chunks
                tokens_all += r.tokens
        tail = self.encoder.finish()
        if tail:
            tokens_all += self._decode_chunks(tail)
            chunks_all += tail
        # finish belt: trailing tokens / speech-second over the last FIN_W chunks
        belt = self.detector.finish(self._chunks)
        if belt is not None:
            self._collapse_alert = belt
            if self._step_alert is None:
                self._step_alert = belt
        # whole-file fallback: once, only when flagged (audio mode only; feed_mel mode is detector-free)
        if self._collapse_alert is not None and self._mode == "audio" and not self.replaced_provisional:
            self._run_whole_file_fallback()
        self._finished = True
        return self._finish_result(tokens_all, chunks_all)


__all__ = [
    "NL", "ENC_DIM", "N_MELS", "SAMPLE_RATE", "FRAME_S", "VOCAB", "BLANK_ID",
    "DEFAULT_CONFIG", "STREAM_CONFIGS", "StreamConfig", "get_stream_config",
    "DEFAULT_LEFT_WINDOW", "DEFAULT_CACHE_WINDOW", "MIN_SAFE_LOOKAHEAD",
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

