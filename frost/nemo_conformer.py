"""Manual replica of the AI4Bharat IndicConformer Hindi encoder (NeMo).

Reconstructed from the checkpoint's own model_config.yaml + weight shapes:
  frontend : AudioToMelSpectrogramPreprocessor (80 mel, n_fft 512, win 400,
             hop 160, hann, per_feature utterance normalization)
  pre_encode: striding Conv2d subsampling x4 (1->512->512, k3 s2) + Linear
  layers   : 17x ConformerLayer (FF1/2 macaron x0.5, conv module k31,
             Transformer-XL-style rel-pos attention, norm_out per layer)
  head     : CTC Conv1d 512->5633 (Hindi slice offset 1536, blank 5632)

No final encoder LN exists in this checkpoint (verified: no such tensor).
Attention scaling / sinusoid conventions follow NeMo's MultiHeadAttention;
the replica is validated numerically against the sherpa ONNX export
(experiments/validate_nemo_replica.py) before any density claim uses it.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

REL_OFFSET_MODE = "T"  # "T" | "maxlen5000" | "half5000" (sweep knob, see _rel_attention)

D_MODEL = 512
N_HEADS = 8
D_HEAD = D_MODEL // N_HEADS
N_LAYERS = 17
CONV_KERNEL = 31
SR = 16000
N_FFT = 512
WIN = 400
HOP = 160
N_MELS = 80
HINDI_OFFSET = 1536
BLANK_ID = 5632
VOCAB = 5633


# ---------------------------------------------------------------- frontend
def mel_frontend(wave: torch.Tensor, fb: torch.Tensor, window: torch.Tensor,
                 *, normalize: str = "per_feature") -> torch.Tensor:
    """wave: (T,) float32 16kHz -> mel (80, Tmel) torch.stft formulation."""
    spec = torch.stft(wave, n_fft=N_FFT, hop_length=HOP, win_length=WIN,
                      window=window, center=True, return_complex=True)
    mag_sq = spec.abs() ** 2  # (257, Tmel)
    mel = torch.matmul(fb[0], mag_sq)  # (80, Tmel)
    logmel = torch.log(mel + 1e-5)
    if normalize == "per_feature":
        mean = logmel.mean(dim=-1, keepdim=True)
        std = logmel.std(dim=-1, keepdim=True)  # unbiased (torch default)
        logmel = (logmel - mean) / std
    elif normalize == "per_feature_pop":
        mean = logmel.mean(dim=-1, keepdim=True)
        std = logmel.std(dim=-1, keepdim=True, unbiased=False)
        logmel = (logmel - mean) / std
    elif normalize != "none":
        raise ValueError(normalize)
    return logmel


# ------------------------------------------------------------------ encoder
def _sinusoid_table(length: int, dim: int, device, mode: str = "interleaved",
                    values: torch.Tensor | None = None) -> torch.Tensor:
    if values is not None:
        pos = values.to(dtype=torch.float32)[:, None]
    else:
        pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    if mode == "split":
        half = dim // 2
        div = torch.exp(torch.arange(half, device=device, dtype=torch.float32)
                        * (-math.log(10000.0) / dim))
        return torch.cat([torch.sin(pos * div), torch.cos(pos * div)], dim=-1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32)
                    * (-math.log(10000.0) / dim))
    emb = torch.zeros(length, dim, device=device)
    emb[:, 0::2] = torch.sin(pos * div)
    emb[:, 1::2] = torch.cos(pos * div[: emb[:, 1::2].shape[1]])
    return emb


def _rel_attention(layer_sd: dict, x: torch.Tensor, scale_mode: str = "div_only",
                   rel_sign: int = -1, sinusoid_mode: str = "interleaved",
                   use_u: bool = True, use_v: bool = True,
                   right_ctx: int | None = None) -> torch.Tensor:
    """Transformer-XL-style rel-pos attention (NeMo MultiHeadAttention).

    x: (T, D) single utterance (batch folded into time-major ops).
    score[q,k] = q.k + q.R[k-q] + u.k + v.R[k-q]   (per head)
    """
    T, D = x.shape
    H, dh = N_HEADS, D_HEAD

    def lin(name, inp):
        w = layer_sd[f"self_attn.{name}.weight"]
        out = inp @ w.T
        b = layer_sd.get(f"self_attn.{name}.bias")
        return out + b if b is not None else out

    q = lin("linear_q", x).view(T, H, dh).transpose(0, 1)  # H,T,dh
    k = lin("linear_k", x).view(T, H, dh).transpose(0, 1)
    v = lin("linear_v", x).view(T, H, dh).transpose(0, 1)
    # NeMo RelPositionalEncoding: table built from signed distance VALUES
    # descending [+(L-1) .. -(L-1)]; rel_shift then picks R[-d] for d=k-q,
    # i.e. R over signed distances ascending [-(T-1) .. +(T-1)] with
    # sinusoid evaluated at the signed distance itself.
    dists = torch.arange(-(T - 1), T, device=x.device, dtype=torch.float32)
    rel_table = _sinusoid_table(2 * T - 1, D, x.device, mode=sinusoid_mode, values=dists)
    _off = T - 1
    R = rel_table @ layer_sd["self_attn.linear_pos.weight"].T  # (2T-1, D), no bias
    R = R.view(rel_table.shape[0], H, dh).transpose(0, 1)  # H, table_len, dh

    # gathered Rrel[q,k] = R[k-q+T-1], chunked over q to bound memory
    u = layer_sd["self_attn.pos_bias_u"]  # H,dh
    vb = layer_sd["self_attn.pos_bias_v"]  # H,dh
    outs = []
    chunk = 32
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        # rel distance d = k - q_abs ; index = d + T - 1
        qpos = torch.arange(s, e, device=x.device)[:, None]
        kpos = torch.arange(T, device=x.device)[None, :]
        idx = (rel_sign * (kpos - qpos) + _off).clamp(0, rel_table.shape[0] - 1)  # (qc, T)
        Rrel = R[:, idx, :]  # H, qc, T, dh
        qc = q[:, s:e, :]
        # NeMo: scores = ((q+u).k + (q+v).R_rel) / sqrt(d_k), no q prescale.
        # (scale_mode kept for sweep compatibility; "div_only" is exact NeMo.)
        q_u = qc + (u[:, None, :] if use_u else 0.0)
        q_v = qc + (vb[:, None, :] if use_v else 0.0)
        if scale_mode == "pre_only":
            q_u = q_u * math.sqrt(dh)
            q_v = q_v * math.sqrt(dh)
            score = (torch.einsum("hqd,hkd->hqk", q_u, k)
                     + torch.einsum("hqd,hqkd->hqk", q_v, Rrel))
        elif scale_mode == "none":
            score = (torch.einsum("hqd,hkd->hqk", q_u, k)
                     + torch.einsum("hqd,hqkd->hqk", q_v, Rrel))
        else:  # div_only (NeMo exact) and pre_div (legacy: prescale then divide)
            if scale_mode == "pre_div":
                q_u = q_u * math.sqrt(dh)
                q_v = q_v * math.sqrt(dh)
            score = (torch.einsum("hqd,hkd->hqk", q_u, k)
                     + torch.einsum("hqd,hqkd->hqk", q_v, Rrel)) / math.sqrt(dh)
        if right_ctx is not None:
            score = score.masked_fill((kpos - qpos) > right_ctx, -1e4)
        attn = torch.softmax(score, dim=-1)
        outs.append(torch.einsum("hqk,hkd->hqd", attn, v))
    att = torch.cat(outs, dim=1)  # H,T,dh
    att = att.transpose(0, 1).reshape(T, D)
    return lin("linear_out", att)


def _ln(sd: dict, prefix: str, x: torch.Tensor) -> torch.Tensor:
    w = sd[f"{prefix}.weight"]
    b = sd[f"{prefix}.bias"]
    return F.layer_norm(x, (x.shape[-1],), w, b, 1e-5)


def _ffn(sd: dict, prefix: str, x: torch.Tensor, act: str = "swish") -> torch.Tensor:
    h = F.linear(x, sd[f"{prefix}.linear1.weight"], sd[f"{prefix}.linear1.bias"])
    h = F.silu(h) if act == "swish" else F.gelu(h)
    return F.linear(h, sd[f"{prefix}.linear2.weight"], sd[f"{prefix}.linear2.bias"])


def _conv_module(sd: dict, x: torch.Tensor, conv_mode: str = "sym") -> torch.Tensor:
    # x: (T, D)
    h = x.T.unsqueeze(0)  # 1,D,T
    h = F.conv1d(h, sd["conv.pointwise_conv1.weight"], sd["conv.pointwise_conv1.bias"])
    a, b = h.chunk(2, dim=1)
    h = a * torch.sigmoid(b)  # GLU
    if conv_mode == "causal":
        # NeMo [30,0] left-only padding, same weights (lag-shift variant C(a))
        h = F.pad(h, (CONV_KERNEL - 1, 0))
        h = F.conv1d(h, sd["conv.depthwise_conv.weight"], sd["conv.depthwise_conv.bias"],
                     padding=0, groups=D_MODEL)
    elif conv_mode == "trunc":
        # Centre-aligned truncation C(b): keep taps lags -15..0 (16 of 31)
        w = sd["conv.depthwise_conv.weight"][:, :, : CONV_KERNEL // 2 + 1]
        h = F.pad(h, (CONV_KERNEL // 2, 0))
        h = F.conv1d(h, w, sd["conv.depthwise_conv.bias"], padding=0, groups=D_MODEL)
    elif conv_mode.startswith("dcc"):
        # Recipe B: within-chunk future only; left cache carried across chunks.
        chunk = int(conv_mode[3:])
        w = sd["conv.depthwise_conv.weight"]
        b = sd["conv.depthwise_conv.bias"]
        outs = []
        T = h.shape[-1]
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            left = h[:, :, max(0, s - CONV_KERNEL // 2):e]
            if s - CONV_KERNEL // 2 < 0:
                left = F.pad(left, (CONV_KERNEL // 2 - s, 0))
            seg = F.pad(left, (0, CONV_KERNEL // 2))
            y = F.conv1d(seg, w, b, padding=0, groups=D_MODEL)
            # y[p] is centered at global frame s+p (left history included in seg)
            outs.append(y[:, :, : e - s])
        h = torch.cat(outs, dim=-1)
    else:
        h = F.conv1d(h, sd["conv.depthwise_conv.weight"], sd["conv.depthwise_conv.bias"],
                     padding=CONV_KERNEL // 2, groups=D_MODEL)
    h = F.batch_norm(h, sd["conv.batch_norm.running_mean"], sd["conv.batch_norm.running_var"],
                     sd["conv.batch_norm.weight"], sd["conv.batch_norm.bias"], False, 0.0, 1e-5)
    h = F.silu(h)
    h = F.conv1d(h, sd["conv.pointwise_conv2.weight"], sd["conv.pointwise_conv2.bias"])
    return h[0].T


def conformer_layer(sd: dict, x: torch.Tensor, keep: list | None = None, layer_idx: int = -1,
                    scale_mode: str = "div_only", ffn_act: str = "swish",
                    layer_order: str = "attn_first", rel_sign: int = -1,
                    sinusoid_mode: str = "interleaved", use_u: bool = True,
                    use_v: bool = True, attn_right: int | None = None,
                    conv_mode: str = "sym") -> torch.Tensor:
    """One NeMo ConformerLayer. If keep is not None, append output copy."""
    residual = x
    x = _ffn(sd, "feed_forward1", _ln(sd, "norm_feed_forward1", x), act=ffn_act)
    x = residual + 0.5 * x

    def _attn_block(inp):
        xn = _ln(sd, "norm_self_att", inp)
        return inp + _rel_attention(sd, xn, scale_mode=scale_mode, rel_sign=rel_sign,
                                     sinusoid_mode=sinusoid_mode, use_u=use_u, use_v=use_v,
                                     right_ctx=attn_right)

    def _conv_block(inp):
        return inp + _conv_module(sd, _ln(sd, "norm_conv", inp), conv_mode=conv_mode)

    if layer_order == "attn_first":
        x = _attn_block(x)
        x = _conv_block(x)
    else:  # conv_first (empirically better vs sherpa export; see sweep)
        x = _conv_block(x)
        x = _attn_block(x)

    residual = x
    x = _ffn(sd, "feed_forward2", _ln(sd, "norm_feed_forward2", x), act=ffn_act)
    x = residual + 0.5 * x

    x = _ln(sd, "norm_out", x)
    if keep is not None:
        keep.append((layer_idx, x.detach().clone()))
    return x


def pre_encode(mel: torch.Tensor, sd: dict, padding: int = 1,
               reshape_mode: str = "cf", act2: bool = True) -> torch.Tensor:
    """mel: (80, T) -> (T4, 512) striding subsampling.

    reshape_mode: "cf" = (T', C, F') channel-major flatten (default);
    "fc" = (T', F', C) freq-major flatten (variant under test).
    """
    # Graph layout (verified via ONNX attrs): input (80,T) -> Transpose
    # [0,2,1] -> (T,80) -> Unsqueeze(1) -> conv2d over (time, freq) axes.
    x = mel.transpose(0, 1).unsqueeze(0).unsqueeze(0)  # 1,1,T,80
    x = F.relu(F.conv2d(x, sd["pre_encode.conv.0.weight"], sd["pre_encode.conv.0.bias"],
                        stride=2, padding=padding))
    x = F.conv2d(x, sd["pre_encode.conv.2.weight"], sd["pre_encode.conv.2.bias"],
                 stride=2, padding=padding)
    if act2:
        x = F.relu(x)
    # graph Transpose [0,2,1,3]: (1,C,T',F') -> (1,T',C,F') -> reshape (T', C*F')
    if reshape_mode == "fc":
        x = x[0].permute(1, 2, 0).reshape(x.shape[2], -1)
    else:
        x = x[0].permute(1, 0, 2).reshape(x.shape[2], -1)
    return F.linear(x, sd["pre_encode.out.weight"], sd["pre_encode.out.bias"])


def encoder_forward(sd: dict, mel: torch.Tensor, keep: list | None = None,
                    scale_mode: str = "div_only", input_scale: float = math.sqrt(D_MODEL),
                    ffn_act: str = "swish", layer_order: str = "attn_first",
                    rel_sign: int = -1, sinusoid_mode: str = "interleaved",
                    use_u: bool = True, use_v: bool = True,
                    attn_right: int | None = None, conv_mode: str = "sym",
                    trunc_from: int = 0, trunc_to: int = N_LAYERS) -> torch.Tensor:
    """mel (80,T) -> encoder output (T4,512); optionally record per-layer outs.

    attn_right/conv_mode truncation applies only to layers in [trunc_from, trunc_to).
    """
    x = pre_encode(mel, sd) * input_scale
    for i in range(N_LAYERS):
        prefix = {k[len(f"layers.{i}."):]: v for k, v in sd.items() if k.startswith(f"layers.{i}.")}
        in_range = trunc_from <= i < trunc_to
        x = conformer_layer(prefix, x, keep=keep, layer_idx=i, scale_mode=scale_mode,
                            ffn_act=ffn_act, layer_order=layer_order, rel_sign=rel_sign,
                            sinusoid_mode=sinusoid_mode, use_u=use_u, use_v=use_v,
                            attn_right=attn_right if in_range else None,
                            conv_mode=conv_mode if in_range else "sym")
    return x
