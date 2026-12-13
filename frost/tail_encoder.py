"""Per-layer tail-recompute encoder for Whisper (transformers v5 layout).

Streaming simulation with a frozen-prefix horizon:
  * Audio arrives as mel prefixes (30 s-pad semantics, as trained).
  * Each encoder layer caches its full-length output state. Positions
    older than the horizon (in encoder frames) are locked forever;
    only tail positions are recomputed through each layer, with
    attention queries from the tail and K/V over all positions.
  * horizon=None locks nothing (tail = everything) and must reproduce
    the stock encoder output exactly — the equivalence self-check.

Layer math replicates transformers WhisperEncoderLayer (pre-norm):
  h = LN1(x); h = x + Attn(h); h = h + MLP(LN2(h))   (dropout off, eval)
Embeddings replicate WhisperEncoder: gelu(conv2(gelu(conv1(mel))))
+ positional slice. Final enc.layer_norm applied on output.

Prototype honesty: embeddings are recomputed for the full padded mel on
every push (conv cost reported separately in experiments); a production
version would slice conv windows incrementally (receptive field ±2 mel
frames per encoder position).
"""

from __future__ import annotations

import torch


class TailRecomputeEncoder:
    def __init__(self, encoder, horizon_enc: int | None):
        self.enc = encoder
        self.horizon = horizon_enc  # None = never lock (full recompute)
        self._states: list[torch.Tensor] | None = None  # per-layer (L, d), batch=1
        self._emb_state: torch.Tensor | None = None  # (L, d)
        self.locked_until = 0
        self.positions_processed = 0  # sum of tail lengths over layers/pushes
        self.pushes = 0

    def _embeddings(self, mel_padded: torch.Tensor) -> torch.Tensor:
        enc = self.enc
        x = torch.nn.functional.gelu(enc.conv1(mel_padded))
        x = torch.nn.functional.gelu(enc.conv2(x))
        x = x.permute(0, 2, 1)
        pos = enc.embed_positions.weight[: x.shape[1]]
        return x + pos.unsqueeze(0)

    @torch.no_grad()
    def push(self, mel_padded: torch.Tensor, t_mel: int) -> torch.Tensor:
        """Advance with mel prefix of length t_mel (already 3000-padded).

        Returns current encoder output (1, 1500, d) after final LN.
        """
        self.pushes += 1
        enc = self.enc
        emb = self._embeddings(mel_padded)  # (1, L, d)
        L, d = emb.shape[1], emb.shape[2]
        lock_before = self.locked_until
        if self._emb_state is None:
            self._emb_state = emb[0].clone()
            self._states = [torch.zeros(L, d) for _ in enc.layers]
        else:
            self._emb_state[lock_before:] = emb[0, lock_before:]
        inp = self._emb_state.unsqueeze(0)
        for li, layer in enumerate(enc.layers):
            tail = inp[:, lock_before:, :]
            self.positions_processed += tail.shape[1]
            norm_tail = layer.self_attn_layer_norm(tail)
            norm_all = layer.self_attn_layer_norm(inp)
            attn_out = layer.self_attn(
                hidden_states=norm_tail, key_value_states=norm_all,
                attention_mask=None)[0]
            h = tail + attn_out
            residual = h
            h = layer.final_layer_norm(h)
            h = layer.fc2(layer.activation_fn(layer.fc1(h)))
            h = residual + h
            state = self._states[li]
            state[lock_before:] = h[0]
            inp = state.unsqueeze(0)
        if self.horizon is not None:
            t_enc = t_mel // 2
            self.locked_until = min(L, max(lock_before, t_enc - self.horizon))
        return enc.layer_norm(self._states[-1].unsqueeze(0))
