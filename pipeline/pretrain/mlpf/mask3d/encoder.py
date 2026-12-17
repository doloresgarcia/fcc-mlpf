"""Pre-norm transformer encoder over a flat hit-token stream.

Operates on `(total_hits, D)`. Output is also `(total_hits, D)`; the
LightningModule scatters it into `(B, N_max, D)` once for the decoder.

Two attention modes:

1. Full-event (window_size=None) — uses xformers `BlockDiagonalMask` so
   each event attends to all its own hits, no padding waste. Same pattern
   as `Gatr_pf_e_noise.py`.

2. Phi-windowed sliding attention (window_size=W) — uses flash-attn's
   varlen kernel with `window_size=(W//2, W//2)`. Hits are sorted by
   `phi = atan2(y, x)` within each event before the encoder, so each token
   ends up attending to its W//2 phi-neighbors on each side (clamped at
   the event boundary). True sliding window, NOT non-overlapping chunks.

   `window_wrap=True`: alternate layers cycle-roll each event by W//2
   positions. Phi is naturally cyclic on [-π, π], and the rolling brings
   what used to be the wrap boundary (smallest phi ↔ largest phi) into
   the middle of the sequence, giving cross-boundary attention every two
   layers without needing per-layer cyclic padding.

   `window_circular=True`: the window is circular in phi-rank in every layer,
   as the wrapped sliding-window mask of reconstruct-anything: a hit attends
   to the hits of its event within W//2 ranks around the ring. It runs as a
   flash form: events with more than W hits get cyclic padding (copies of their
   last / first W//2 hits at the two ends, mlpf PR #9), events with at most W
   hits get full attention, which is what the circular window is at that size.
   Exact at every event size; checked against the flex-attention form of the
   mask (attention.FlashVarlenSelfAttention.forward_flex). No boundary is left,
   and the roll of `window_wrap` is not applied.
"""
import torch
import torch.nn as nn

from .attention import (
    BlockDiagonalSelfAttention,
    FlashVarlenSelfAttention,
    FFN,
    _xformers,
    _xformers_available,
)


def _roll_perm_per_event(seq_lens, shift, device):
    """Permutation that rolls each event's hits left by `shift` positions.

    Operates on the flat (total_hits,) layout where events are concatenated.
    Inverse is just `inv[perm] = arange`. Used between alternating encoder
    layers so the phi-wrap boundary is mid-event in odd layers.
    """
    parts = []
    offset = 0
    for L in seq_lens:
        if L <= 0:
            continue
        s = shift % L
        if s == 0:
            local = torch.arange(L, device=device, dtype=torch.long)
        else:
            local = torch.cat([
                torch.arange(s, L, device=device, dtype=torch.long),
                torch.arange(0, s, device=device, dtype=torch.long),
            ])
        parts.append(local + offset)
        offset += L
    if not parts:
        return torch.zeros(0, dtype=torch.long, device=device)
    return torch.cat(parts)


def _circular_ctx(seq_lens, half, device):
    """Index tensors of the circular phi window over a stream of phi-sorted events, in flash form.

    The circular window of reconstruct-anything (a node attends to the nodes of its event within
    `half` ranks around the ring) is, for an event of L nodes:
      L >= 2 * half + 1: the plain (half, half) window over the event padded cyclically,
                         [last `half` nodes | event | first `half` nodes] (mlpf PR #9);
      L <= 2 * half:     attention over the whole event (every ring distance is <= half), done
                         without the window; padding would put some nodes twice in one window.
    Returns (big, small): big = (pad_idx, keep_pos, cu_seqlens, max_seqlen) for the padded events,
    where out[keep_pos] = attn(x[pad_idx])[real tokens], and small = (idx, cu_seqlens, max_seqlen)
    for the others; either is None when empty."""
    pad_parts, keep_out, keep_src, pad_lens = [], [], [], []
    small_idx, small_lens = [], []
    offset = offset_pad = 0
    for L in seq_lens:
        L = int(L)
        ar = torch.arange(L, device=device, dtype=torch.long)
        if L >= 2 * half + 1:
            pad_parts.append(torch.cat([ar[L - half:], ar, ar[:half]]) + offset)
            keep_src.append(ar + offset_pad + half)          # real tokens in the padded stream
            keep_out.append(ar + offset)                     # their positions in the event stream
            pad_lens.append(L + 2 * half)
            offset_pad += L + 2 * half
        elif L:
            small_idx.append(ar + offset)
            small_lens.append(L)
        offset += L

    def cu(lens):
        c = torch.zeros(len(lens) + 1, device=device, dtype=torch.int32)
        c[1:] = torch.tensor(lens, device=device, dtype=torch.int32).cumsum(0)
        return c
    big = (torch.cat(pad_parts), torch.cat(keep_out), torch.cat(keep_src), cu(pad_lens), max(pad_lens)) if pad_lens else None
    small = (torch.cat(small_idx), cu(small_lens), max(small_lens)) if small_lens else None
    return big, small


class EncoderLayer(nn.Module):
    """Pre-norm transformer block — or HybridNorm block (arXiv:2503.04598).

    HybridNorm (`hybrid_norm=True`):
      - layer 0:  pre-norm before attention (standard) + pre-norm before FFN.
      - layer ≥1: NO pre-norm before attention (`qkv_norm` inside handles
                  conditioning) + post-norm style on FFN
                  (`x = LN(x); x = x + FFN(x)`).

    `window_size`: when set, the layer uses flash-attn varlen sliding
    window with `(W//2, W//2)` instead of the xformers BlockDiagonal path.
    """

    def __init__(self, dim, num_heads, ffn_mult=4, dropout=0.0,
                 depth=0, hybrid_norm=False, window_size=None):
        super().__init__()
        is_hybrid_subsequent = hybrid_norm and depth > 0
        self.use_pre_norm_attn  = not is_hybrid_subsequent
        self.use_post_norm_dense = is_hybrid_subsequent
        qkv_norm = hybrid_norm

        self.norm1 = nn.LayerNorm(dim) if self.use_pre_norm_attn else nn.Identity()
        self.window_size = int(window_size) if window_size else None
        if self.window_size:
            self.attn = FlashVarlenSelfAttention(
                dim, num_heads, window_size=self.window_size,
                dropout=dropout, qkv_norm=qkv_norm,
            )
        else:
            self.attn = BlockDiagonalSelfAttention(
                dim, num_heads, dropout=dropout, qkv_norm=qkv_norm,
            )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim, mult=ffn_mult, dropout=dropout)

    def forward(self, x_flat, attn_ctx):
        """`attn_ctx` is the BlockDiagonalMask (full path), the tuple
        `(cu_seqlens, max_seqlen)` (windowed path), or `("circular", (big, small))`
        (circular window, `window_circular=True`, see `_circular_ctx`)."""
        normed = self.norm1(x_flat)
        if self.window_size:
            if attn_ctx[0] == "circular":
                # window_circular: padded large events + full attention for small ones (_circular_ctx)
                big, small = attn_ctx[1]
                parts = []
                if big is not None:
                    pad_idx, keep_out, keep_src, cu_pad, max_pad = big
                    parts.append((keep_out, self.attn(normed[pad_idx], cu_pad, max_pad)[keep_src]))
                if small is not None:
                    idx, cu_s, max_s = small
                    parts.append((idx, self.attn(normed[idx], cu_s, max_s, full=True)))
                out = parts[0][1].new_empty(x_flat.shape)      # dtype of the attention (autocast)
                for pos, val in parts:
                    out[pos] = val
                x_flat = x_flat + out
            else:
                cu_seqlens, max_seqlen = attn_ctx
                x_flat = x_flat + self.attn(normed, cu_seqlens, max_seqlen)
        else:
            x_flat = x_flat + self.attn(normed, attn_ctx)
        if self.use_post_norm_dense:
            x_flat = self.norm2(x_flat)
            x_flat = x_flat + self.ffn(x_flat)
        else:
            x_flat = x_flat + self.ffn(self.norm2(x_flat))
        return x_flat


class Encoder(nn.Module):
    def __init__(self, dim, num_heads, num_layers, ffn_mult=4, dropout=0.0,
                 hybrid_norm=False, window_size=None, window_wrap=False,
                 window_circular=False):
        super().__init__()
        self.window_size = int(window_size) if window_size else None
        self.window_wrap = bool(window_wrap)
        # window_circular: circular phi window in every layer (flex-attention
        # mask, see attention.circular_window_block_mask), so hits at phi ~ +pi
        # and phi ~ -pi attend to each other at any event size. Off by default
        # (output unchanged when off); only used when window_size is set. No
        # new weights; needs torch >= 2.5 (flex attention).
        self.window_circular = bool(window_circular)
        self.layers = nn.ModuleList(
            [EncoderLayer(dim, num_heads, ffn_mult, dropout,
                          depth=i, hybrid_norm=hybrid_norm,
                          window_size=self.window_size)
             for i in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x_flat, seq_lens, phi=None):
        if not self.window_size:
            if _xformers_available() and x_flat.is_cuda:     # xformers kernels are CUDA-only
                _, BlockDiagonalMask = _xformers()
                attn_ctx = BlockDiagonalMask.from_seqlens(list(seq_lens))
            else:
                # portable torch-SDPA fallback (no xformers/flash); see attention.py
                attn_ctx = ("sdpa", torch.as_tensor(seq_lens, dtype=torch.long,
                                                    device=x_flat.device))
            for layer in self.layers:
                x_flat = layer(x_flat, attn_ctx)
            return self.final_norm(x_flat)

        if phi is None:
            raise ValueError(
                "Encoder.forward(): `phi` is required when `window_size` is set."
            )

        W = self.window_size
        device = x_flat.device

        # ---- Sort by (event, phi) so position-along-axis = phi-rank ----
        seq_lens_t = torch.as_tensor(seq_lens, device=device, dtype=torch.long)
        batch_ids = torch.repeat_interleave(
            torch.arange(len(seq_lens), device=device, dtype=torch.long),
            seq_lens_t,
        )
        sort_keys = batch_ids.to(torch.float64) * 1e6 + phi.to(torch.float64)
        perm = torch.argsort(sort_keys, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.size(0), device=device)
        x_flat = x_flat[perm]

        # ---- Build cu_seqlens for flash-attn varlen ----
        cu_seqlens = torch.zeros(len(seq_lens) + 1, device=device, dtype=torch.int32)
        cu_seqlens[1:] = seq_lens_t.to(torch.int32).cumsum(0)
        max_seqlen = int(seq_lens_t.max().item()) if seq_lens_t.numel() else 0
        attn_ctx = (cu_seqlens, max_seqlen)
        if self.window_circular:
            # Circular phi window in every layer (index tensors built once per batch); the per-layer
            # roll of window_wrap is then not needed.
            attn_ctx = ("circular", _circular_ctx(seq_lens, W // 2, device))

        # ---- Per-event cycle-roll (only for odd layers if window_wrap) ----
        if self.window_wrap and not self.window_circular:
            roll_perm = _roll_perm_per_event(seq_lens, W // 2, device)
            inv_roll = torch.empty_like(roll_perm)
            inv_roll[roll_perm] = torch.arange(roll_perm.size(0), device=device)

        for i, layer in enumerate(self.layers):
            if self.window_wrap and not self.window_circular and (i % 2 == 1):
                x_flat = x_flat[roll_perm]
                x_flat = layer(x_flat, attn_ctx)
                x_flat = x_flat[inv_roll]
            else:
                x_flat = layer(x_flat, attn_ctx)

        x_flat = self.final_norm(x_flat)
        # Restore original (graph-node) order so downstream uses target's
        # batch_ids / local_idx as-is.
        return x_flat[inv_perm]
