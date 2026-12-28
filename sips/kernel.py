"""Fused Triton kernel for the SIPS chamfer on CUDA.

For every patch p of one side it finds the cheapest partner q on the other side,

    c(p, q) = (1 - z_p . z'_q + lam * |pos_p - pos_q|^2) * (1 + |w_p - w'_q|),

in tiles: the dot products, the position and weight terms and the running minimum stay on chip, so the
(P, Q) cost table is never written to memory. The dot products run in fp16 with fp32 accumulation. Without
gradients the kernel's minimum costs give the distance directly. When a gradient is needed, the kernel's choice of
partner is kept and that partner's cost is recomputed in fp32 PyTorch, so the gradient flows to the chosen entry, as
a min does in the dense version.
"""
import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only or Mac installs
    triton = None


def available(z):
    """True if the fused kernel can run on patch features z (B, P, C): CUDA, Triton installed, C a power of two
    of at least 16 (tl.dot tiles), and not disabled with SIPS_NO_TRITON=1."""
    C = z.shape[-1]
    return (triton is not None and z.is_cuda and C >= 16 and C & (C - 1) == 0
            and not os.environ.get('SIPS_NO_TRITON'))


if triton is not None:
    @triton.autotune(
        configs=[triton.Config({'BP': bp, 'BQ': bq}, num_warps=w, num_stages=s)
                 for bp, bq, w, s in [(64, 64, 4, 2), (64, 128, 8, 2), (128, 64, 8, 2), (32, 64, 4, 2),
                                      (64, 32, 4, 3)]],
        key=['P', 'Q', 'C'])
    @triton.jit
    def _argmin_kernel(A, B, WA, WB, POS_A, POS_B, IDX, VAL, P, Q, lam,
                       sab, sap, sbb, sbq, swab, swbb,
                       C: tl.constexpr, BP: tl.constexpr, BQ: tl.constexpr):
        b = tl.program_id(0)
        offs_p = tl.program_id(1) * BP + tl.arange(0, BP)
        mp = offs_p < P
        offs_c = tl.arange(0, C)
        a = tl.load(A + b * sab + offs_p[:, None] * sap + offs_c[None, :], mask=mp[:, None], other=0.)
        wa = tl.load(WA + b * swab + offs_p, mask=mp, other=0.)
        ax = tl.load(POS_A + offs_p * 2, mask=mp, other=0.)
        ay = tl.load(POS_A + offs_p * 2 + 1, mask=mp, other=0.)
        best = tl.full([BP], float('inf'), tl.float32)
        bidx = tl.zeros([BP], tl.int32)
        for q0 in range(0, Q, BQ):
            offs_q = q0 + tl.arange(0, BQ)
            mq = offs_q < Q
            bt = tl.load(B + b * sbb + offs_q[None, :] * sbq + offs_c[:, None], mask=mq[None, :], other=0.)
            s = tl.dot(a, bt)                                       # (BP, BQ) fp32 accumulate
            wb = tl.load(WB + b * swbb + offs_q, mask=mq, other=0.)
            bx = tl.load(POS_B + offs_q * 2, mask=mq, other=0.)
            by = tl.load(POS_B + offs_q * 2 + 1, mask=mq, other=0.)
            dx = ax[:, None] - bx[None, :]
            dy = ay[:, None] - by[None, :]
            c = (1. - s + lam * (dx * dx + dy * dy)) * (1. + tl.abs(wa[:, None] - wb[None, :]))
            c = tl.where(mq[None, :], c, float('inf'))
            m = tl.min(c, axis=1)
            i = tl.argmin(c, axis=1).to(tl.int32) + q0
            upd = m < best
            best = tl.where(upd, m, best)
            bidx = tl.where(upd, i, bidx)
        tl.store(IDX + b * P + offs_p, bidx, mask=mp)
        tl.store(VAL + b * P + offs_p, best, mask=mp)

    @triton.autotune(
        configs=[triton.Config({'BP': bp, 'BQ': bq}, num_warps=w, num_stages=s)
                 for bp, bq, w, s in [(64, 64, 4, 2), (64, 128, 8, 2), (128, 64, 8, 2), (32, 64, 4, 2),
                                      (64, 32, 4, 3)]],
        key=['P', 'Q', 'C'], restore_value=['VB'])   # VB starts at +inf on every tuning run
    @triton.jit
    def _both_kernel(A, B, WA, WB, POS_A, POS_B, VA, VB, P, Q, lam,
                     sab, sap, sbb, sbq, swab, swbb,
                     C: tl.constexpr, BP: tl.constexpr, BQ: tl.constexpr):
        """Both directions in one pass: each tile's dot products give the row minima (a -> b) in registers and
        the column minima (b -> a) through an atomic min into VB, which starts at +inf."""
        b = tl.program_id(0)
        offs_p = tl.program_id(1) * BP + tl.arange(0, BP)
        mp = offs_p < P
        offs_c = tl.arange(0, C)
        a = tl.load(A + b * sab + offs_p[:, None] * sap + offs_c[None, :], mask=mp[:, None], other=0.)
        wa = tl.load(WA + b * swab + offs_p, mask=mp, other=0.)
        ax = tl.load(POS_A + offs_p * 2, mask=mp, other=0.)
        ay = tl.load(POS_A + offs_p * 2 + 1, mask=mp, other=0.)
        best = tl.full([BP], float('inf'), tl.float32)
        for q0 in range(0, Q, BQ):
            offs_q = q0 + tl.arange(0, BQ)
            mq = offs_q < Q
            bt = tl.load(B + b * sbb + offs_q[None, :] * sbq + offs_c[:, None], mask=mq[None, :], other=0.)
            s = tl.dot(a, bt)
            wb = tl.load(WB + b * swbb + offs_q, mask=mq, other=0.)
            bx = tl.load(POS_B + offs_q * 2, mask=mq, other=0.)
            by = tl.load(POS_B + offs_q * 2 + 1, mask=mq, other=0.)
            dx = ax[:, None] - bx[None, :]
            dy = ay[:, None] - by[None, :]
            c = (1. - s + lam * (dx * dx + dy * dy)) * (1. + tl.abs(wa[:, None] - wb[None, :]))
            c = tl.where(mp[:, None] & mq[None, :], c, float('inf'))
            best = tl.minimum(best, tl.min(c, axis=1))
            tl.atomic_min(VB + b * Q + offs_q, tl.min(c, axis=0), mask=mq)
        tl.store(VA + b * P + offs_p, best, mask=mp)


def _argmin(za, wa, zb, wb, pos, lam):
    """(B, P) index (int64) and cost (fp32, from fp16 dot products) of each a-patch's cheapest b-patch.
    A side with batch 1 is broadcast (stride 0). Features are cast to fp16 here unless they already are."""
    B = max(za.shape[0], zb.shape[0])
    P, C = za.shape[1], za.shape[2]
    Q = zb.shape[1]
    za, zb = (t.detach().to(torch.float16).contiguous() for t in (za, zb))
    wa, wb = wa.float().contiguous(), wb.float().contiguous()
    pos = pos.float().contiguous()
    idx = torch.empty(B, P, dtype=torch.int32, device=za.device)
    val = torch.empty(B, P, dtype=torch.float32, device=za.device)
    sb = lambda t, s: 0 if t.shape[0] == 1 else s   # noqa: E731  batch-1 side is broadcast
    grid = lambda meta: (B, triton.cdiv(P, meta['BP']))  # noqa: E731
    _argmin_kernel[grid](za, zb, wa, wb, pos, pos, idx, val, P, Q, float(lam),
                         sb(za, za.stride(0)), za.stride(1), sb(zb, zb.stride(0)), zb.stride(1),
                         sb(wa, wa.stride(0)), sb(wb, wb.stride(0)), C=C)
    return idx.long(), val


def _matched_cost(za, wa, zb, wb, pos, idx, lam):
    """(B, P) fp32 cost of each a-patch's chosen partner idx on side b (differentiable in za, zb)."""
    B = idx.shape[0]
    za, zb = za.float().expand(B, -1, -1), zb.float().expand(B, -1, -1)
    wa, wb = wa.float().expand(B, -1), wb.float().expand(B, -1)
    zq = torch.gather(zb, 1, idx[..., None].expand(-1, -1, zb.shape[-1]))
    d2 = ((pos[None] - pos[idx]) ** 2).sum(-1)
    return (1 - (za * zq).sum(-1) + lam * d2) * (1 + (wa - torch.gather(wb, 1, idx)).abs())


def _min_both(za, wa, zb, wb, pos, lam):
    """(B, P) and (B, Q) fp32 minimum costs in both directions, from one pass over the dot products."""
    B = max(za.shape[0], zb.shape[0])
    P, C = za.shape[1], za.shape[2]
    Q = zb.shape[1]
    za, zb = (t.detach().to(torch.float16).contiguous() for t in (za, zb))
    wa, wb = wa.float().contiguous(), wb.float().contiguous()
    pos = pos.float().contiguous()
    va = torch.empty(B, P, dtype=torch.float32, device=za.device)
    vb = torch.full((B, Q), float('inf'), dtype=torch.float32, device=za.device)
    sb = lambda t, s: 0 if t.shape[0] == 1 else s   # noqa: E731
    grid = lambda meta: (B, triton.cdiv(P, meta['BP']))  # noqa: E731
    _both_kernel[grid](za, zb, wa, wb, pos, pos, va, vb, P, Q, float(lam),
                       sb(za, za.stride(0)), za.stride(1), sb(zb, zb.stride(0)), zb.stride(1),
                       sb(wa, wa.stride(0)), sb(wb, wb.stride(0)), C=C)
    return va, vb


def chamfer_fused(za, wa, zb, wb, pos, lam):
    """(B,) SIPS distances from patch weights wa / wb (already alpha-weighted) with the fused kernel.
    Without gradients one pass gives the minimum costs in both directions. When za or zb needs a gradient, each
    direction's partners are found separately and their costs recomputed in fp32 PyTorch, so the gradient flows."""
    if torch.is_grad_enabled() and (za.requires_grad or zb.requires_grad):
        ab = _matched_cost(za, wa, zb, wb, pos, _argmin(za, wa, zb, wb, pos, lam)[0], lam)
        ba = _matched_cost(zb, wb, za, wa, pos, _argmin(zb, wb, za, wa, pos, lam)[0], lam)
    else:
        ab, ba = _min_both(za, wa, zb, wb, pos, lam)
    B = ab.shape[0]
    wa, wb = wa.float().expand(B, -1), wb.float().expand(B, -1)
    return (ab * wa).sum(1) / wa.sum(1) + (ba * wb).sum(1) / wb.sum(1)
