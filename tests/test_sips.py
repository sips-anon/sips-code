"""Kernel checks (no download) and, with SIPS_FULL=1, checks of the full model (downloads DINOv2 ViT-L/14)."""
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from sips import chamfer, patch_weights
from sips.model import grid_d2

EX = Path(__file__).resolve().parents[1] / 'examples'


def rand_emb(B, P=16, C=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(B, P, C, generator=g), dim=-1), (torch.rand(B, P, generator=g) > 0.5).float()


def test_self_distance_is_zero():
    z, m = rand_emb(3)
    assert torch.allclose(chamfer(z, m, z, m, D2=grid_d2(4)), torch.zeros(3), atol=1e-6)


def test_symmetric_and_positive():
    (za, ma), (zb, mb) = rand_emb(2, seed=1), rand_emb(2, seed=2)
    D2 = grid_d2(4)
    d1, d2 = chamfer(za, ma, zb, mb, D2=D2), chamfer(zb, mb, za, ma, D2=D2)
    assert torch.allclose(d1, d2, atol=1e-6) and (d1 > 0).all()


def test_broadcast_batch_one():
    (za, ma), (zb, mb) = rand_emb(1, seed=1), rand_emb(4, seed=2)
    D2 = grid_d2(4)
    full = chamfer(za.expand(4, -1, -1), ma.expand(4, -1), zb, mb, D2=D2)
    assert torch.allclose(chamfer(za, ma, zb, mb, D2=D2), full, atol=1e-6)


def test_empty_mask_is_uniform():
    w = patch_weights(torch.zeros(1, 5), 1.0)
    assert torch.allclose(w, torch.full((1, 5), 0.5))


@pytest.mark.skipif(not os.environ.get('SIPS_FULL'), reason='set SIPS_FULL=1 to download DINOv2 and run the model')
def test_full_model_prefers_same_pose():
    from sips import sips
    model, preprocess = sips(device='cpu')
    with torch.no_grad():
        q = preprocess(EX / 'query.jpg')
        near = model(q, preprocess(EX / 'other_chair_same_pose.jpg'))
        far = model(q, preprocess(EX / 'same_chair_turned.jpg'))
        assert model(q, q).abs().item() < 1e-5
    assert near.item() < far.item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the fused Triton kernel needs a CUDA GPU')
def test_fused_kernel_matches_dense():
    from sips.model import grid_pos
    from sips import kernel
    g = torch.Generator(device='cuda').manual_seed(0)
    za = F.normalize(torch.randn(1, 576, 256, generator=g, device='cuda'), dim=-1)
    zb = F.normalize(torch.randn(16, 576, 256, generator=g, device='cuda'), dim=-1)
    ma, mb = torch.rand(1, 576, generator=g, device='cuda'), torch.rand(16, 576, generator=g, device='cuda')
    assert kernel.available(za)
    dense = chamfer(za, ma, zb, mb, D2=grid_d2(24, 'cuda'))
    fused = chamfer(za, ma, zb, mb, pos=grid_pos(24, 'cuda'))
    assert torch.allclose(dense, fused, rtol=1e-4)
    x = za.clone().requires_grad_(True)
    chamfer(x, ma, zb, mb, pos=grid_pos(24, 'cuda')).sum().backward()
    y = za.clone().requires_grad_(True)
    chamfer(y, ma, zb, mb, D2=grid_d2(24, 'cuda')).sum().backward()
    assert torch.allclose(x.grad, y.grad, rtol=1e-3, atol=1e-6)
