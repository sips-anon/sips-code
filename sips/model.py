"""SIPS: a shape-in-pose image distance on DINOv2 patch features.

Each image becomes a set of patches: DINOv2 ViT-L/14 block-23 tokens at 504 px, average-pooled to a 24 x 24 grid,
projected on a fixed 256-d PCA basis and unit-normalized. A frozen linear head on the same tokens gives each patch
its object fraction m. The distance is a weighted chamfer between the two sets:

    w = alpha * m + (1 - alpha) * (1 - m)
    c(p, q) = (1 - cos(z_p, z_q) + lam * |pos_p - pos_q|^2) * (1 + |w_p - w_q|)
    d(I, I') = sum_p w_p min_q c(p, q) / sum_p w_p  +  the same from I' to I

lam = 2 is the released setting. alpha = 1 compares the objects, 0 the surroundings (e.g. room layout).
"""
from importlib import resources

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

from . import kernel

LAM = 2.0
ALPHA = 1.0
GRID = 24
INPUT_SIZE = 504   # backbone input (36 x 36 patches of 14 px)
MASK_RES = 512     # the mask head's logits are thresholded at this resolution
LAYER = 23         # DINOv2 ViT-L/14 block whose patch tokens are used
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------------------------- the distance

def grid_pos(grid, device=None):
    """(G*G, 2) patch centres of a G x G grid in [-1, 1], row-major."""
    lin = torch.linspace(-1, 1, grid)
    return torch.stack(torch.meshgrid(lin, lin, indexing='ij'), -1).flatten(0, 1).to(device)


def grid_d2(grid, device=None):
    """(G*G, G*G) squared distances between the patch centres of a G x G grid in [-1, 1]."""
    pos = grid_pos(grid)
    return (torch.cdist(pos, pos) ** 2).to(device)


def patch_weights(m, alpha):
    """w = alpha m + (1 - alpha)(1 - m) of (B, P) object fractions m. An empty mask, or weights that all vanish,
    count as uniform (w = 0.5) instead of giving 0 / 0."""
    m = torch.where(m.sum(-1, keepdim=True) <= 0, torch.full_like(m, 0.5), m)
    w = alpha * m + (1 - alpha) * (1 - m)
    return torch.where(w.sum(-1, keepdim=True) <= 0, torch.full_like(w, 0.5), w)


def chamfer(za, ma, zb, mb, alpha=ALPHA, lam=LAM, D2=None, pos=None):
    """(B,) SIPS distances between rows a[i] and b[i]; a side with batch 1 is broadcast against the other.
    za (B, P, C) / zb (B, Q, C) unit patch features, ma (B, P) / mb (B, Q) object fractions. The position term uses
    pos (P, 2) patch centres (grid_pos; both sides on the same grid) or D2 (P, Q) their squared distances (grid_d2).
    With pos on a CUDA device and Triton installed, the fused kernel (sips.kernel) is used."""
    wa, wb = patch_weights(ma, alpha), patch_weights(mb, alpha)
    if pos is not None and kernel.available(za):
        return kernel.chamfer_fused(za, wa, zb, wb, pos, lam)
    if D2 is None and pos is not None:
        D2 = torch.cdist(pos.float(), pos.float()) ** 2
    c = 1 - za.float() @ zb.float().transpose(-1, -2)
    if D2 is not None:
        c = c + lam * D2
    # each patch's cheapest partner on the other side; matching across the weighting's boundary costs more.
    # The penalised table is the same for both directions, so it is built once.
    c = c * (1 + (wa[:, :, None] - wb[:, None, :]).abs())
    return (c.amin(2) * wa).sum(1) / wa.sum(1) + (c.amin(1) * wb).sum(1) / wb.sum(1)


# ----------------------------------------------------------------------------------------------- the model

class MaskHead(nn.Module):
    """Linear foreground probe on the block-23 tokens: BatchNorm, then a 1x1 conv to one logit."""

    def __init__(self, C=1024):
        super().__init__()
        self.bn = nn.BatchNorm2d(C)
        self.out = nn.Conv2d(C, 1, 1)

    def forward(self, f):
        return self.out(self.bn(f))


def _weights(name):
    with resources.files('sips').joinpath('weights', name).open('rb') as f:
        return torch.load(f, map_location='cpu', weights_only=True)


class SIPS(nn.Module):
    """model(img1, img2) -> (B,) distances of [0, 1] images (B, 3, H, W), square, any size (preprocess gives 512).
    embed(x) -> {'z', 'm'} once per image and pair / matrix on the embeddings, for retrieval over many images."""

    def __init__(self, lam=LAM, alpha=ALPHA, device=None, grid=GRID):
        super().__init__()
        self.lam, self.alpha, self.grid = float(lam), float(alpha), grid
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
        self.mask_head = MaskHead()
        self.mask_head.load_state_dict(_weights('mask_head.pt'))
        basis = _weights('pca_basis.pt')
        self.register_buffer('mu', basis['mu'])
        self.register_buffer('V', basis['V'])
        self.register_buffer('D2', grid_d2(grid))
        self.register_buffer('pos', grid_pos(grid))
        self.prep = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.Normalize(mean=MEAN, std=STD)])
        self.eval().requires_grad_(False)
        if device is not None:
            self.to(device)

    @property
    def device(self):
        return self.mu.device

    def tokens(self, x):
        """(B, 1024, 36, 36) fp32 block-23 patch tokens (bf16 autocast on CUDA)."""
        x = self.prep(x.to(self.device))
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
            f, = self.backbone.get_intermediate_layers(x, n=[LAYER], reshape=True)
        return f.float()

    def embed(self, x):
        """{'z': (B, G*G, 256) unit patch features, 'm': (B, G*G) object fraction of each patch} of [0, 1] images.
        Differentiable in x through z; the mask is a hard threshold."""
        f = self.tokens(x)
        with torch.no_grad():
            logits = self.mask_head(f.detach())
            hard = (F.interpolate(logits, size=(MASK_RES, MASK_RES), mode='bilinear') > 0).float()
            m = F.adaptive_avg_pool2d(hard, self.grid).flatten(1)
        P = F.adaptive_avg_pool2d(f, self.grid).flatten(2).transpose(1, 2)
        z = F.normalize((P - self.mu) @ self.V, dim=-1)
        return {'z': z, 'm': m}

    def mask(self, x, res=None):
        """(B, 1, res, res) hard object mask the weights come from (res = the image's size by default)."""
        res = res or x.shape[-1]
        with torch.no_grad():
            logits = self.mask_head(self.tokens(x))
        return (F.interpolate(logits, size=(res, res), mode='bilinear') > 0).float()

    def pair(self, ea, eb, alpha=None, lam=None):
        """(B,) distances between embeddings of matching rows (a side with batch 1 is broadcast)."""
        return chamfer(ea['z'], ea['m'], eb['z'], eb['m'], alpha=self.alpha if alpha is None else alpha,
                       lam=self.lam if lam is None else lam, D2=self.D2, pos=self.pos)

    @torch.no_grad()
    def matrix(self, eq, ed, alpha=None, lam=None, chunk=128):
        """(nq, nd) distances of every query embedding against every database embedding."""
        nq, nd = len(eq['z']), len(ed['z'])
        if kernel.available(ed['z']):   # the kernel reads fp16: convert the database once, not once per chunk
            eq, ed = ({**e, 'z': e['z'].half()} for e in (eq, ed))
        out = torch.empty(nq, nd, device=eq['z'].device)
        for i in range(nq):
            q = {k: v[i:i + 1] for k, v in eq.items()}
            for s in range(0, nd, chunk):
                out[i, s:s + chunk] = self.pair(q, {k: v[s:s + chunk] for k, v in ed.items()}, alpha, lam)
        return out

    def forward(self, img1, img2, alpha=None, lam=None):
        return self.pair(self.embed(img1), self.embed(img2), alpha, lam)


def preprocess(img, size=512):
    """PIL image (or path) -> (1, 3, size, size) [0, 1] tensor, resized to a square."""
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    return TF.to_tensor(img.convert('RGB').resize((size, size), Image.BICUBIC))[None]


def sips(pretrained=True, lam=LAM, alpha=ALPHA, device=None):
    """(model, preprocess). pretrained: DINOv2 weights from torch hub plus the bundled mask head and PCA basis
    (SIPS trains nothing else). device defaults to CUDA when available."""
    if not pretrained:
        raise ValueError('SIPS is defined by its pretrained parts; use pretrained=True')
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    return SIPS(lam=lam, alpha=alpha, device=device), preprocess
