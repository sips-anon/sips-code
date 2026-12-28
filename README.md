# SIPS: Shape in Pose, Not Texture

**A geometry-aware image distance on images as sets of feature patches.**
[Project page](https://sips-anon.github.io/sips/) ·
[Colab notebook](https://colab.research.google.com/github/sips-anon/sips-code/blob/main/notebooks/sips_demo.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sips-anon/sips-code/blob/main/notebooks/sips_demo.ipynb)

SIPS compares what two images show in 3D: a similar shape seen in a similar pose is close, whatever its texture.
It uses frozen DINOv2 patch features and trains nothing for the task.

## Installation

```bash
pip install git+https://github.com/sips-anon/sips-code
```

Requires Python 3.9+, PyTorch 2.0+ and torchvision. The first call downloads DINOv2 ViT-L/14 (1.1 GB) through
`torch.hub`; the mask head and PCA basis (1 MB) ship with the package.

## Usage

```python
from PIL import Image
from sips import sips

# λ = 2: the released setting
model, preprocess = sips(pretrained=True, lam=2.0)

# Shape-in-pose distance (lower = more similar)
img1 = preprocess(Image.open("img1_path"))
img2 = preprocess(Image.open("img2_path"))
distance = model(img1, img2)

# α = 0 compares the surroundings (room layout)
distance = model(img1, img2, alpha=0)
```

`model(a, b)` takes RGB image batches `(B, 3, H, W)` with values in `[0, 1]` and returns `(B,)` distances. Lower
means more similar, and an image's distance to itself is 0. A batch of 1 is broadcast against the other side.

**Inputs:** images are resized to a square, so a non-square image is squashed, not cropped. Crop it first if its
aspect ratio matters.

**As a loss:** the model is frozen but differentiable in the images.

```python
target = preprocess("target.jpg").cuda()
x = torch.rand(1, 3, 512, 512, device="cuda", requires_grad=True)
opt = torch.optim.Adam([x], lr=0.01)
for step in range(200):
    loss = model(x.clamp(0, 1), target).mean()
    opt.zero_grad(); loss.backward(); opt.step()
```

**Retrieval over many images:** embed each image once, then compare embeddings.

```python
import torch

with torch.no_grad():
    queries = model.embed(torch.cat([preprocess(p) for p in query_paths]))
    database = model.embed(torch.cat([preprocess(p) for p in database_paths]))
    D = model.matrix(queries, database)        # (n_queries, n_database)
    nearest = D.argmin(1)
```

**What does it compare?** `model.mask(img)` shows the object mask that α = 1 weighs.

**Command line:**

```bash
sips query.jpg candidate1.jpg candidate2.jpg   # distance of the query to each candidate
```

**Example:** `python examples/example.py` compares a chair with another chair in the same pose and with the same
chair turned around. SIPS ranks the same-pose chair closer (0.416 against 1.062).

`examples/` also holds the small Pix3D, NAVI and Sketchy image sets the [Colab notebook](notebooks/sips_demo.ipynb) uses.
They keep the licences of their datasets.

## How it works

Each image becomes a 24 × 24 grid of patches: DINOv2 ViT-L/14 block-23 tokens at 504 px, projected on a fixed
256-d PCA basis and unit-normalized. A frozen linear head on the same tokens gives each patch's object fraction *m*.
The distance is a weighted chamfer between the two sets of patches:

```
w      = α m + (1 − α)(1 − m)
c(p,q) = (1 − cos(z_p, z_q) + λ |pos_p − pos_q|²) · (1 + |w_p − w_q|)
d(I,I′) = Σ_p w_p min_q c(p,q) / Σ_p w_p   +   the same from I′ to I
```

| Setting | Default | Meaning |
|---|---|---|
| `lam` (λ) | 2.0 | weight of the patch-position term |
| `alpha` (α) | 1.0 | 1 compares the objects, 0 the surroundings |

**Speed.** On a CUDA GPU the comparison runs in a fused Triton kernel, which ships with CUDA builds of PyTorch, so
there's nothing extra to install. On an RTX A4000 it is about 5× faster than plain PyTorch for batches of pairs
(14 µs per pair), and 7.5× faster for `model.matrix` (50 × 2,000 embeddings in 0.9 s). Distances match the plain
version to about 1e-5 relative. On CPU, on Mac, or with `SIPS_NO_TRITON=1`, the plain PyTorch version is used.

## Documentation

The full API reference is in [docs/api.md](docs/api.md). It covers every method with argument and return shapes,
the distance function, the GPU kernel, environment variables and the command line. The docstrings carry the same
information, so `help(sips)` and `help(SIPS.embed)` work too.

## Troubleshooting

- **The first call is slow.** It downloads DINOv2 (1.1 GB) into `torch.hub.get_dir()`. Set `TORCH_HOME` to put
  the cache elsewhere.
- **Triton fails to compile on the first GPU call.** Triton needs a C compiler (`gcc` or `cc`). Install one, or set
  `SIPS_NO_TRITON=1` to use the plain PyTorch version.
- **GPU and CPU give slightly different distances.** On CUDA the backbone runs in bfloat16, which changes
  distances by about 1e-3.
- **Out of memory in `model.matrix`.** Lower `chunk`, which defaults to 128, or embed the database in smaller
  batches and store it in float16.

## Tests

```bash
pip install pytest
pytest tests                 # distance checks, no download (plus the fused kernel on a CUDA GPU)
SIPS_FULL=1 pytest tests     # also runs the full model on the example images
```

## Citation

```bibtex
@inproceedings{sips2027,
  title     = {Shape in Pose, Not Texture: A Geometry-Aware Metric on Images as Sets of Feature Patches},
  author    = {Anonymous},
  booktitle = {CVPR (under review)},
  year      = {2027}
}
```

## License

MIT. DINOv2 is released by Meta under the Apache 2.0 license.
