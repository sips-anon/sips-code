# SIPS API reference

All of the public API is importable from `sips`:

```python
from sips import sips, SIPS, preprocess, chamfer, patch_weights
```

Shapes use `B` for the batch, `P = Q = 576` for the patches of the 24 × 24 grid, and `C = 256` for the feature size.

## `sips(pretrained=True, lam=2.0, alpha=1.0, device=None)`

Loads the model. It returns `(model, preprocess)`, the same pair DreamSim's `dreamsim()` returns.

| Argument | Default | Meaning |
|---|---|---|
| `pretrained` | `True` | Must be `True`. SIPS is defined by its pretrained parts: DINOv2 ViT-L/14 from `torch.hub` plus the bundled mask head and PCA basis. |
| `lam` | `2.0` | Weight λ of the patch-position term. 2.0 is the released setting. |
| `alpha` | `1.0` | 1 compares the objects, 0 the surroundings (for example a room's layout). Values in between mix the two. |
| `device` | `None` | `'cuda'`, `'cpu'` or a `torch.device`. `None` picks CUDA when available. |

The first call downloads DINOv2 (1.1 GB) into `torch.hub.get_dir()`, which is `~/.cache/torch/hub` unless
`TORCH_HOME` is set. Later calls load it from there.

## `preprocess(img, size=512)`

Takes a PIL image or a file path and returns a `(1, 3, size, size)` RGB tensor with values in `[0, 1]`, resized
with bicubic interpolation. A non-square image is **squashed, not cropped**, so crop it first if its aspect ratio
matters. To make a batch, concatenate: `torch.cat([preprocess(p) for p in paths])`.

## `SIPS`

A frozen `torch.nn.Module`, in eval mode with no parameter gradients. It stays differentiable in the input images,
so it can be used as a loss.

### Inputs

All methods that take images expect RGB tensors `(B, 3, H, W)` with values in `[0, 1]`. They are resized to
504 × 504 inside the model (36 × 36 DINOv2 patches) and moved to the model's device.

On CUDA the backbone runs in bfloat16 autocast. GPU and CPU distances therefore differ slightly: on the example
images, 0.4168 on GPU against 0.4160 on CPU.

### `model(img1, img2, alpha=None, lam=None)` → `(B,)`

The SIPS distance of two image batches. Lower means more similar, and an image's distance to itself is 0.

- A batch of 1 is broadcast against the other side.
- `alpha` and `lam` override the model's settings for this call only.

### `model.embed(x)` → `{'z', 'm'}`

Embeds images once, for `pair` and `matrix`.

| Key | Shape | Meaning |
|---|---|---|
| `'z'` | `(B, 576, 256)` | Unit-norm patch features on the 24 × 24 grid, row-major. Differentiable in `x`. |
| `'m'` | `(B, 576)` | The fraction of each patch covered by the object mask, in `[0, 1]`. It comes from a hard threshold, so it carries no gradient. |

One embedding takes 0.6 MB in float32. A database of 10,000 images therefore takes about 5.9 GB, or half that in
float16 (`{**e, 'z': e['z'].half()}`).

### `model.pair(ea, eb, alpha=None, lam=None)` → `(B,)`

Distances between two sets of embeddings, row by row. A side with batch 1 is broadcast against the other. It is
differentiable in `'z'`.

### `model.matrix(eq, ed, alpha=None, lam=None, chunk=128)` → `(nq, nd)`

Distances of every query against every database image, without gradients. The result is on `eq`'s device.

- `eq` and `ed` must be on the same device.
- The database is compared `chunk` images at a time, which bounds memory.

### `model.mask(x, res=None)` → `(B, 1, res, res)`

The hard 0/1 object mask that the patch weights come from. `res` defaults to the image's height. Use it to check
what `alpha = 1` compares.

### `model.tokens(x)` → `(B, 1024, 36, 36)`

The raw DINOv2 block-23 patch tokens, in float32.

## The distance itself

### `chamfer(za, ma, zb, mb, alpha=1.0, lam=2.0, D2=None, pos=None)` → `(B,)`

The SIPS distance between precomputed patch sets, which is what `pair` calls.

| Argument | Shape | Meaning |
|---|---|---|
| `za`, `zb` | `(B, P, C)`, `(B, Q, C)` | Unit-norm patch features. |
| `ma`, `mb` | `(B, P)`, `(B, Q)` | Object fractions. |
| `pos` | `(P, 2)` | Patch centres in `[-1, 1]`, from `sips.model.grid_pos(24)`. Both sides must be on the same grid. |
| `D2` | `(P, Q)` | Alternatively, the squared distances between patch centres, from `sips.model.grid_d2(24)`. |

If `pos` is given and the features are on a CUDA GPU, the fused Triton kernel is used.

### `patch_weights(m, alpha)` → `(B, P)`

Computes w = α m + (1 − α)(1 − m). An empty mask counts as uniform weights of 0.5, instead of dividing 0 by 0.

### Formula

```
w      = α m + (1 − α)(1 − m)
c(p,q) = (1 − cos(z_p, z_q) + λ |pos_p − pos_q|²) · (1 + |w_p − w_q|)
d(I,I′) = Σ_p w_p min_q c(p,q) / Σ_p w_p   +   Σ_q w′_q min_p c(p,q) / Σ_q w′_q
```

## Fused GPU kernel (`sips.kernel`)

On a CUDA GPU with Triton installed (it ships with CUDA builds of PyTorch), `chamfer` uses a fused kernel. The
kernel computes the dot products, the cost terms and both directions' minima in tiles, without writing the
576 × 576 cost table to memory.

- **Precision:** the dot products run in float16 with float32 accumulation. Distances match the plain PyTorch
  version to about 1e-5 relative.
- **Gradients:** when an input needs one, the kernel picks each patch's match. That match's cost is then
  recomputed in float32 PyTorch, so the gradient is the same as the plain version's.
- **Requirements:** the feature size `C` must be a power of two of at least 16 (256 is). Otherwise the plain
  PyTorch version is used.
- **First call:** Triton compiles the kernel and caches it, under `~/.triton` or `TRITON_CACHE_DIR`. This needs a C
  compiler (`gcc` or `cc`) on the machine.

Speed on an RTX A4000:

| | Plain PyTorch | Fused kernel |
|---|---|---|
| 1,024 pairs | 68.7 ms | 14.3 ms |
| 1,024 pairs with gradients | 177 ms | 63 ms |
| `matrix`, 50 × 2,000 | 6.9 s | 0.92 s |

A single pair runs at the same speed either way, because launching the kernel costs as much as it saves.

## Environment variables

| Variable | Effect |
|---|---|
| `SIPS_NO_TRITON=1` | Always use the plain PyTorch version. |
| `SIPS_FULL=1` | `pytest` also runs the full model on the example images, which downloads DINOv2. |
| `TORCH_HOME` | Where `torch.hub` caches DINOv2. |
| `TRITON_CACHE_DIR` | Where Triton caches the compiled kernel. |

## Command line

```
sips QUERY IMG [IMG ...] [--lam 2.0] [--alpha 1.0] [--device cuda|cpu]
```

Prints the distance from the query to each image, one per line: `distance<TAB>path`.
