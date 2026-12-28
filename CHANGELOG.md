# Changelog

## 0.2.1

- Colab notebook `notebooks/sips_demo.ipynb`: distances, retrieval on Pix3D, NAVI and Sketchy next to DreamSim, the
  object mask, and SIPS as a loss.
- Small example image sets for the notebook in `examples/`.

## 0.2.0

- On CUDA GPUs the distance now runs in a fused Triton kernel: about 5× faster for batches of pairs and 7.5×
  faster for `model.matrix`, with the same distances (about 1e-5 relative) and the same gradients. Set
  `SIPS_NO_TRITON=1` to turn it off.
- The plain PyTorch version builds the cost table once for both directions, which makes it 1.7× faster on CPU.
- New: an API reference (`docs/api.md`) and full docstrings.

## 0.1.0

- First release: `sips()`, `model(img1, img2)`, `embed`, `pair`, `matrix`, `mask`, the command-line tool, an
  example and tests.
