"""sips IMG1 IMG2 [IMG ...]: the SIPS distance of IMG1 to every other image."""
import argparse

import torch

from .model import ALPHA, LAM, sips


def main(argv=None):
    p = argparse.ArgumentParser(prog='sips', description=__doc__)
    p.add_argument('images', nargs='+', help='the query, then one or more images to compare it with')
    p.add_argument('--lam', type=float, default=LAM, help=f'position weight (default {LAM}, the released setting)')
    p.add_argument('--alpha', type=float, default=ALPHA, help='1 = compare objects (default), 0 = surroundings')
    p.add_argument('--device', default=None, help="'cuda' or 'cpu' (default: CUDA when available)")
    a = p.parse_args(argv)
    if len(a.images) < 2:
        p.error('give a query and at least one image to compare it with')
    model, preprocess = sips(lam=a.lam, alpha=a.alpha, device=a.device)
    with torch.no_grad():
        q = model.embed(preprocess(a.images[0]))
        for path in a.images[1:]:
            print(f'{model.pair(q, model.embed(preprocess(path))).item():.4f}\t{path}')


if __name__ == '__main__':
    main()
