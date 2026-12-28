"""Which chair is closer to the query? SIPS prefers another chair seen in the same pose over the same chair turned
around, as the posed 3D shapes do (run from the repo root: python examples/example.py)."""
from pathlib import Path

import torch

from sips import sips

here = Path(__file__).parent
model, preprocess = sips(pretrained=True, lam=2.0)

with torch.no_grad():
    query = preprocess(here / 'query.jpg')
    for name in ['other_chair_same_pose.jpg', 'same_chair_turned.jpg']:
        d = model(query, preprocess(here / name))
        print(f'{name:28s} SIPS distance {d.item():.4f}')
