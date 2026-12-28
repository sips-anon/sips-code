"""SIPS: Shape in Pose, not texture. An image distance that compares the 3D shape and pose of what is shown."""
from .model import SIPS, chamfer, patch_weights, preprocess, sips

__all__ = ['SIPS', 'sips', 'preprocess', 'chamfer', 'patch_weights']
__version__ = '0.2.0'
