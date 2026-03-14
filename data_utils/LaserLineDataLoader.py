"""Backward-compatible import for the laser line dataset."""

from laserline.dataset import LaserLineDataset as LaserLineDataLoader

__all__ = ["LaserLineDataLoader"]
