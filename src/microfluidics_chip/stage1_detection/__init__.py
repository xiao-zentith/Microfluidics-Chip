"""
Stage1 Detection Module

Mainline exports only the minimal YOLO detector used by Stage1-lite.
Legacy topology/template/warp related modules are kept out of mainline.
"""

from .detector import ChamberDetector

__all__ = [
    "ChamberDetector",
]
