#!/usr/bin/env python3
"""Minimal self-check for Stage2 online geometric augmentation sync constraints."""

from __future__ import annotations

import tempfile
from pathlib import Path
import sys

import numpy as np
import torch

# Allow running from repo root without installation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from microfluidics_chip.stage2_correction.augmentations import GeometricAugmentation
from microfluidics_chip.stage2_correction.dataset import MicrofluidicDataset


def _find_single_white_point(arr_hw: np.ndarray) -> tuple[int, int]:
    pos = np.argwhere(arr_hw > 0.5)
    assert pos.shape == (1, 2), f"Expected exactly one white point, got {pos.shape[0]}"
    return int(pos[0, 0]), int(pos[0, 1])


def test_sync_aug_op_100_runs() -> None:
    h = w = 32
    point = (3, w - 4)  # near top-right

    x = np.zeros((h, w, 3), dtype=np.float32)
    y = np.zeros((h, w, 3), dtype=np.float32)
    r = np.zeros((h, w, 9), dtype=np.float32)

    x[point[0], point[1], :] = 1.0
    y[point[0], point[1], :] = 1.0
    r[point[0], point[1], :] = 1.0

    aug = GeometricAugmentation(flip_prob=0.5, rotate90=True)

    for _ in range(100):
        op = aug.sample_op()
        xa = aug.apply_op(x, op)
        ya = aug.apply_op(y, op)
        ra = aug.apply_op(r, op)

        px = _find_single_white_point(xa[:, :, 0])
        py = _find_single_white_point(ya[:, :, 0])
        assert px == py, f"x/y not synchronized, px={px}, py={py}"

        for c in range(9):
            pr = _find_single_white_point(ra[:, :, c])
            assert pr == px, f"ref channel {c} not synchronized, pr={pr}, px={px}"


def test_val_forced_no_aug() -> None:
    h = w = 16
    n = 2
    x = np.random.rand(n, h, w, 3).astype(np.float32)
    y = np.random.rand(n, h, w, 3).astype(np.float32)
    r = np.random.rand(n, h, w, 9).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="stage2_sync_aug_") as td:
        npz_path = Path(td) / "tmp.npz"
        np.savez_compressed(npz_path, target_in=x, ref_in=r, labels=y)

        ds = MicrofluidicDataset(
            npz_path=npz_path,
            mode="val",
            split_ratio=0.0,
            augment=True,   # should be forced OFF in val mode
            rotate90=True,
        )
        assert ds.augment is False, "val dataset must force augment=False"

        s1, r1, y1 = ds[0]
        for _ in range(5):
            s2, r2, y2 = ds[0]
            assert torch.equal(s1, s2), "val signal changed across repeated reads"
            assert torch.equal(r1, r2), "val ref changed across repeated reads"
            assert torch.equal(y1, y2), "val label changed across repeated reads"


def main() -> int:
    test_sync_aug_op_100_runs()
    test_val_forced_no_aug()
    print("PASS: stage2 sync augmentation constraints verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
