#!/usr/bin/env python3
"""
Visualize Stage2 per-slice before/after comparison.

Input:
  - stage1_run_dir: contains chamber_slices.npz
  - stage2_run_dir: contains corrected_slices.npz and optional stage2_metadata.json

Output:
  - one montage image with 12 chambers:
      [raw | corrected | absdiff]
    and optional blank/ref role annotations from stage2 metadata.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_npz_slices(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing npz file: {path}")
    with np.load(path, allow_pickle=True) as payload:
        if "slices" in payload:
            arr = payload["slices"]
        else:
            arr = payload[payload.files[0]]
    arr = np.asarray(arr)
    if arr.ndim != 4:
        raise RuntimeError(f"Invalid slices shape: {arr.shape} from {path}")
    return arr


def _to_u8_bgr(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=2)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    elif img.ndim == 3 and img.shape[2] > 3:
        img = img[:, :, :3]
    if img.ndim != 3 or img.shape[2] != 3:
        raise RuntimeError(f"Unsupported image shape: {img.shape}")

    if img.dtype == np.uint8:
        return img.copy()
    f = img.astype(np.float32)
    if np.nanmax(f) <= 1.5:
        f = f * 255.0
    f = np.clip(f, 0.0, 255.0)
    return f.astype(np.uint8)


def _role_for_index(index: int, blank_index: Optional[int], ref_indices: List[int]) -> List[str]:
    roles: List[str] = []
    if blank_index is not None and int(index) == int(blank_index):
        roles.append("BLANK")
    if len(ref_indices) >= 2 and int(index) == int(ref_indices[1]):
        roles.append("REF2")
    if len(ref_indices) >= 3 and int(index) == int(ref_indices[2]):
        roles.append("REF1")
    return roles


def _role_color(roles: List[str]) -> tuple[int, int, int]:
    if "BLANK" in roles:
        return (0, 0, 255)
    if "REF2" in roles:
        return (0, 165, 255)
    if "REF1" in roles:
        return (0, 255, 255)
    return (220, 220, 220)


def _make_panel(
    raw_img: np.ndarray,
    corrected_img: np.ndarray,
    index: int,
    roles: List[str],
    diff_gain: float,
) -> np.ndarray:
    raw = _to_u8_bgr(raw_img)
    cor = _to_u8_bgr(corrected_img)
    if raw.shape[:2] != cor.shape[:2]:
        cor = cv2.resize(cor, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    diff = cv2.absdiff(cor, raw)
    if diff_gain > 1.0:
        diff = np.clip(diff.astype(np.float32) * float(diff_gain), 0.0, 255.0).astype(np.uint8)

    h, w = raw.shape[:2]
    gap = 4
    text_h = 22
    panel = np.full((h + text_h + gap * 2, w * 3 + gap * 4, 3), 18, dtype=np.uint8)

    x0 = gap
    y0 = text_h + gap
    panel[y0:y0 + h, x0:x0 + w] = raw
    panel[y0:y0 + h, x0 + w + gap:x0 + 2 * w + gap] = cor
    panel[y0:y0 + h, x0 + 2 * (w + gap):x0 + 3 * w + 2 * gap] = diff

    cv2.putText(panel, "raw", (x0 + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(panel, "corrected", (x0 + w + gap + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(panel, "absdiff", (x0 + 2 * (w + gap) + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    title = f"#{int(index)}"
    if roles:
        title += " " + "/".join(roles)
    color = _role_color(roles)
    cv2.putText(panel, title, (6, panel.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.rectangle(panel, (0, 0), (panel.shape[1] - 1, panel.shape[0] - 1), color, 1, cv2.LINE_AA)
    return panel


def build_montage(
    raw_slices: np.ndarray,
    corrected_slices: np.ndarray,
    correction_params: Dict[str, Any],
    cols: int,
    diff_gain: float,
) -> np.ndarray:
    n = int(min(raw_slices.shape[0], corrected_slices.shape[0], 12))
    if n <= 0:
        raise RuntimeError("No slices to visualize")

    blank_idx = correction_params.get("blank_index")
    if blank_idx is not None:
        try:
            blank_idx = int(blank_idx)
        except Exception:
            blank_idx = None
    ref_indices: List[int] = []
    if isinstance(correction_params.get("reference_indices"), list):
        for x in correction_params["reference_indices"]:
            try:
                ref_indices.append(int(x))
            except Exception:
                continue

    panels: List[np.ndarray] = []
    for i in range(n):
        roles = _role_for_index(i, blank_idx, ref_indices)
        panels.append(
            _make_panel(
                raw_img=raw_slices[i],
                corrected_img=corrected_slices[i],
                index=i,
                roles=roles,
                diff_gain=diff_gain,
            )
        )

    cols = max(1, int(cols))
    rows = int(math.ceil(n / float(cols)))
    tile_h, tile_w = panels[0].shape[:2]
    gap = 8
    header_h = 72
    canvas_h = header_h + gap + rows * tile_h + (rows + 1) * gap
    canvas_w = cols * tile_w + (cols + 1) * gap
    canvas = np.full((canvas_h, canvas_w, 3), 12, dtype=np.uint8)

    for i, p in enumerate(panels):
        r = i // cols
        c = i % cols
        y = header_h + gap + r * (tile_h + gap)
        x = gap + c * (tile_w + gap)
        canvas[y:y + tile_h, x:x + tile_w] = p

    conf = correction_params.get("reference_confidence_level", "unknown")
    gate_pass = correction_params.get("gate_pass", None)
    gate_reason = correction_params.get("gate_reason", None)
    reason = correction_params.get("reason", None)
    mode = correction_params.get("reference_mode", None)
    policy = correction_params.get("reference_policy", None)

    line1 = f"Stage2 Slice Compare (n={n})"
    line2 = f"mode={mode} policy={policy} blank={blank_idx} refs={ref_indices}"
    line3 = f"conf={conf} gate_pass={gate_pass} gate_reason={gate_reason} reason={reason}"

    cv2.putText(canvas, line1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, line3, (10, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize Stage2 per-slice raw/corrected comparison.")
    parser.add_argument("stage1_run_dir", type=Path, help="Stage1 run dir (contains chamber_slices.npz).")
    parser.add_argument("stage2_run_dir", type=Path, help="Stage2 run dir (contains corrected_slices.npz).")
    parser.add_argument("--output", type=Path, default=None, help="Output image path. Default: <stage2_run_dir>/stage2_slice_compare.png")
    parser.add_argument("--cols", type=int, default=4, help="Grid columns.")
    parser.add_argument("--diff-gain", type=float, default=2.0, help="Gain for absdiff panel.")
    args = parser.parse_args()

    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required")

    stage1_dir = args.stage1_run_dir.resolve()
    stage2_dir = args.stage2_run_dir.resolve()
    out_path = args.output.resolve() if args.output is not None else (stage2_dir / "stage2_slice_compare.png")

    raw_slices = _load_npz_slices(stage1_dir / "chamber_slices.npz")
    corrected_slices = _load_npz_slices(stage2_dir / "corrected_slices.npz")

    meta = _read_json(stage2_dir / "stage2_metadata.json")
    correction_params = meta.get("correction_params", {})
    if not isinstance(correction_params, dict):
        correction_params = {}

    montage = build_montage(
        raw_slices=raw_slices,
        corrected_slices=corrected_slices,
        correction_params=correction_params,
        cols=args.cols,
        diff_gain=float(max(0.1, args.diff_gain)),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), montage)
    if not ok:
        raise RuntimeError(f"Failed to write image: {out_path}")

    print(f"[INFO] stage1_run_dir={stage1_dir}")
    print(f"[INFO] stage2_run_dir={stage2_dir}")
    print(f"[INFO] output={out_path}")


if __name__ == "__main__":
    main()
