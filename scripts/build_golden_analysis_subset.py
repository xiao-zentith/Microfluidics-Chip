#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


@dataclass
class YoloEntry:
    image_path: Path
    label_path: Path
    stem: str
    width: int
    height: int
    file_sha1: str
    decoded_sha1: str
    dhash64: int
    chip_hint: str
    bboxes: List[Dict[str, Any]]


@dataclass
class MatchRecord:
    chip_id: str
    dirty_image: Path
    raw_shape: Tuple[int, int]
    match_method: str
    match_distance: Optional[int]
    match_gap: Optional[int]
    match_uniqueness: str
    matched_entry: Optional[YoloEntry]
    bucket: str
    transform_type: str
    bbox_transfer_ok: bool
    geometry_qc_flag: str
    topology_qc_flag: str
    identity_conflict_flag: int
    identity_conflict_notes: str
    manual_review_status: str
    notes: str


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _write_csv(path: Path, rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> None:
    _ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = columns[:] if columns else []
    if not fields:
        for r in rows:
            for k in r.keys():
                if k not in fields:
                    fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha1_decoded_bgr(img_bgr: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(img_bgr).tobytes()).hexdigest()


def _chip_hint_from_name(name: str) -> str:
    m = re.search(r"(S\d{3})", name, re.IGNORECASE)
    return m.group(1).upper() if m else ""


def _chip_code(chip_id: str) -> str:
    m = re.search(r"chip(\d+)", chip_id)
    return f"S{m.group(1)}" if m else ""


def _dhash64_bgr(img_bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_LINEAR)
    bits = (small[:, 1:] > small[:, :-1]).astype(np.uint8).reshape(-1)
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return int(out)


def _hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def _find_image_for_label(label_path: Path, images_root: Path) -> Optional[Path]:
    rel = label_path.relative_to(label_path.parents[1])  # labels/train/xxx.txt -> train/xxx.txt
    if len(rel.parts) < 2:
        return None
    split = rel.parts[0]
    stem = label_path.stem
    img_dir = images_root / split
    for ext in IMAGE_EXTS:
        p = img_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _parse_yolo_label_file(label_path: Path, width: int, height: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        ln = line.strip()
        if not ln:
            continue
        toks = ln.split()
        if len(toks) < 5:
            continue
        cls = int(float(toks[0]))
        vals = [float(x) for x in toks[1:]]
        x1 = y1 = x2 = y2 = None
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            x1 = (cx - bw / 2.0) * width
            x2 = (cx + bw / 2.0) * width
            y1 = (cy - bh / 2.0) * height
            y2 = (cy + bh / 2.0) * height
        elif len(vals) >= 8 and len(vals) % 2 == 0:
            xs = [vals[i] * width for i in range(0, len(vals), 2)]
            ys = [vals[i] * height for i in range(1, len(vals), 2)]
            x1 = min(xs)
            x2 = max(xs)
            y1 = min(ys)
            y2 = max(ys)
        if x1 is None:
            continue
        bx = int(max(0, min(width - 1, math.floor(x1))))
        by = int(max(0, min(height - 1, math.floor(y1))))
        bw = int(max(1, min(width - bx, math.ceil(x2) - bx)))
        bh = int(max(1, min(height - by, math.ceil(y2) - by)))
        rows.append(
            {
                "class_id": cls,
                "bbox_x": bx,
                "bbox_y": by,
                "bbox_w": bw,
                "bbox_h": bh,
            }
        )
    return rows


def _class_name(class_id: int) -> str:
    if class_id == 0:
        return "BLANK"
    if class_id == 1:
        return "REACT"
    return f"CLS{class_id}"


def _class_color(class_id: int) -> str:
    if class_id == 0:
        return "#FFD400"  # yellow
    if class_id == 1:
        return "#00E5FF"  # cyan
    return "#FF4DFF"  # magenta for unknown legacy classes


def _arm_color(arm_role: str) -> str:
    role = str(arm_role or "").strip()
    if role == "ReferenceArm":
        return "#E0E0E0"  # light gray
    if role == "Glucose":
        return "#FF9F1C"  # orange
    if role == "Cholesterol":
        return "#2EC4B6"  # teal
    if role == "UricAcid":
        return "#E71D36"  # red
    return "#BDBDBD"  # unknown


def _load_yolo_entries(yolo_root: Path) -> List[YoloEntry]:
    labels_root = yolo_root / "labels"
    images_root = yolo_root / "images"
    entries: List[YoloEntry] = []
    for label_path in sorted(labels_root.rglob("*.txt")):
        image_path = _find_image_for_label(label_path, images_root)
        if image_path is None or not image_path.exists():
            continue
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        bboxes = _parse_yolo_label_file(label_path, width=w, height=h)
        if not bboxes:
            continue
        entries.append(
            YoloEntry(
                image_path=image_path,
                label_path=label_path,
                stem=image_path.stem,
                width=w,
                height=h,
                file_sha1=_sha1_file(image_path),
                decoded_sha1=_sha1_decoded_bgr(img),
                dhash64=_dhash64_bgr(img),
                chip_hint=_chip_hint_from_name(image_path.stem),
                bboxes=bboxes,
            )
        )
    return entries


def _build_yolo_indexes(entries: Sequence[YoloEntry]) -> Dict[str, Any]:
    by_file: Dict[str, List[YoloEntry]] = {}
    by_decoded: Dict[str, List[YoloEntry]] = {}
    for e in entries:
        by_file.setdefault(e.file_sha1, []).append(e)
        by_decoded.setdefault(e.decoded_sha1, []).append(e)
    return {"by_file": by_file, "by_decoded": by_decoded}


def _collect_raw_dirty_paths(raw_root: Path, chip_id: str) -> List[Path]:
    chip_dir = raw_root / chip_id
    if not chip_dir.exists():
        return []
    return sorted([p for p in chip_dir.glob("dirty_*") if p.is_file()])


def _arm_id_from_role(role: str) -> str:
    if role == "ReferenceArm":
        return "reference"
    # Clockwise from reference arm (BLANK): Glucose -> UricAcid -> Cholesterol.
    ordered = ["Glucose", "UricAcid", "Cholesterol"]
    if role in ordered:
        return f"reaction_arm_{ordered.index(role) + 1}"
    return "unknown"


def _merge_qc_flags(*flags: str) -> str:
    sev = {"PASS": 0, "WARN": 1, "FAIL": 2}
    best = "PASS"
    best_sev = -1
    for f in flags:
        ff = str(f).strip().upper()
        s = sev.get(ff, 1)
        if s > best_sev:
            best_sev = s
            best = "PASS" if s <= 0 else ("WARN" if s == 1 else "FAIL")
    return best


def _assign_identities_geometry_no_template(
    boxes: Sequence[Dict[str, Any]],
    chip_id: str,
    dirty_stem: str,
) -> List[Dict[str, Any]]:
    """
    Pure geometry identity assignment (no template semantic mapping).

    - BLANK (class_id==0) arm is ReferenceArm.
    - Clockwise +90/+180/+270 deg => Glucose/UricAcid/Cholesterol.
    - chamber_index_in_arm is radial rank (near center -> far).
    """
    n = len(boxes)
    if n <= 0:
        return []

    centers = np.zeros((n, 2), dtype=np.float32)
    for i, b in enumerate(boxes):
        centers[i, 0] = float(b["bbox_x"]) + 0.5 * float(b["bbox_w"])
        centers[i, 1] = float(b["bbox_y"]) + 0.5 * float(b["bbox_h"])
    chip_center = np.median(centers, axis=0)
    vec = centers - chip_center[None, :]
    angles = np.arctan2(vec[:, 1], vec[:, 0]).astype(np.float32)  # image coord: increasing angle is clockwise
    radii = np.linalg.norm(vec, axis=1).astype(np.float32)

    blank_candidates = [i for i, b in enumerate(boxes) if int(b.get("class_id", -1)) == 0]
    base_qc = "PASS"
    base_note = ""
    conflict = 0
    if len(blank_candidates) == 1:
        blank_idx = int(blank_candidates[0])
    elif len(blank_candidates) == 0:
        blank_idx = int(np.argmin(radii))
        base_qc = "FAIL"
        base_note = "BLANK_MISSING_RADIUS_FALLBACK"
        conflict = 1
    else:
        blank_idx = int(min(blank_candidates))
        base_qc = "WARN"
        base_note = f"MULTIPLE_BLANK_CANDIDATES:{len(blank_candidates)}"
        conflict = 1

    blank_angle = float(angles[blank_idx])
    delta = (angles - blank_angle + 2.0 * np.pi) % (2.0 * np.pi)
    axes = np.asarray([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi], dtype=np.float32)
    diff = np.abs(((delta[:, None] - axes[None, :] + np.pi) % (2.0 * np.pi)) - np.pi)
    sector = np.argmin(diff, axis=1).astype(np.int32)  # 0:ref, 1:+90, 2:+180, 3:+270
    near_boundary = np.min(diff, axis=1) > (35.0 * np.pi / 180.0)

    counts = {s: int(np.sum(sector == s)) for s in (0, 1, 2, 3)}
    arm_count_qc = "PASS"
    if any(v == 0 for v in counts.values()):
        arm_count_qc = "FAIL"
    elif any(v != 3 for v in counts.values()):
        arm_count_qc = "WARN"

    role_by_sector = {0: "ReferenceArm", 1: "Glucose", 2: "UricAcid", 3: "Cholesterol"}
    chamber_index = np.full((n,), -1, dtype=np.int32)
    for s in (0, 1, 2, 3):
        idxs = np.where(sector == s)[0].tolist()
        idxs.sort(key=lambda i: (float(radii[i]), int(i)))
        for rank, i in enumerate(idxs, start=1):
            chamber_index[i] = int(rank)

    out: List[Dict[str, Any]] = []
    for i in range(n):
        role = str(role_by_sector[int(sector[i])])
        arm_id = _arm_id_from_role(role)
        rep_gid = f"{chip_id}:{dirty_stem}:{role if role != 'unknown' else arm_id}"
        qc = _merge_qc_flags(base_qc, arm_count_qc, "WARN" if bool(near_boundary[i]) else "PASS")
        notes: List[str] = []
        if base_note:
            notes.append(base_note)
        if arm_count_qc != "PASS":
            notes.append("ARM_COUNT_" + ",".join(f"s{k}:{v}" for k, v in sorted(counts.items())))
        if bool(near_boundary[i]):
            notes.append("ANGLE_NEAR_SECTOR_BOUNDARY")
        out.append(
            {
                "template_id": "",
                "arm_role": role,
                "arm_id": arm_id,
                "chamber_index_in_arm": int(chamber_index[i]),
                "replicate_group_id": rep_gid,
                "topology_qc_flag": qc,
                "identity_conflict_flag": int(conflict),
                "identity_conflict_notes": ";".join(notes),
            }
        )
    return out


def _transfer_bboxes(src_entry: YoloEntry, raw_shape: Tuple[int, int], transform_priority: Sequence[str]) -> Tuple[List[Dict[str, Any]], str, bool, str]:
    raw_h, raw_w = raw_shape
    if raw_h <= 0 or raw_w <= 0:
        return [], "none", False, "FAIL"
    src_h, src_w = int(src_entry.height), int(src_entry.width)

    ttype = "none"
    if src_h == raw_h and src_w == raw_w:
        ttype = "copy"
    else:
        ttype = "scale"
    if "copy" not in transform_priority and ttype == "copy":
        ttype = "scale"

    sx = float(raw_w) / float(max(1, src_w))
    sy = float(raw_h) / float(max(1, src_h))
    out = []
    ok = True
    for b in src_entry.bboxes:
        x = float(b["bbox_x"])
        y = float(b["bbox_y"])
        w = float(b["bbox_w"])
        h = float(b["bbox_h"])
        if ttype == "copy":
            nx, ny, nw, nh = x, y, w, h
        elif ttype == "scale":
            nx, ny, nw, nh = x * sx, y * sy, w * sx, h * sy
        else:
            ok = False
            break
        bx = int(max(0, min(raw_w - 1, round(nx))))
        by = int(max(0, min(raw_h - 1, round(ny))))
        bw = int(max(1, min(raw_w - bx, round(nw))))
        bh = int(max(1, min(raw_h - by, round(nh))))
        if bw <= 0 or bh <= 0:
            ok = False
        out.append(
            {
                "class_id": int(b["class_id"]),
                "bbox_x": bx,
                "bbox_y": by,
                "bbox_w": bw,
                "bbox_h": bh,
            }
        )
    if not ok:
        return [], ttype, False, "FAIL"
    geom_qc = "PASS" if ttype in ("copy", "scale") else "WARN"
    return out, ttype, True, geom_qc


def _match_raw_to_yolo(
    chip_id: str,
    dirty_path: Path,
    entries: Sequence[YoloEntry],
    indexes: Dict[str, Any],
    chip_hint_mode: str,
    allow_global_search: bool,
    phash_max_dist_hi: int,
    phash_min_gap_hi: int,
    phash_max_dist_candidate: int,
    phash_min_gap_candidate: int,
    transform_priority: Sequence[str],
) -> MatchRecord:
    raw_img = cv2.imread(str(dirty_path), cv2.IMREAD_COLOR)
    if raw_img is None:
        return MatchRecord(
            chip_id=chip_id,
            dirty_image=dirty_path,
            raw_shape=(0, 0),
            match_method="none",
            match_distance=None,
            match_gap=None,
            match_uniqueness="none",
            matched_entry=None,
            bucket="NO_MATCH",
            transform_type="none",
            bbox_transfer_ok=False,
            geometry_qc_flag="FAIL",
            topology_qc_flag="FAIL",
            identity_conflict_flag=0,
            identity_conflict_notes="RAW_IMAGE_READ_FAIL",
            manual_review_status="unchecked",
            notes="RAW_IMAGE_READ_FAIL",
        )
    raw_h, raw_w = raw_img.shape[:2]
    raw_file_sha1 = _sha1_file(dirty_path)
    exact = indexes["by_file"].get(raw_file_sha1, [])
    if len(exact) == 1:
        bboxes, ttype, ok, gqc = _transfer_bboxes(exact[0], (raw_h, raw_w), transform_priority)
        bucket = "UNIQUE_MATCH_TRANSFER_OK" if ok else "UNIQUE_MATCH_UNRELIABLE_TRANSFER"
        return MatchRecord(
            chip_id=chip_id,
            dirty_image=dirty_path,
            raw_shape=(raw_h, raw_w),
            match_method="file_sha1_exact",
            match_distance=0,
            match_gap=None,
            match_uniqueness="unique",
            matched_entry=exact[0],
            bucket=bucket,
            transform_type=ttype,
            bbox_transfer_ok=ok,
            geometry_qc_flag=gqc if ok else "FAIL",
            topology_qc_flag="WARN",
            identity_conflict_flag=0,
            identity_conflict_notes="",
            manual_review_status="unchecked",
            notes=f"bbox_n={len(bboxes)}",
        )
    if len(exact) > 1:
        return MatchRecord(
            chip_id=chip_id,
            dirty_image=dirty_path,
            raw_shape=(raw_h, raw_w),
            match_method="file_sha1_exact",
            match_distance=0,
            match_gap=0,
            match_uniqueness="ambiguous",
            matched_entry=None,
            bucket="AMBIGUOUS_MATCH",
            transform_type="none",
            bbox_transfer_ok=False,
            geometry_qc_flag="WARN",
            topology_qc_flag="WARN",
            identity_conflict_flag=0,
            identity_conflict_notes="MULTIPLE_FILE_SHA1_MATCH",
            manual_review_status="unchecked",
            notes=f"n_candidates={len(exact)}",
        )

    raw_decoded = _sha1_decoded_bgr(raw_img)
    decoded = indexes["by_decoded"].get(raw_decoded, [])
    if len(decoded) == 1:
        bboxes, ttype, ok, gqc = _transfer_bboxes(decoded[0], (raw_h, raw_w), transform_priority)
        bucket = "UNIQUE_MATCH_TRANSFER_OK" if ok else "UNIQUE_MATCH_UNRELIABLE_TRANSFER"
        return MatchRecord(
            chip_id=chip_id,
            dirty_image=dirty_path,
            raw_shape=(raw_h, raw_w),
            match_method="decoded_sha1_exact",
            match_distance=0,
            match_gap=None,
            match_uniqueness="unique",
            matched_entry=decoded[0],
            bucket=bucket,
            transform_type=ttype,
            bbox_transfer_ok=ok,
            geometry_qc_flag=gqc if ok else "FAIL",
            topology_qc_flag="WARN",
            identity_conflict_flag=0,
            identity_conflict_notes="",
            manual_review_status="unchecked",
            notes=f"bbox_n={len(bboxes)}",
        )
    if len(decoded) > 1:
        return MatchRecord(
            chip_id=chip_id,
            dirty_image=dirty_path,
            raw_shape=(raw_h, raw_w),
            match_method="decoded_sha1_exact",
            match_distance=0,
            match_gap=0,
            match_uniqueness="ambiguous",
            matched_entry=None,
            bucket="AMBIGUOUS_MATCH",
            transform_type="none",
            bbox_transfer_ok=False,
            geometry_qc_flag="WARN",
            topology_qc_flag="WARN",
            identity_conflict_flag=0,
            identity_conflict_notes="MULTIPLE_DECODED_SHA1_MATCH",
            manual_review_status="unchecked",
            notes=f"n_candidates={len(decoded)}",
        )

    candidates = list(entries)
    if chip_hint_mode == "weak":
        hint = _chip_code(chip_id)
        hinted = [e for e in entries if e.chip_hint == hint]
        others = [e for e in entries if e.chip_hint != hint]
        if hinted and allow_global_search:
            candidates = hinted + others
        elif hinted and not allow_global_search:
            candidates = hinted
    elif chip_hint_mode == "none":
        candidates = list(entries)

    raw_hash = _dhash64_bgr(raw_img)
    scored: List[Tuple[int, YoloEntry]] = []
    for e in candidates:
        scored.append((_hamming(raw_hash, e.dhash64), e))
    scored.sort(key=lambda z: z[0])
    if not scored:
        return MatchRecord(
            chip_id=chip_id,
            dirty_image=dirty_path,
            raw_shape=(raw_h, raw_w),
            match_method="none",
            match_distance=None,
            match_gap=None,
            match_uniqueness="none",
            matched_entry=None,
            bucket="NO_MATCH",
            transform_type="none",
            bbox_transfer_ok=False,
            geometry_qc_flag="FAIL",
            topology_qc_flag="FAIL",
            identity_conflict_flag=0,
            identity_conflict_notes="NO_YOLO_CANDIDATES",
            manual_review_status="unchecked",
            notes="NO_YOLO_CANDIDATES",
        )
    top1_dist, top1_entry = scored[0]
    top2_dist = scored[1][0] if len(scored) > 1 else 64
    gap = int(top2_dist - top1_dist)

    if top1_dist <= phash_max_dist_hi and gap >= phash_min_gap_hi:
        uniqueness = "unique_high"
    elif top1_dist <= phash_max_dist_candidate and gap >= phash_min_gap_candidate:
        uniqueness = "unique_low"
    elif top1_dist <= phash_max_dist_candidate:
        uniqueness = "ambiguous"
    else:
        uniqueness = "none"

    if uniqueness == "none":
        return MatchRecord(
            chip_id=chip_id,
            dirty_image=dirty_path,
            raw_shape=(raw_h, raw_w),
            match_method="perceptual_match",
            match_distance=int(top1_dist),
            match_gap=gap,
            match_uniqueness="none",
            matched_entry=None,
            bucket="NO_MATCH",
            transform_type="none",
            bbox_transfer_ok=False,
            geometry_qc_flag="FAIL",
            topology_qc_flag="FAIL",
            identity_conflict_flag=0,
            identity_conflict_notes="PHASH_NO_RELIABLE_CANDIDATE",
            manual_review_status="unchecked",
            notes=f"top1={top1_entry.stem};top1_dist={top1_dist};gap={gap}",
        )
    if uniqueness == "ambiguous":
        return MatchRecord(
            chip_id=chip_id,
            dirty_image=dirty_path,
            raw_shape=(raw_h, raw_w),
            match_method="perceptual_match",
            match_distance=int(top1_dist),
            match_gap=gap,
            match_uniqueness="ambiguous",
            matched_entry=top1_entry,
            bucket="AMBIGUOUS_MATCH",
            transform_type="none",
            bbox_transfer_ok=False,
            geometry_qc_flag="WARN",
            topology_qc_flag="WARN",
            identity_conflict_flag=0,
            identity_conflict_notes="PHASH_GAP_TOO_SMALL",
            manual_review_status="unchecked",
            notes=f"top1={top1_entry.stem};top2_dist={top2_dist}",
        )

    bboxes, ttype, ok, gqc = _transfer_bboxes(top1_entry, (raw_h, raw_w), transform_priority)
    bucket = "UNIQUE_MATCH_UNRELIABLE_TRANSFER"
    if ok and uniqueness == "unique_high" and ttype in ("copy", "scale"):
        bucket = "UNIQUE_MATCH_UNRELIABLE_TRANSFER"
    elif ok and uniqueness == "unique_low":
        bucket = "UNIQUE_MATCH_UNRELIABLE_TRANSFER"
    elif not ok:
        bucket = "UNIQUE_MATCH_UNRELIABLE_TRANSFER"

    return MatchRecord(
        chip_id=chip_id,
        dirty_image=dirty_path,
        raw_shape=(raw_h, raw_w),
        match_method="perceptual_match",
        match_distance=int(top1_dist),
        match_gap=gap,
        match_uniqueness=uniqueness,
        matched_entry=top1_entry,
        bucket=bucket,
        transform_type=ttype,
        bbox_transfer_ok=ok,
        geometry_qc_flag=gqc if ok else "FAIL",
        topology_qc_flag="WARN",
        identity_conflict_flag=0,
        identity_conflict_notes="",
        manual_review_status="unchecked",
        notes=f"top1={top1_entry.stem};top2_dist={top2_dist};bbox_n={len(bboxes)}",
    )


def _pick_smoke_samples(records: Sequence[MatchRecord], samples_per_chip: int) -> List[MatchRecord]:
    out: List[MatchRecord] = []
    by_chip: Dict[str, List[MatchRecord]] = {}
    for r in records:
        by_chip.setdefault(r.chip_id, []).append(r)
    for chip, rows in sorted(by_chip.items()):
        exact_like = [r for r in rows if r.match_method in ("file_sha1_exact", "decoded_sha1_exact") and r.bbox_transfer_ok]
        phash_like = [r for r in rows if r.match_method == "perceptual_match" and r.match_uniqueness in ("unique_high", "unique_low") and r.bbox_transfer_ok]
        ambiguous = [r for r in rows if r.bucket == "AMBIGUOUS_MATCH"]

        chosen: List[MatchRecord] = []
        if exact_like:
            chosen.append(exact_like[0])
        if phash_like:
            chosen.append(phash_like[0])
        if ambiguous:
            chosen.append(ambiguous[0])

        for pool in (exact_like, phash_like, rows):
            for r in pool:
                if r not in chosen:
                    chosen.append(r)
                if len(chosen) >= samples_per_chip:
                    break
            if len(chosen) >= samples_per_chip:
                break

        out.extend(chosen[:samples_per_chip])
    return out


def _draw_overlay(
    image_bgr: np.ndarray,
    assigned_boxes: List[Dict[str, Any]],
    out_path: Path,
    title: str,
) -> None:
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(img_rgb)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    legend_handles = [
        Patch(facecolor="none", edgecolor=_arm_color("ReferenceArm"), label="Reference arm (BLANK)"),
        Patch(facecolor="none", edgecolor=_arm_color("Glucose"), label="CW +90°: Glucose arm"),
        Patch(facecolor="none", edgecolor=_arm_color("UricAcid"), label="CW +180°: UricAcid arm"),
        Patch(facecolor="none", edgecolor=_arm_color("Cholesterol"), label="CW +270°: Cholesterol arm"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=7, framealpha=0.5)
    for i, b in enumerate(assigned_boxes):
        x, y, w, h = b["bbox_x"], b["bbox_y"], b["bbox_w"], b["bbox_h"]
        arm_role = str(b.get("arm_role", "unknown"))
        gqc = str(b.get("geometry_qc_flag", "WARN"))
        tqc = str(b.get("topology_qc_flag", "WARN"))
        edge = _arm_color(arm_role)
        lw = 1.6 if gqc == "PASS" and tqc == "PASS" else 2.0
        ls = "-" if "FAIL" not in (gqc, tqc) else "--"
        rect = Rectangle((x, y), w, h, linewidth=lw, linestyle=ls, edgecolor=edge, facecolor="none")
        ax.add_patch(rect)
        ax.text(
            x,
            max(0, y - 3),
            f"#{i+1}",
            color=edge,
            fontsize=6,
            bbox=dict(facecolor="black", alpha=0.35, pad=1),
        )
    _ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _crop_bbox(img_bgr: np.ndarray, b: Dict[str, Any]) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x = int(max(0, min(w - 1, b["bbox_x"])))
    y = int(max(0, min(h - 1, b["bbox_y"])))
    bw = int(max(1, min(w - x, b["bbox_w"])))
    bh = int(max(1, min(h - y, b["bbox_h"])))
    return img_bgr[y : y + bh, x : x + bw]


def _draw_replicate_mosaic(
    image_bgr: np.ndarray,
    assigned_boxes: List[Dict[str, Any]],
    out_dir: Path,
    chip_id: str,
    dirty_stem: str,
) -> List[Path]:
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for b in assigned_boxes:
        by_group.setdefault(str(b.get("replicate_group_id", "unknown")), []).append(b)
    out_paths: List[Path] = []
    for gid, boxes in sorted(by_group.items()):
        if len(boxes) < 3:
            continue
        boxes_sorted = sorted(boxes, key=lambda z: int(z.get("chamber_index_in_arm", 999)))
        show = boxes_sorted[:3]
        fig, axs = plt.subplots(1, 3, figsize=(9, 3), constrained_layout=True)
        for ax, b in zip(axs, show):
            crop = cv2.cvtColor(_crop_bbox(image_bgr, b), cv2.COLOR_BGR2RGB)
            ax.imshow(crop)
            ax.axis("off")
            ax.set_title(
                f"rep{b.get('chamber_index_in_arm','?')} "
                f"{b.get('box_source_type','?')} "
                f"{b.get('geometry_qc_flag','?')}/{b.get('topology_qc_flag','?')}",
                fontsize=7,
            )
        fig.suptitle(
            f"{chip_id}/{dirty_stem} - {gid}\n"
            "Color map: Ref(BLANK)=gray, CW +90° Glucose=orange, +180° UricAcid=red, +270° Cholesterol=teal",
            fontsize=9,
        )
        safe_gid = re.sub(r"[^A-Za-z0-9_\-]+", "_", gid)
        p = out_dir / f"{chip_id}_{dirty_stem}_{safe_gid}.png"
        _ensure_dir(p.parent)
        fig.savefig(p, dpi=160, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(p)
    return out_paths


def _build_report(
    all_records: Sequence[MatchRecord],
    out_path: Path,
    chips: Sequence[str],
) -> None:
    by_chip: Dict[str, List[MatchRecord]] = {c: [] for c in chips}
    for r in all_records:
        by_chip.setdefault(r.chip_id, []).append(r)

    lines = [
        "# Annotation Bridge Report (Phase 0a Smoke)",
        "",
        "Buckets:",
        "- `NO_MATCH`",
        "- `AMBIGUOUS_MATCH`",
        "- `UNIQUE_MATCH_UNRELIABLE_TRANSFER`",
        "- `UNIQUE_MATCH_TRANSFER_OK`",
        "",
    ]
    for chip in chips:
        rows = by_chip.get(chip, [])
        total = len(rows)
        bucket_counts: Dict[str, int] = {}
        method_counts: Dict[str, int] = {}
        unique_cnt = 0
        transfer_ok_cnt = 0
        ambiguous_cnt = 0
        for r in rows:
            bucket_counts[r.bucket] = bucket_counts.get(r.bucket, 0) + 1
            method_counts[r.match_method] = method_counts.get(r.match_method, 0) + 1
            if r.match_uniqueness.startswith("unique"):
                unique_cnt += 1
            if r.bbox_transfer_ok:
                transfer_ok_cnt += 1
            if r.bucket == "AMBIGUOUS_MATCH":
                ambiguous_cnt += 1
        lines.extend(
            [
                f"## {chip}",
                f"- total_samples: **{total}**",
                f"- unique_hit_rate: **{(unique_cnt / total if total else 0):.3f}** ({unique_cnt}/{total})",
                f"- transfer_ok_rate: **{(transfer_ok_cnt / total if total else 0):.3f}** ({transfer_ok_cnt}/{total})",
                f"- ambiguous_rate: **{(ambiguous_cnt / total if total else 0):.3f}** ({ambiguous_cnt}/{total})",
                "",
                "### Bucket counts",
            ]
        )
        for k in ["NO_MATCH", "AMBIGUOUS_MATCH", "UNIQUE_MATCH_UNRELIABLE_TRANSFER", "UNIQUE_MATCH_TRANSFER_OK"]:
            lines.append(f"- {k}: {bucket_counts.get(k, 0)}")
        lines.append("")
        lines.append("### Method counts")
        for mk in sorted(method_counts.keys()):
            lines.append(f"- {mk}: {method_counts[mk]}")
        lines.append("")
        lines.append("### Interpretation")
        lines.append(f"- no match: {bucket_counts.get('NO_MATCH', 0)}")
        lines.append(f"- matched but not unique: {bucket_counts.get('AMBIGUOUS_MATCH', 0)}")
        lines.append(f"- unique but transfer unreliable: {bucket_counts.get('UNIQUE_MATCH_UNRELIABLE_TRANSFER', 0)}")
        lines.append(f"- unique and transferable: {bucket_counts.get('UNIQUE_MATCH_TRANSFER_OK', 0)}")
        lines.append("")

    _ensure_dir(out_path.parent)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _record_to_row(r: MatchRecord) -> Dict[str, Any]:
    me = r.matched_entry
    return {
        "chip_id": r.chip_id,
        "dirty_image": str(r.dirty_image),
        "matched_image": str(me.image_path) if me else "",
        "matched_label": str(me.label_path) if me else "",
        "match_method": r.match_method,
        "match_distance": "" if r.match_distance is None else r.match_distance,
        "match_gap": "" if r.match_gap is None else r.match_gap,
        "match_uniqueness": r.match_uniqueness,
        "bucket": r.bucket,
        "transform_type": r.transform_type,
        "bbox_transfer_ok": bool(r.bbox_transfer_ok),
        "geometry_qc_flag": r.geometry_qc_flag,
        "topology_qc_flag": r.topology_qc_flag,
        "identity_conflict_flag": r.identity_conflict_flag,
        "identity_conflict_notes": r.identity_conflict_notes,
        "manual_review_status": r.manual_review_status,
        "notes": r.notes,
    }


def _review_queue_rows(records: Sequence[MatchRecord]) -> List[Dict[str, Any]]:
    out = []
    for r in records:
        needs_review = (
            r.match_method == "perceptual_match"
            or r.bucket in ("AMBIGUOUS_MATCH", "NO_MATCH", "UNIQUE_MATCH_UNRELIABLE_TRANSFER")
            or r.transform_type in ("affine", "homography")
            or r.geometry_qc_flag != "PASS"
        )
        if not needs_review:
            continue
        priority = "medium"
        if r.bucket == "AMBIGUOUS_MATCH" or r.geometry_qc_flag == "FAIL" or r.topology_qc_flag == "FAIL":
            priority = "high"
        elif r.match_method == "perceptual_match":
            priority = "medium"
        out.append(
            {
                "chip_id": r.chip_id,
                "dirty_image": str(r.dirty_image),
                "matched_image": str(r.matched_entry.image_path) if r.matched_entry else "",
                "matched_label": str(r.matched_entry.label_path) if r.matched_entry else "",
                "match_method": r.match_method,
                "match_distance": "" if r.match_distance is None else r.match_distance,
                "match_gap": "" if r.match_gap is None else r.match_gap,
                "match_uniqueness": r.match_uniqueness,
                "bucket": r.bucket,
                "transform_type": r.transform_type,
                "bbox_transfer_ok": bool(r.bbox_transfer_ok),
                "geometry_qc_flag": r.geometry_qc_flag,
                "topology_qc_flag": r.topology_qc_flag,
                "manual_review_status": "unchecked",
                "priority": priority,
                "notes": r.notes,
            }
        )
    return out


def _phase0a_smoke(args: argparse.Namespace) -> None:
    raw_root = Path(args.raw_root)
    yolo_root = Path(args.yolo_root)
    out_dir = Path(args.out_dir)
    chips = list(args.chips)

    _ensure_dir(out_dir)
    review_dir = out_dir / "review_pack"
    overlays_dir = review_dir / "overlays"
    mosaic_dir = review_dir / "replicate_mosaics"
    _ensure_dir(overlays_dir)
    _ensure_dir(mosaic_dir)

    entries = _load_yolo_entries(yolo_root)
    indexes = _build_yolo_indexes(entries)

    all_records: List[MatchRecord] = []
    for chip in chips:
        dirty_paths = _collect_raw_dirty_paths(raw_root, chip)
        for dp in dirty_paths:
            rec = _match_raw_to_yolo(
                chip_id=chip,
                dirty_path=dp,
                entries=entries,
                indexes=indexes,
                chip_hint_mode=args.chip_hint_mode,
                allow_global_search=bool(args.allow_global_search),
                phash_max_dist_hi=int(args.phash_max_dist_hi),
                phash_min_gap_hi=int(args.phash_min_gap_hi),
                phash_max_dist_candidate=int(args.phash_max_dist_candidate),
                phash_min_gap_candidate=int(args.phash_min_gap_candidate),
                transform_priority=list(args.transform_priority),
            )
            all_records.append(rec)

    # Smoke sample selection: 3-5 per chip
    smoke_records = _pick_smoke_samples(all_records, samples_per_chip=int(args.samples_per_chip))
    by_chip_smoke: Dict[str, int] = {}
    for r in smoke_records:
        by_chip_smoke[r.chip_id] = by_chip_smoke.get(r.chip_id, 0) + 1

    review_rows: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []

    for rec in smoke_records:
        if rec.matched_entry is None or not rec.bbox_transfer_ok:
            # still put into review queue; no overlay when no reliable boxes
            continue
        raw_img = cv2.imread(str(rec.dirty_image), cv2.IMREAD_COLOR)
        if raw_img is None:
            continue
        transferred_boxes, ttype, ok, gqc = _transfer_bboxes(rec.matched_entry, rec.raw_shape, args.transform_priority)
        idents = _assign_identities_geometry_no_template(
            transferred_boxes,
            chip_id=rec.chip_id,
            dirty_stem=rec.dirty_image.stem,
        )

        assigned_boxes: List[Dict[str, Any]] = []
        for b, ident in zip(transferred_boxes, idents):
            row = {
                "chip_id": rec.chip_id,
                "dirty_image": str(rec.dirty_image),
                "matched_image": str(rec.matched_entry.image_path),
                "matched_label": str(rec.matched_entry.label_path),
                "match_method": rec.match_method,
                "match_distance": "" if rec.match_distance is None else rec.match_distance,
                "match_gap": "" if rec.match_gap is None else rec.match_gap,
                "match_uniqueness": rec.match_uniqueness,
                "bucket": rec.bucket,
                "transform_type": ttype,
                "bbox_transfer_ok": bool(ok),
                "box_source_type": "annotation" if rec.match_method != "none" else "unknown",
                "geometry_qc_flag": gqc,
                "topology_qc_flag": ident["topology_qc_flag"],
                "identity_conflict_flag": int(ident["identity_conflict_flag"]),
                "identity_conflict_notes": ident["identity_conflict_notes"],
                "manual_review_status": "unchecked",
                "template_id": ident["template_id"],
                "arm_id": ident["arm_id"],
                "arm_role": ident["arm_role"],
                "chamber_index_in_arm": ident["chamber_index_in_arm"],
                "replicate_group_id": ident["replicate_group_id"],
                "class_id": int(b["class_id"]),
                "bbox_x": int(b["bbox_x"]),
                "bbox_y": int(b["bbox_y"]),
                "bbox_w": int(b["bbox_w"]),
                "bbox_h": int(b["bbox_h"]),
            }
            assigned_boxes.append(row)
            manifest_rows.append(row)

        title = (
            f"{rec.chip_id}/{rec.dirty_image.name} | {rec.match_method} "
            f"(d={rec.match_distance}, gap={rec.match_gap}) | {rec.bucket}"
        )
        overlay_path = overlays_dir / f"{rec.chip_id}_{rec.dirty_image.stem}.png"
        _draw_overlay(raw_img, assigned_boxes, overlay_path, title)
        mosaic_paths = _draw_replicate_mosaic(raw_img, assigned_boxes, mosaic_dir, rec.chip_id, rec.dirty_image.stem)
        review_rows.append(
            {
                "chip_id": rec.chip_id,
                "dirty_image": str(rec.dirty_image),
                "overlay_path": str(overlay_path),
                "mosaic_paths": ";".join(str(p) for p in mosaic_paths),
                "n_boxes": len(assigned_boxes),
                "match_method": rec.match_method,
                "bucket": rec.bucket,
                "geometry_qc_flag": rec.geometry_qc_flag,
                "topology_qc_flag": rec.topology_qc_flag,
            }
        )

    # Full inventory rows for smoke scope chips
    inventory_rows = [_record_to_row(r) for r in all_records]
    _write_csv(
        out_dir / "source_inventory.csv",
        inventory_rows,
        columns=[
            "chip_id",
            "dirty_image",
            "matched_image",
            "matched_label",
            "match_method",
            "match_distance",
            "match_gap",
            "match_uniqueness",
            "bucket",
            "transform_type",
            "bbox_transfer_ok",
            "geometry_qc_flag",
            "topology_qc_flag",
            "identity_conflict_flag",
            "identity_conflict_notes",
            "manual_review_status",
            "notes",
        ],
    )

    _write_csv(out_dir / "annotation_bridge_review_queue.csv", _review_queue_rows(all_records))
    _write_csv(review_dir / "review_manifest.csv", review_rows)
    _write_csv(out_dir / "smoke_manifest_chambers.csv", manifest_rows)

    _build_report(all_records, out_dir / "annotation_bridge_report.md", chips=chips)

    # Simple smoke summary json
    smoke_summary = {
        "chips": chips,
        "samples_per_chip_requested": int(args.samples_per_chip),
        "samples_per_chip_selected": by_chip_smoke,
        "n_records_total": len(all_records),
        "n_records_smoke_selected": len(smoke_records),
        "n_review_rows": len(review_rows),
        "n_manifest_rows": len(manifest_rows),
    }
    (out_dir / "phase0a_smoke_summary.json").write_text(json.dumps(smoke_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(smoke_summary, indent=2, ensure_ascii=False))
    print(f"annotation_bridge_report: {out_dir / 'annotation_bridge_report.md'}")
    print(f"review_queue: {out_dir / 'annotation_bridge_review_queue.csv'}")
    print(f"review_pack_manifest: {review_dir / 'review_manifest.csv'}")


def _load_reviewed_rows(reviewed_csv: Path) -> List[Dict[str, Any]]:
    if not reviewed_csv.exists():
        raise FileNotFoundError(f"Reviewed CSV not found: {reviewed_csv}")
    with reviewed_csv.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _build_report_phase1(
    out_path: Path,
    manifest_rows: Sequence[Dict[str, Any]],
    selected_image_rows: Sequence[Dict[str, Any]],
    chips: Sequence[str],
    accepted_review_statuses: Sequence[str],
) -> None:
    by_chip_img: Dict[str, int] = {c: 0 for c in chips}
    by_chip_chamber: Dict[str, int] = {c: 0 for c in chips}
    for r in selected_image_rows:
        by_chip_img[r["chip_id"]] = by_chip_img.get(r["chip_id"], 0) + 1
    for r in manifest_rows:
        by_chip_chamber[r["chip_id"]] = by_chip_chamber.get(r["chip_id"], 0) + 1

    lines: List[str] = [
        "# Golden Analysis Subset Build Report (GAS-physics)",
        "",
        "This build is **physics-first**:",
        f"- inclusion based on reviewed match reliability (`manual_review_status in {list(accepted_review_statuses)}`)",
        "- geometry-only identity mapping used (BLANK + clockwise angle + radial order)",
        "- does not require Stage1 strict-pass as inclusion gate",
        "",
        "## Inclusion by chip",
    ]
    for c in chips:
        lines.append(f"- {c}: images={by_chip_img.get(c, 0)}, chambers={by_chip_chamber.get(c, 0)}")

    gqc: Dict[str, int] = {}
    tqc: Dict[str, int] = {}
    bsrc: Dict[str, int] = {}
    mrev: Dict[str, int] = {}
    for r in manifest_rows:
        gqc[str(r.get("geometry_qc_flag", ""))] = gqc.get(str(r.get("geometry_qc_flag", "")), 0) + 1
        tqc[str(r.get("topology_qc_flag", ""))] = tqc.get(str(r.get("topology_qc_flag", "")), 0) + 1
        bsrc[str(r.get("box_source_type", ""))] = bsrc.get(str(r.get("box_source_type", "")), 0) + 1
        mrev[str(r.get("manual_review_status", ""))] = mrev.get(str(r.get("manual_review_status", "")), 0) + 1

    lines.extend(
        [
            "",
            "## QC distribution",
            f"- geometry_qc_flag: {gqc}",
            f"- topology_qc_flag: {tqc}",
            f"- box_source_type: {bsrc}",
            f"- manual_review_status: {mrev}",
            "",
            "## Build conclusion",
            "- Structure usability: available (bbox + identity + replicate mapping exported).",
            "- Physics analysis readiness: can start replicate consistency audit immediately.",
            "",
        ]
    )
    _ensure_dir(out_path.parent)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _phase1_build_physics(args: argparse.Namespace) -> None:
    reviewed_csv = Path(args.reviewed_csv)
    yolo_root = Path(args.yolo_root)
    out_dir = Path(args.out_dir)
    chips = list(args.chips)

    _ensure_dir(out_dir)
    review_dir = out_dir / "review_pack"
    overlays_dir = review_dir / "overlays"
    mosaic_dir = review_dir / "replicate_mosaics"
    _ensure_dir(overlays_dir)
    _ensure_dir(mosaic_dir)

    reviewed_rows = _load_reviewed_rows(reviewed_csv)
    accepted_statuses = {str(s).strip() for s in args.accepted_review_statuses if str(s).strip()}
    selected = [
        r
        for r in reviewed_rows
        if str(r.get("manual_review_status", "")).strip() in accepted_statuses
        and str(r.get("chip_id", "")).strip() in chips
    ]

    # Load YOLO entries once and build path indexes for reliable bbox transfer.
    entries = _load_yolo_entries(yolo_root)
    by_image_path: Dict[str, YoloEntry] = {}
    by_label_path: Dict[str, YoloEntry] = {}
    for e in entries:
        by_image_path[str(e.image_path)] = e
        by_label_path[str(e.label_path)] = e

    manifest_rows: List[Dict[str, Any]] = []
    review_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    selected_ok = 0
    skipped = 0

    for row in selected:
        chip_id = str(row.get("chip_id", ""))
        dirty_path = Path(str(row.get("dirty_image", "")))
        matched_image = str(row.get("matched_image", ""))
        matched_label = str(row.get("matched_label", ""))
        manual_review_status = str(row.get("manual_review_status", "unchecked"))

        raw_img = cv2.imread(str(dirty_path), cv2.IMREAD_COLOR)
        if raw_img is None:
            skipped += 1
            continue
        raw_h, raw_w = raw_img.shape[:2]
        entry = by_label_path.get(matched_label) or by_image_path.get(matched_image)
        if entry is None:
            skipped += 1
            continue

        transferred_boxes, ttype, ok, gqc = _transfer_bboxes(entry, (raw_h, raw_w), args.transform_priority)
        if not ok or not transferred_boxes:
            skipped += 1
            continue

        assigned_boxes: List[Dict[str, Any]] = []
        dirty_stem = dirty_path.stem
        idents = _assign_identities_geometry_no_template(
            transferred_boxes,
            chip_id=chip_id,
            dirty_stem=dirty_stem,
        )

        for idx, (b, ident) in enumerate(zip(transferred_boxes, idents), start=1):
            arm_role = str(ident["arm_role"])
            analyte_label = "" if arm_role == "ReferenceArm" else arm_role
            chamber_global_id = f"{chip_id}:{dirty_stem}:{ident.get('template_id') or idx}"
            out_row = {
                "chip_id": chip_id,
                "image_id": dirty_path.name,
                "frame_id": dirty_stem,
                "chamber_global_id": chamber_global_id,
                "bbox_x": int(b["bbox_x"]),
                "bbox_y": int(b["bbox_y"]),
                "bbox_w": int(b["bbox_w"]),
                "bbox_h": int(b["bbox_h"]),
                "class_id": int(b.get("class_id", -1)),
                "box_source_type": "annotation",
                "identity_source_type": "geometry_from_blank_angle",
                "geometry_qc_flag": str(gqc),
                "topology_qc_flag": str(ident["topology_qc_flag"]),
                "identity_conflict_flag": int(ident["identity_conflict_flag"]),
                "identity_conflict_notes": str(ident["identity_conflict_notes"]),
                "manual_review_status": manual_review_status,
                "arm_id": str(ident["arm_id"]),
                "arm_role": arm_role,
                "chamber_index_in_arm": int(ident["chamber_index_in_arm"]),
                "replicate_group_id": str(ident["replicate_group_id"]),
                "template_id": str(ident["template_id"]),
                "concentration": "",
                "analyte": analyte_label,
                "condition_label": analyte_label,
                "phone_model": "",
                "lighting_condition": "",
                "capture_condition": "",
                "is_blank_reference": 1 if arm_role == "ReferenceArm" or int(b.get("class_id", -1)) == 0 else 0,
                "source_path": str(dirty_path),
                "matched_image_path": matched_image,
                "matched_label_path": matched_label,
                "match_method": str(row.get("match_method", "")),
                "match_distance": str(row.get("match_distance", "")),
                "match_gap": str(row.get("match_gap", "")),
                "match_uniqueness": str(row.get("match_uniqueness", "")),
                "bucket": str(row.get("bucket", "")),
                "transform_type": ttype,
                "notes": str(row.get("notes", "")),
            }
            assigned_boxes.append(out_row)
            manifest_rows.append(out_row)

        title = (
            f"{chip_id}/{dirty_path.name} | {row.get('match_method','')} "
            f"(d={row.get('match_distance','')}, gap={row.get('match_gap','')}) | {row.get('bucket','')}"
        )
        overlay_path = overlays_dir / f"{chip_id}_{dirty_stem}.png"
        _draw_overlay(raw_img, assigned_boxes, overlay_path, title)
        mosaic_paths = _draw_replicate_mosaic(raw_img, assigned_boxes, mosaic_dir, chip_id, dirty_stem)
        review_rows.append(
            {
                "chip_id": chip_id,
                "dirty_image": str(dirty_path),
                "overlay_path": str(overlay_path),
                "mosaic_paths": ";".join(str(p) for p in mosaic_paths),
                "n_boxes": len(assigned_boxes),
                "match_method": str(row.get("match_method", "")),
                "bucket": str(row.get("bucket", "")),
                "geometry_qc_flag": str(gqc),
                "topology_qc_flag": str(assigned_boxes[0].get("topology_qc_flag", "WARN") if assigned_boxes else "WARN"),
                "manual_review_status": manual_review_status,
            }
        )
        selected_ok += 1

    # Build summary tables.
    by_chip_rows: Dict[str, List[Dict[str, Any]]] = {c: [] for c in chips}
    by_chip_images: Dict[str, set] = {c: set() for c in chips}
    by_chip_rep_groups: Dict[str, Dict[str, int]] = {c: {} for c in chips}
    for r in manifest_rows:
        c = str(r["chip_id"])
        by_chip_rows.setdefault(c, []).append(r)
        by_chip_images.setdefault(c, set()).add(str(r["frame_id"]))
        gid = str(r.get("replicate_group_id", ""))
        by_chip_rep_groups.setdefault(c, {})
        by_chip_rep_groups[c][gid] = by_chip_rep_groups[c].get(gid, 0) + 1
    for c in chips:
        rep_groups = by_chip_rep_groups.get(c, {})
        n_groups = len(rep_groups)
        complete_groups = sum(1 for _, cnt in rep_groups.items() if cnt >= 3)
        summary_rows.append(
            {
                "chip_id": c,
                "n_images": len(by_chip_images.get(c, set())),
                "n_chambers": len(by_chip_rows.get(c, [])),
                "n_replicate_groups": n_groups,
                "n_complete_replicate_groups_ge3": complete_groups,
                "replicate_group_complete_rate": (complete_groups / n_groups) if n_groups > 0 else 0.0,
            }
        )

    # Write outputs.
    _write_csv(out_dir / "golden_analysis_subset_manifest.csv", manifest_rows)
    _write_csv(out_dir / "golden_subset_build_summary.csv", summary_rows)
    _write_csv(review_dir / "review_manifest.csv", review_rows)
    _build_report_phase1(
        out_path=out_dir / "golden_subset_build_report.md",
        manifest_rows=manifest_rows,
        selected_image_rows=review_rows,
        chips=chips,
        accepted_review_statuses=sorted(accepted_statuses),
    )

    # Rules document for human-readable mapping contract.
    rules_lines = [
        "# Arm Identity Mapping Rules (GAS-physics)",
        "",
        "1. Reference arm is BLANK arm.",
        "2. Clockwise from ReferenceArm by 90 degrees: Glucose arm.",
        "3. Clockwise by 180 degrees: UricAcid arm.",
        "4. Clockwise by 270 degrees: Cholesterol arm.",
        "5. replicate_group_id groups chambers by chip + frame + arm_role.",
        "6. chamber_index_in_arm is radial order within each arm (near center -> far).",
        "",
        "QC semantics:",
        "- geometry_qc_flag: PASS/WARN/FAIL for bbox transfer.",
        "- topology_qc_flag: PASS/WARN/FAIL for geometry identity confidence (legacy field name kept for compatibility).",
        "- manual_review_status is inherited from reviewed bridge queue.",
    ]
    (out_dir / "arm_identity_mapping_rules.md").write_text("\n".join(rules_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n_selected_reviewed_rows": len(selected),
                "accepted_review_statuses": sorted(accepted_statuses),
                "n_selected_ok": selected_ok,
                "n_skipped": skipped,
                "n_manifest_rows": len(manifest_rows),
                "out_dir": str(out_dir),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"manifest: {out_dir / 'golden_analysis_subset_manifest.csv'}")
    print(f"summary: {out_dir / 'golden_subset_build_summary.csv'}")
    print(f"report: {out_dir / 'golden_subset_build_report.md'}")
    print(f"review_pack_manifest: {review_dir / 'review_manifest.csv'}")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build Golden Analysis Subset (Phase 0a smoke only).")
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("phase0a-smoke", help="Run annotation bridge smoke test.")
    s.add_argument("--raw-root", type=str, required=True)
    s.add_argument("--yolo-root", type=str, required=True)
    s.add_argument("--chips", type=str, nargs="+", required=True)
    s.add_argument("--samples-per-chip", type=int, default=5)
    s.add_argument("--policy", type=str, default="physics_first_mixed_sources")
    s.add_argument("--chip-hint-mode", type=str, choices=["weak", "none"], default="weak")
    s.add_argument("--allow-global-search", action="store_true", default=False)
    s.add_argument("--transform-priority", type=str, nargs="+", default=["copy", "scale", "affine", "homography"])
    s.add_argument("--phash-max-dist-hi", type=int, default=2)
    s.add_argument("--phash-min-gap-hi", type=int, default=5)
    s.add_argument("--phash-max-dist-candidate", type=int, default=4)
    s.add_argument("--phash-min-gap-candidate", type=int, default=2)
    s.add_argument("--out-dir", type=str, required=True)

    s2 = sp.add_parser("phase1-physics-build", help="Build GAS-physics from reviewed accepted pairs.")
    s2.add_argument("--reviewed-csv", type=str, required=True)
    s2.add_argument("--yolo-root", type=str, required=True)
    s2.add_argument("--chips", type=str, nargs="+", required=True)
    s2.add_argument(
        "--accepted-review-statuses",
        type=str,
        nargs="+",
        default=["checked_pass", "checked_warn"],
        help="manual_review_status values to include in GAS-physics.",
    )
    s2.add_argument("--transform-priority", type=str, nargs="+", default=["copy", "scale", "affine", "homography"])
    s2.add_argument("--out-dir", type=str, required=True)
    return p


def main() -> None:
    args = _parser().parse_args()
    if args.cmd == "phase0a-smoke":
        _phase0a_smoke(args)
        return
    if args.cmd == "phase1-physics-build":
        _phase1_build_physics(args)
        return
    raise RuntimeError(f"Unsupported command: {args.cmd}")


if __name__ == "__main__":
    main()
