#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

_DISPLAY = os.environ.get("DISPLAY", "")
_DEFAULT_BACKEND = "TkAgg" if _DISPLAY else "Agg"
matplotlib.use(_DEFAULT_BACKEND)
import matplotlib.pyplot as plt
import numpy as np


def _load_csv(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    return rows, fields


def _write_csv(path: Path, rows: Sequence[Dict[str, str]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _parse_int(v: str, default: int = 0) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


def _read_image(path_str: str) -> Optional[np.ndarray]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _class_name(class_id: int) -> str:
    if class_id == 0:
        return "BLANK"
    if class_id == 1:
        return "REACT"
    return f"CLS{class_id}"


def _class_color_bgr(class_id: int) -> Tuple[int, int, int]:
    # BGR tuples for cv2 drawing.
    if class_id == 0:
        return (0, 212, 255)  # yellow-ish
    if class_id == 1:
        return (255, 229, 0)  # cyan-ish
    return (255, 77, 255)  # magenta fallback


def _arm_color_bgr(arm_role: str) -> Tuple[int, int, int]:
    role = str(arm_role or "").strip()
    if role == "ReferenceArm":
        return (224, 224, 224)  # gray
    if role == "Glucose":
        return (28, 159, 255)  # orange-ish (BGR)
    if role == "UricAcid":
        return (54, 29, 231)  # red-ish
    if role == "Cholesterol":
        return (182, 196, 46)  # teal-ish
    return (189, 189, 189)  # unknown gray


def _topology_path_for_dirty(chip_id: str, dirty_path: Path) -> Path:
    return Path("data/processed") / chip_id / "pred" / dirty_path.stem / "debug_stage1_topology.json"


def _build_topology_lookup(topology_json: Path) -> Dict[str, Any]:
    if not topology_json.exists():
        return {"exists": False, "points": [], "arm_role_by_template": {}}
    try:
        import json

        payload = json.loads(topology_json.read_text(encoding="utf-8"))
    except Exception:
        return {"exists": False, "points": [], "arm_role_by_template": {}}
    pts = payload.get("fitted_points", []) or []
    out_pts = []
    for p in pts:
        try:
            tid = str(p.get("template_id", ""))
            x = float(p.get("x"))
            y = float(p.get("y"))
            if not tid:
                continue
            out_pts.append({"template_id": tid, "x": x, "y": y})
        except Exception:
            continue
    arm_map = payload.get("semantic_arm_role_by_template", {}) or {}
    return {
        "exists": bool(out_pts),
        "points": out_pts,
        "arm_role_by_template": {str(k): str(v) for k, v in arm_map.items()},
    }


def _assign_arm_role_for_box(box: Dict[str, int], topo: Dict[str, Any]) -> str:
    if not topo.get("exists"):
        return "unknown"
    points = topo.get("points", []) or []
    if not points:
        return "unknown"
    cx = float(box["bbox_x"] + box["bbox_w"] * 0.5)
    cy = float(box["bbox_y"] + box["bbox_h"] * 0.5)
    best = min(points, key=lambda p: (p["x"] - cx) ** 2 + (p["y"] - cy) ** 2)
    tid = str(best.get("template_id", ""))
    if not tid:
        return "unknown"
    return str((topo.get("arm_role_by_template", {}) or {}).get(tid, "unknown"))


def _parse_yolo_to_bboxes(label_path: Path, width: int, height: int) -> List[Dict[str, int]]:
    if not label_path.exists():
        return []
    out: List[Dict[str, int]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        ln = line.strip()
        if not ln:
            continue
        toks = ln.split()
        if len(toks) < 5:
            continue
        try:
            vals = [float(x) for x in toks[1:]]
        except Exception:
            continue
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
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
        if x1 is None:
            continue
        bx = int(max(0, min(width - 1, round(x1))))
        by = int(max(0, min(height - 1, round(y1))))
        bw = int(max(1, min(width - bx, round(x2 - x1))))
        bh = int(max(1, min(height - by, round(y2 - y1))))
        cls = _parse_int(toks[0], -1)
        out.append({"class_id": cls, "bbox_x": bx, "bbox_y": by, "bbox_w": bw, "bbox_h": bh})
    return out


def _synthesize_overlay_from_dirty_and_label(dirty_path: str, matched_label: str, chip_id: str = "") -> Optional[np.ndarray]:
    if not dirty_path:
        return None
    raw_bgr = cv2.imread(str(dirty_path), cv2.IMREAD_COLOR)
    if raw_bgr is None:
        return None
    h, w = raw_bgr.shape[:2]
    boxes = _parse_yolo_to_bboxes(Path(matched_label), w, h) if matched_label else []
    topo = _build_topology_lookup(_topology_path_for_dirty(chip_id, Path(dirty_path))) if chip_id else {"exists": False}
    vis = raw_bgr.copy()
    for i, b in enumerate(boxes, start=1):
        x, y, bw, bh = int(b["bbox_x"]), int(b["bbox_y"]), int(b["bbox_w"]), int(b["bbox_h"])
        arm_role = _assign_arm_role_for_box(b, topo)
        color = _arm_color_bgr(arm_role)
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(
            vis,
            f"{i}",
            (x, max(14, y - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        vis,
        "Color map: Ref(BLANK)=gray, CW +90° Glucose=orange, +180° UricAcid=red, +270° Cholesterol=teal",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def _synthesize_mosaic_from_dirty_and_label(dirty_path: str, matched_label: str, chip_id: str = "") -> Optional[np.ndarray]:
    if not dirty_path:
        return None
    raw_bgr = cv2.imread(str(dirty_path), cv2.IMREAD_COLOR)
    if raw_bgr is None:
        return None
    h, w = raw_bgr.shape[:2]
    boxes = _parse_yolo_to_bboxes(Path(matched_label), w, h) if matched_label else []
    topo = _build_topology_lookup(_topology_path_for_dirty(chip_id, Path(dirty_path))) if chip_id else {"exists": False}
    if not boxes:
        return None
    # pick 3 top-left to bottom-right boxes for quick visual check
    boxes = sorted(boxes, key=lambda b: (b["bbox_y"], b["bbox_x"]))
    picks = boxes[:3]
    crops = []
    for b in picks:
        x, y, bw, bh = int(b["bbox_x"]), int(b["bbox_y"]), int(b["bbox_w"]), int(b["bbox_h"])
        c = raw_bgr[y : y + bh, x : x + bw]
        if c.size == 0:
            continue
        c = cv2.resize(c, (220, 220), interpolation=cv2.INTER_LINEAR)
        arm_role = _assign_arm_role_for_box(b, topo)
        cv2.putText(
            c,
            arm_role,
            (6, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            _arm_color_bgr(arm_role),
            1,
            cv2.LINE_AA,
        )
        c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
        crops.append(c)
    if not crops:
        return None
    while len(crops) < 3:
        crops.append(np.zeros_like(crops[0]))
    return np.concatenate(crops[:3], axis=1)


def _build_mosaic(paths: List[str], max_images: int = 4) -> Optional[np.ndarray]:
    imgs = []
    for p in paths[:max_images]:
        im = _read_image(p)
        if im is not None:
            imgs.append(im)
    if not imgs:
        return None

    target_h = 300
    resized = []
    for im in imgs:
        h, w = im.shape[:2]
        scale = target_h / max(1, h)
        nw = max(1, int(round(w * scale)))
        resized.append(cv2.resize(im, (nw, target_h), interpolation=cv2.INTER_LINEAR))

    if len(resized) == 1:
        return resized[0]
    if len(resized) == 2:
        return np.concatenate(resized, axis=1)
    if len(resized) == 3:
        top = np.concatenate(resized[:2], axis=1)
        bottom = resized[2]
        if bottom.shape[1] < top.shape[1]:
            pad = np.zeros((bottom.shape[0], top.shape[1] - bottom.shape[1], 3), dtype=bottom.dtype)
            bottom = np.concatenate([bottom, pad], axis=1)
        return np.concatenate([top, bottom], axis=0)
    # len 4
    top = np.concatenate(resized[:2], axis=1)
    bottom = np.concatenate(resized[2:4], axis=1)
    w = max(top.shape[1], bottom.shape[1])
    if top.shape[1] < w:
        top = np.concatenate([top, np.zeros((top.shape[0], w - top.shape[1], 3), dtype=top.dtype)], axis=1)
    if bottom.shape[1] < w:
        bottom = np.concatenate([bottom, np.zeros((bottom.shape[0], w - bottom.shape[1], 3), dtype=bottom.dtype)], axis=1)
    return np.concatenate([top, bottom], axis=0)


def _filter_rows(
    rows: List[Dict[str, str]],
    *,
    start_rank: int,
    max_items: int,
    only_priority: Optional[str],
    skip_reviewed: bool,
) -> List[int]:
    indices: List[int] = []
    for i, r in enumerate(rows):
        rank = _parse_int(r.get("review_rank", str(i + 1)), i + 1)
        if rank < start_rank:
            continue
        if only_priority and str(r.get("review_priority", "")).strip().lower() != only_priority:
            continue
        status = str(r.get("manual_review_status", "")).strip().lower()
        if skip_reviewed and status in {"checked_pass", "checked_warn", "checked_fail"}:
            continue
        indices.append(i)
    if max_items > 0:
        return indices[:max_items]
    return indices


def _render_single(
    row: Dict[str, str],
    pos: int,
    total: int,
) -> Tuple[str, Optional[str]]:
    overlay = _read_image(row.get("overlay_path", ""))
    if overlay is None:
        overlay = _synthesize_overlay_from_dirty_and_label(
            row.get("dirty_image", ""),
            row.get("matched_label", ""),
            row.get("chip_id", ""),
        )
    mosaics = [p for p in str(row.get("mosaic_paths", "")).split(";") if p.strip()]
    mosaic_img = _build_mosaic(mosaics, max_images=4)
    if mosaic_img is None:
        mosaic_img = _synthesize_mosaic_from_dirty_and_label(
            row.get("dirty_image", ""),
            row.get("matched_label", ""),
            row.get("chip_id", ""),
        )
    matched_img = _read_image(row.get("matched_image", ""))

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2)
    ax1 = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])

    ax1.set_title("Overlay")
    if overlay is not None:
        ax1.imshow(overlay)
    else:
        ax1.text(0.5, 0.5, "overlay missing", ha="center", va="center")
    ax1.axis("off")

    ax2.set_title("Replicate Mosaics (up to 4)")
    if mosaic_img is not None:
        ax2.imshow(mosaic_img)
    else:
        ax2.text(0.5, 0.5, "mosaic missing", ha="center", va="center")
    ax2.axis("off")

    ax3.set_title("Matched Source Image")
    if matched_img is not None:
        ax3.imshow(matched_img)
    else:
        ax3.text(0.5, 0.5, "matched image missing", ha="center", va="center")
    ax3.axis("off")

    current_status = row.get("manual_review_status", "unchecked")
    meta = (
        f"[{pos}/{total}] rank={row.get('review_rank','?')} chip={row.get('chip_id','?')} "
        f"priority={row.get('review_priority','?')} status={current_status}\n"
        f"dirty={Path(row.get('dirty_image','')).name} "
        f"method={row.get('match_method','?')} dist={row.get('match_distance','')} gap={row.get('match_gap','')} "
        f"bucket={row.get('bucket','?')} reasons={row.get('review_reasons','')}"
    )
    fig.suptitle(meta, fontsize=10)
    fig.text(
        0.01,
        0.01,
        "Keys: [p]=checked_pass  [w]=checked_warn  [f]=checked_fail  [u]=unchecked  [n]=next  [b]=back  [q]=save&quit",
        fontsize=10,
    )

    result: Dict[str, Optional[str]] = {"action": None, "status": None}

    def on_key(event):
        key = (event.key or "").lower()
        if key == "p":
            result["action"], result["status"] = "set_next", "checked_pass"
            plt.close(fig)
        elif key == "w":
            result["action"], result["status"] = "set_next", "checked_warn"
            plt.close(fig)
        elif key == "f":
            result["action"], result["status"] = "set_next", "checked_fail"
            plt.close(fig)
        elif key == "u":
            result["action"], result["status"] = "set_next", "unchecked"
            plt.close(fig)
        elif key == "n":
            result["action"], result["status"] = "next", None
            plt.close(fig)
        elif key == "b":
            result["action"], result["status"] = "back", None
            plt.close(fig)
        elif key == "q":
            result["action"], result["status"] = "quit", None
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show(block=True)
    plt.close(fig)
    return str(result["action"] or "next"), result["status"]


def _run_interactive(
    rows: List[Dict[str, str]],
    target_indices: List[int],
    output_csv: Path,
    fields: List[str],
    autosave_every: int,
) -> None:
    if "manual_review_status" not in fields:
        fields.append("manual_review_status")
    if "manual_review_ts" not in fields:
        fields.append("manual_review_ts")

    cursor = 0
    change_count = 0
    total = len(target_indices)
    while 0 <= cursor < total:
        ridx = target_indices[cursor]
        row = rows[ridx]
        action, status = _render_single(row, cursor + 1, total)
        if action == "set_next":
            row["manual_review_status"] = status or "unchecked"
            row["manual_review_ts"] = datetime.now().isoformat(timespec="seconds")
            change_count += 1
            cursor += 1
        elif action == "back":
            cursor = max(0, cursor - 1)
        elif action == "quit":
            break
        else:
            cursor += 1

        if autosave_every > 0 and change_count > 0 and (change_count % autosave_every == 0):
            _write_csv(output_csv, rows, fields)
            print(f"[autosave] {output_csv} (changes={change_count})")

    _write_csv(output_csv, rows, fields)
    print(f"[saved] {output_csv}")
    print(f"[done] reviewed_changes={change_count}, visited={cursor}/{total}")


def _run_headless(rows: List[Dict[str, str]], target_indices: List[int], output_csv: Path, fields: List[str]) -> None:
    if "manual_review_status" not in fields:
        fields.append("manual_review_status")
    if "manual_review_ts" not in fields:
        fields.append("manual_review_ts")

    print("Headless review mode.")
    print("Type: p=checked_pass, w=checked_warn, f=checked_fail, u=unchecked, n=next, b=back, q=quit")
    cursor = 0
    while 0 <= cursor < len(target_indices):
        ridx = target_indices[cursor]
        row = rows[ridx]
        print("\n" + "=" * 100)
        print(
            f"[{cursor+1}/{len(target_indices)}] rank={row.get('review_rank')} chip={row.get('chip_id')} "
            f"priority={row.get('review_priority')} status={row.get('manual_review_status')}"
        )
        print(f"dirty:   {row.get('dirty_image')}")
        print(f"overlay: {row.get('overlay_path')}")
        print(f"mosaic:  {row.get('mosaic_paths')}")
        print(f"method={row.get('match_method')} dist={row.get('match_distance')} gap={row.get('match_gap')} bucket={row.get('bucket')}")
        print(f"reasons={row.get('review_reasons')}")
        try:
            cmd = input("decision [p/w/f/u/n/b/q]: ").strip().lower()
        except EOFError:
            cmd = "q"
        if cmd == "p":
            row["manual_review_status"] = "checked_pass"
            row["manual_review_ts"] = datetime.now().isoformat(timespec="seconds")
            cursor += 1
        elif cmd == "w":
            row["manual_review_status"] = "checked_warn"
            row["manual_review_ts"] = datetime.now().isoformat(timespec="seconds")
            cursor += 1
        elif cmd == "f":
            row["manual_review_status"] = "checked_fail"
            row["manual_review_ts"] = datetime.now().isoformat(timespec="seconds")
            cursor += 1
        elif cmd == "u":
            row["manual_review_status"] = "unchecked"
            row["manual_review_ts"] = datetime.now().isoformat(timespec="seconds")
            cursor += 1
        elif cmd == "b":
            cursor = max(0, cursor - 1)
        elif cmd == "q":
            break
        else:
            cursor += 1

    _write_csv(output_csv, rows, fields)
    print(f"[saved] {output_csv}")


def _load_panel_manifest(panel_dir: Path) -> Dict[str, str]:
    manifest_path = panel_dir / "review_panels_manifest.csv"
    if not manifest_path.exists():
        return {}
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out: Dict[str, str] = {}
    for r in rows:
        rank = str(r.get("review_rank", "")).strip()
        panel = str(r.get("panel_path", "")).strip()
        if rank and panel:
            out[rank] = panel
    return out


def _open_external_image(path: Path) -> None:
    uri = path.resolve().as_uri()
    try:
        webbrowser.open(uri)
        return
    except Exception:
        pass
    try:
        subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def _run_panel_review(
    rows: List[Dict[str, str]],
    target_indices: List[int],
    output_csv: Path,
    fields: List[str],
    panel_dir: Path,
) -> None:
    if "manual_review_status" not in fields:
        fields.append("manual_review_status")
    if "manual_review_ts" not in fields:
        fields.append("manual_review_ts")

    rank_to_panel = _load_panel_manifest(panel_dir)
    if not rank_to_panel:
        print(f"[warn] panel manifest missing under {panel_dir}, fallback to headless mode.")
        _run_headless(rows, target_indices, output_csv, fields)
        return

    print("Panel review mode.")
    print("For each sample, image opens automatically. Input: p/w/f/u/n/b/q")
    cursor = 0
    while 0 <= cursor < len(target_indices):
        ridx = target_indices[cursor]
        row = rows[ridx]
        rank = str(row.get("review_rank", "")).strip()
        panel_path = Path(rank_to_panel.get(rank, ""))
        if panel_path.exists():
            _open_external_image(panel_path)
        else:
            print(f"[warn] panel missing for rank={rank}: {panel_path}")

        print("\n" + "=" * 100)
        print(
            f"[{cursor+1}/{len(target_indices)}] rank={rank} chip={row.get('chip_id')} "
            f"priority={row.get('review_priority')} status={row.get('manual_review_status')}"
        )
        print(f"panel:  {panel_path if panel_path else '(none)'}")
        print(f"dirty:  {row.get('dirty_image')}")
        print(f"method={row.get('match_method')} dist={row.get('match_distance')} gap={row.get('match_gap')} bucket={row.get('bucket')}")
        print(f"reasons={row.get('review_reasons')}")
        try:
            cmd = input("decision [p/w/f/u/n/b/q]: ").strip().lower()
        except EOFError:
            cmd = "q"

        if cmd == "p":
            row["manual_review_status"] = "checked_pass"
            row["manual_review_ts"] = datetime.now().isoformat(timespec="seconds")
            cursor += 1
        elif cmd == "w":
            row["manual_review_status"] = "checked_warn"
            row["manual_review_ts"] = datetime.now().isoformat(timespec="seconds")
            cursor += 1
        elif cmd == "f":
            row["manual_review_status"] = "checked_fail"
            row["manual_review_ts"] = datetime.now().isoformat(timespec="seconds")
            cursor += 1
        elif cmd == "u":
            row["manual_review_status"] = "unchecked"
            row["manual_review_ts"] = datetime.now().isoformat(timespec="seconds")
            cursor += 1
        elif cmd == "b":
            cursor = max(0, cursor - 1)
        elif cmd == "q":
            break
        else:
            cursor += 1

        _write_csv(output_csv, rows, fields)

    _write_csv(output_csv, rows, fields)
    print(f"[saved] {output_csv}")


def _export_review_panels(
    rows: List[Dict[str, str]],
    target_indices: List[int],
    out_dir: Path,
    limit: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, str]] = []
    chosen = target_indices if limit <= 0 else target_indices[:limit]
    total = len(chosen)
    for i, ridx in enumerate(chosen, start=1):
        row = rows[ridx]
        overlay = _read_image(row.get("overlay_path", ""))
        if overlay is None:
            overlay = _synthesize_overlay_from_dirty_and_label(
                row.get("dirty_image", ""),
                row.get("matched_label", ""),
                row.get("chip_id", ""),
            )
        mosaics = [p for p in str(row.get("mosaic_paths", "")).split(";") if p.strip()]
        mosaic_img = _build_mosaic(mosaics, max_images=4)
        if mosaic_img is None:
            mosaic_img = _synthesize_mosaic_from_dirty_and_label(
                row.get("dirty_image", ""),
                row.get("matched_label", ""),
                row.get("chip_id", ""),
            )
        matched_img = _read_image(row.get("matched_image", ""))

        fig = plt.figure(figsize=(14, 8))
        gs = fig.add_gridspec(2, 2)
        ax1 = fig.add_subplot(gs[:, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, 1])

        ax1.set_title("Overlay")
        if overlay is not None:
            ax1.imshow(overlay)
        else:
            ax1.text(0.5, 0.5, "overlay missing", ha="center", va="center")
        ax1.axis("off")

        ax2.set_title("Replicate Mosaics (up to 4)")
        if mosaic_img is not None:
            ax2.imshow(mosaic_img)
        else:
            ax2.text(0.5, 0.5, "mosaic missing", ha="center", va="center")
        ax2.axis("off")

        ax3.set_title("Matched Source Image")
        if matched_img is not None:
            ax3.imshow(matched_img)
        else:
            ax3.text(0.5, 0.5, "matched image missing", ha="center", va="center")
        ax3.axis("off")

        meta = (
            f"[{i}/{total}] rank={row.get('review_rank','?')} chip={row.get('chip_id','?')} "
            f"priority={row.get('review_priority','?')} status={row.get('manual_review_status','unchecked')}\n"
            f"dirty={Path(row.get('dirty_image','')).name} "
            f"method={row.get('match_method','?')} dist={row.get('match_distance','')} gap={row.get('match_gap','')} "
            f"bucket={row.get('bucket','?')} reasons={row.get('review_reasons','')}"
        )
        fig.suptitle(meta, fontsize=10)
        fig.text(0.01, 0.01, "Set manual_review_status in CSV: checked_pass / checked_warn / checked_fail", fontsize=10)

        out_png = out_dir / f"{i:03d}_rank{row.get('review_rank','0')}_{row.get('chip_id','na')}_{Path(row.get('dirty_image','')).stem}.png"
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)

        manifest.append(
            {
                "panel_index": str(i),
                "review_rank": str(row.get("review_rank", "")),
                "chip_id": str(row.get("chip_id", "")),
                "dirty_image": str(row.get("dirty_image", "")),
                "match_method": str(row.get("match_method", "")),
                "match_distance": str(row.get("match_distance", "")),
                "match_gap": str(row.get("match_gap", "")),
                "bucket": str(row.get("bucket", "")),
                "review_priority": str(row.get("review_priority", "")),
                "manual_review_status": str(row.get("manual_review_status", "")),
                "panel_path": str(out_png),
                "overlay_path": str(row.get("overlay_path", "")),
                "mosaic_paths": str(row.get("mosaic_paths", "")),
                "matched_image": str(row.get("matched_image", "")),
            }
        )

    fields = []
    for m in manifest:
        for k in m.keys():
            if k not in fields:
                fields.append(k)
    _write_csv(out_dir / "review_panels_manifest.csv", manifest, fields)
    print(f"[export] panels={len(manifest)} -> {out_dir}")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Semi-automatic reviewer for annotation bridge queue.")
    p.add_argument("--queue-csv", type=str, required=True, help="Input queue CSV (ranked).")
    p.add_argument("--output-csv", type=str, default="", help="Output CSV path. Default: overwrite queue-csv.")
    p.add_argument("--start-rank", type=int, default=1)
    p.add_argument("--max-items", type=int, default=0, help="0 means all.")
    p.add_argument("--only-priority", type=str, default="", choices=["", "high", "medium", "low"])
    p.add_argument("--skip-reviewed", action="store_true", default=False)
    p.add_argument("--autosave-every", type=int, default=5)
    p.add_argument("--headless", action="store_true", default=False)
    p.add_argument("--export-panels-dir", type=str, default="", help="If set, export review panel images for selected rows.")
    p.add_argument("--export-limit", type=int, default=20, help="Max exported panels when --export-panels-dir is set. 0 means all selected.")
    p.add_argument("--panel-review-dir", type=str, default="", help="Review using pre-exported panel images + terminal decisions.")
    return p


def main() -> None:
    args = _parser().parse_args()
    queue_csv = Path(args.queue_csv)
    output_csv = Path(args.output_csv) if args.output_csv else queue_csv

    rows, fields = _load_csv(queue_csv)
    target_indices = _filter_rows(
        rows,
        start_rank=max(1, int(args.start_rank)),
        max_items=max(0, int(args.max_items)),
        only_priority=(args.only_priority.strip().lower() or None),
        skip_reviewed=bool(args.skip_reviewed),
    )
    if not target_indices:
        print("No rows selected by current filters.")
        return

    print(
        f"Selected {len(target_indices)} rows from {queue_csv} "
        f"(start_rank={args.start_rank}, only_priority={args.only_priority or 'ALL'}, skip_reviewed={args.skip_reviewed})"
    )
    if args.export_panels_dir:
        _export_review_panels(
            rows=rows,
            target_indices=target_indices,
            out_dir=Path(args.export_panels_dir),
            limit=max(0, int(args.export_limit)),
        )
        return
    if args.panel_review_dir:
        _run_panel_review(
            rows=rows,
            target_indices=target_indices,
            output_csv=output_csv,
            fields=fields,
            panel_dir=Path(args.panel_review_dir),
        )
        return
    if args.headless:
        _run_headless(rows, target_indices, output_csv, fields)
    else:
        if _DEFAULT_BACKEND == "Agg":
            print("GUI backend unavailable (headless). Falling back to terminal mode.")
            _run_headless(rows, target_indices, output_csv, fields)
            return
        _run_interactive(rows, target_indices, output_csv, fields, autosave_every=max(1, int(args.autosave_every)))


if __name__ == "__main__":
    main()
