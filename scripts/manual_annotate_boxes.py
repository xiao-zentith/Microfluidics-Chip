#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Box:
    cls: int
    x1: int
    y1: int
    x2: int
    y2: int

    def normalized(self, w: int, h: int) -> Tuple[float, float, float, float]:
        xx1 = max(0, min(w - 1, self.x1))
        yy1 = max(0, min(h - 1, self.y1))
        xx2 = max(xx1 + 1, min(w, self.x2))
        yy2 = max(yy1 + 1, min(h, self.y2))
        bw = float(xx2 - xx1)
        bh = float(yy2 - yy1)
        cx = float(xx1) + bw * 0.5
        cy = float(yy1) + bh * 0.5
        return cx / float(w), cy / float(h), bw / float(w), bh / float(h)


class AnnotatorState:
    def __init__(self, img: np.ndarray, expect_count: int, start_class: int) -> None:
        self.img = img
        self.expect_count = int(expect_count)
        self.current_class = int(start_class)
        self.boxes: List[Box] = []
        self.dragging = False
        self.start_pt: Tuple[int, int] = (0, 0)
        self.curr_pt: Tuple[int, int] = (0, 0)
        self.last_click: Tuple[int, int] = (0, 0)

    def add_box(self, x1: int, y1: int, x2: int, y2: int) -> None:
        ax1, ax2 = sorted([int(x1), int(x2)])
        ay1, ay2 = sorted([int(y1), int(y2)])
        if (ax2 - ax1) < 3 or (ay2 - ay1) < 3:
            return
        self.boxes.append(Box(cls=self.current_class, x1=ax1, y1=ay1, x2=ax2, y2=ay2))

    def remove_nearest(self, x: int, y: int, radius: float = 60.0) -> bool:
        if not self.boxes:
            return False
        idx = -1
        best = 1e18
        for i, b in enumerate(self.boxes):
            cx = 0.5 * (b.x1 + b.x2)
            cy = 0.5 * (b.y1 + b.y2)
            d2 = (cx - x) ** 2 + (cy - y) ** 2
            if d2 < best:
                best = d2
                idx = i
        if idx < 0:
            return False
        if (best ** 0.5) > float(radius):
            return False
        self.boxes.pop(idx)
        return True

    def class_counts(self) -> Tuple[int, int]:
        n0 = sum(1 for b in self.boxes if int(b.cls) == 0)
        n1 = sum(1 for b in self.boxes if int(b.cls) == 1)
        return n0, n1

    def _color(self, cls: int) -> Tuple[int, int, int]:
        # BGR
        return (0, 220, 220) if int(cls) == 0 else (255, 220, 50)

    def render(self) -> np.ndarray:
        vis = self.img.copy()
        for i, b in enumerate(self.boxes, start=1):
            c = self._color(b.cls)
            cv2.rectangle(vis, (b.x1, b.y1), (b.x2, b.y2), c, 2, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"{i}:c{b.cls}",
                (b.x1, max(12, b.y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                c,
                1,
                cv2.LINE_AA,
            )

        if self.dragging:
            c = self._color(self.current_class)
            cv2.rectangle(vis, self.start_pt, self.curr_pt, c, 1, cv2.LINE_AA)

        h, _ = vis.shape[:2]
        n0, n1 = self.class_counts()
        info = [
            f"class={self.current_class} (0=BLANK,1=REACT)   boxes={len(self.boxes)}  c0={n0} c1={n1}",
            "L-drag: add box | R-click: delete nearest | u: undo | c: clear | 0/1: set class",
            "s: save | q: quit(no save) | h: print help",
        ]
        y = max(20, h - 60)
        for i, t in enumerate(info):
            cv2.putText(vis, t, (10, y + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        return vis


def _save_yolo(label_path: Path, boxes: List[Box], img_w: int, img_h: int) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for b in boxes:
        cx, cy, bw, bh = b.normalized(img_w, img_h)
        lines.append(f"{int(b.cls)} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _save_preview(preview_path: Path, state: AnnotatorState) -> None:
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    vis = state.render()
    cv2.imwrite(str(preview_path), vis)


def _load_yolo(label_path: Path, img_w: int, img_h: int) -> List[Box]:
    if not label_path.exists():
        return []
    out: List[Box] = []
    for ln in label_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        toks = s.split()
        if len(toks) < 5:
            continue
        try:
            cls = int(float(toks[0]))
            cx = float(toks[1]) * img_w
            cy = float(toks[2]) * img_h
            bw = float(toks[3]) * img_w
            bh = float(toks[4]) * img_h
        except Exception:
            continue
        x1 = int(round(cx - 0.5 * bw))
        y1 = int(round(cy - 0.5 * bh))
        x2 = int(round(cx + 0.5 * bw))
        y2 = int(round(cy + 0.5 * bh))
        out.append(Box(cls=cls, x1=x1, y1=y1, x2=x2, y2=y2))
    return out


def _write_csv_index(csv_path: Path, image_path: Path, label_path: Path, preview_path: Path, n_boxes: int) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_path", "label_path", "preview_path", "n_boxes"]
    rows = []
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rr = csv.DictReader(f)
            for r in rr:
                rows.append(dict(r))
    rows = [r for r in rows if str(r.get("image_path", "")) != str(image_path)]
    rows.append(
        {
            "image_path": str(image_path),
            "label_path": str(label_path),
            "preview_path": str(preview_path),
            "n_boxes": int(n_boxes),
        }
    )
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _print_help() -> None:
    print("Controls:")
    print("  Left drag: add bbox with current class")
    print("  Right click: delete nearest bbox")
    print("  0/1: set current class (0=BLANK,1=REACT)")
    print("  u: undo last bbox")
    print("  c: clear all")
    print("  s: save")
    print("  q: quit without save")


def run(args: argparse.Namespace) -> None:
    image_path = Path(args.image)
    out_label = Path(args.out_label)
    out_preview = Path(args.out_preview)
    out_index_csv = Path(args.out_index_csv)
    win_name = str(args.window_name)

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"failed to read image: {image_path}")
    h, w = img.shape[:2]
    state = AnnotatorState(img=img, expect_count=int(args.expect_count), start_class=int(args.start_class))

    init_label: Optional[Path] = None
    if args.init_label:
        init_label = Path(args.init_label)
    elif out_label.exists():
        init_label = out_label

    if init_label and init_label.exists():
        state.boxes = _load_yolo(init_label, img_w=w, img_h=h)
        print(f"[init] loaded {len(state.boxes)} boxes from {init_label}")

    _print_help()
    print(f"[image] {image_path}")
    print(f"[save_label] {out_label}")
    print(f"[save_preview] {out_preview}")

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        state.last_click = (int(x), int(y))
        if event == cv2.EVENT_LBUTTONDOWN:
            state.dragging = True
            state.start_pt = (int(x), int(y))
            state.curr_pt = (int(x), int(y))
        elif event == cv2.EVENT_MOUSEMOVE and state.dragging:
            state.curr_pt = (int(x), int(y))
        elif event == cv2.EVENT_LBUTTONUP and state.dragging:
            state.dragging = False
            state.curr_pt = (int(x), int(y))
            state.add_box(state.start_pt[0], state.start_pt[1], state.curr_pt[0], state.curr_pt[1])
        elif event == cv2.EVENT_RBUTTONDOWN:
            _ = state.remove_nearest(int(x), int(y), radius=float(args.delete_radius))

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, int(max(800, min(1600, w))), int(max(600, min(1200, h))))
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        vis = state.render()
        cv2.imshow(win_name, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            continue
        if key in (ord("q"), 27):
            print("[quit] no save")
            break
        if key == ord("h"):
            _print_help()
        elif key == ord("0"):
            state.current_class = 0
        elif key == ord("1"):
            state.current_class = 1
        elif key == ord("u"):
            if state.boxes:
                state.boxes.pop()
        elif key == ord("c"):
            state.boxes.clear()
        elif key == ord("s"):
            n = len(state.boxes)
            if n != int(args.expect_count):
                print(
                    f"[warn] expect_count={args.expect_count}, current={n}. "
                    f"Press 's' again within 1 sec to force save."
                )
                k2 = cv2.waitKey(1000) & 0xFF
                if k2 != ord("s"):
                    continue
            _save_yolo(out_label, state.boxes, img_w=w, img_h=h)
            _save_preview(out_preview, state)
            _write_csv_index(
                csv_path=out_index_csv,
                image_path=image_path,
                label_path=out_label,
                preview_path=out_preview,
                n_boxes=len(state.boxes),
            )
            n0, n1 = state.class_counts()
            print(f"[saved] label={out_label} preview={out_preview} n={len(state.boxes)} c0={n0} c1={n1}")
            break

    cv2.destroyAllWindows()


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Semi-automatic manual box annotator (YOLO txt output).")
    p.add_argument("--image", required=True, type=str, help="Image path to annotate.")
    p.add_argument("--out-label", required=True, type=str, help="Output YOLO txt label path.")
    p.add_argument("--out-preview", required=True, type=str, help="Output preview image path.")
    p.add_argument(
        "--out-index-csv",
        type=str,
        default="runs/manual_annotation/review_index.csv",
        help="Append/update index CSV of saved annotations.",
    )
    p.add_argument("--init-label", type=str, default="", help="Optional existing YOLO txt to preload.")
    p.add_argument("--expect-count", type=int, default=12, help="Expected number of boxes.")
    p.add_argument("--start-class", type=int, default=1, help="Initial class id.")
    p.add_argument("--delete-radius", type=float, default=60.0, help="Right-click delete nearest box radius.")
    p.add_argument("--window-name", type=str, default="manual_annotate_boxes")
    return p


if __name__ == "__main__":
    run(_parser().parse_args())
