#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2


@dataclass
class Box:
    cls: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float = 1.0
    source: str = "unknown"

    def normalized(self, w: int, h: int) -> Tuple[float, float, float, float]:
        xx1 = max(0, min(w - 1, self.x1))
        yy1 = max(0, min(h - 1, self.y1))
        xx2 = max(xx1 + 1, min(w, self.x2))
        yy2 = max(yy1 + 1, min(h, self.y2))
        bw = float(xx2 - xx1)
        bh = float(yy2 - yy1)
        cx = float(xx1) + 0.5 * bw
        cy = float(yy1) + 0.5 * bh
        return cx / float(w), cy / float(h), bw / float(w), bh / float(h)


def _read_detections_json(path: Path) -> List[Box]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    dets = obj.get("detections", []) if isinstance(obj, dict) else []
    out: List[Box] = []
    for d in dets:
        bbox = d.get("bbox", [])
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        # yolo_raw_detections.json stores xywh (top-left x,y,w,h)
        x, y, bw, bh = [int(round(float(v))) for v in bbox[:4]]
        x1 = x
        y1 = y
        x2 = x + bw
        y2 = y + bh
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(
            Box(
                cls=int(d.get("class_id", 1)),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=float(d.get("confidence", 1.0)),
                source="detections_json",
            )
        )
    return out


def _read_yolo_txt(path: Path, w: int, h: int) -> List[Box]:
    out: List[Box] = []
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        toks = s.split()
        if len(toks) < 5:
            continue
        cls = int(float(toks[0]))
        cx = float(toks[1]) * w
        cy = float(toks[2]) * h
        bw = float(toks[3]) * w
        bh = float(toks[4]) * h
        x1 = int(round(cx - 0.5 * bw))
        y1 = int(round(cy - 0.5 * bh))
        x2 = int(round(cx + 0.5 * bw))
        y2 = int(round(cy + 0.5 * bh))
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(Box(cls=cls, x1=x1, y1=y1, x2=x2, y2=y2, source="yolo_txt"))
    return out


def _color(cls: int) -> Tuple[int, int, int]:
    # BGR
    return (0, 220, 220) if int(cls) == 0 else (255, 220, 50)


def _save_panel(image, boxes: Sequence[Box], out_path: Path, note: str = "") -> None:
    vis = image.copy()
    for i, b in enumerate(boxes, start=1):
        c = _color(b.cls)
        cv2.rectangle(vis, (b.x1, b.y1), (b.x2, b.y2), c, 2, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"{i}:c{b.cls} conf={b.confidence:.2f}",
            (b.x1, max(14, b.y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            c,
            1,
            cv2.LINE_AA,
        )
    if note:
        cv2.putText(
            vis,
            note,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (230, 230, 230),
            2,
            cv2.LINE_AA,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def _write_template_csv(path: Path, boxes: Sequence[Box], auto_keep_topk: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ranked = sorted(range(len(boxes)), key=lambda i: float(boxes[i].confidence), reverse=True)
    topk_ids = set(ranked[: max(0, int(auto_keep_topk))])
    fields = [
        "candidate_id",
        "keep",
        "class_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "confidence",
        "source",
        "note",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, b in enumerate(boxes, start=1):
            w.writerow(
                {
                    "candidate_id": i,
                    "keep": 1 if (i - 1) in topk_ids else 0,
                    "class_id": int(b.cls),
                    "x1": int(b.x1),
                    "y1": int(b.y1),
                    "x2": int(b.x2),
                    "y2": int(b.y2),
                    "confidence": float(b.confidence),
                    "source": b.source,
                    "note": "",
                }
            )


def _read_selected_csv(path: Path) -> List[Box]:
    out: List[Box] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            keep = str(row.get("keep", "0")).strip().lower()
            is_keep = keep in {"1", "true", "yes", "y", "pass"}
            if not is_keep:
                continue
            out.append(
                Box(
                    cls=int(float(row.get("class_id", 1))),
                    x1=int(float(row["x1"])),
                    y1=int(float(row["y1"])),
                    x2=int(float(row["x2"])),
                    y2=int(float(row["y2"])),
                    confidence=float(row.get("confidence", 1.0) or 1.0),
                    source=str(row.get("source", "template_csv")),
                )
            )
    return out


def _parse_ids(text: str) -> set[int]:
    out: set[int] = set()
    s = (text or "").strip()
    if not s:
        return out
    for tok in s.split(","):
        t = tok.strip()
        if not t:
            continue
        out.add(int(t))
    return out


def _save_yolo(path: Path, boxes: Sequence[Box], w: int, h: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for b in boxes:
        cx, cy, bw, bh = b.normalized(w, h)
        lines.append(f"{int(b.cls)} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_index_csv(csv_path: Path, image_path: Path, label_path: Path, preview_path: Path, n_boxes: int) -> None:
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


def cmd_export_template(args: argparse.Namespace) -> None:
    image_path = Path(args.image)
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"failed to read image: {image_path}")
    h, w = img.shape[:2]

    boxes: List[Box] = []
    if args.init_detections_json:
        boxes.extend(_read_detections_json(Path(args.init_detections_json)))
    if args.init_label_txt:
        boxes.extend(_read_yolo_txt(Path(args.init_label_txt), w=w, h=h))
    if not boxes:
        raise RuntimeError("no candidate boxes found. provide --init-detections-json or --init-label-txt")

    _write_template_csv(Path(args.out_template_csv), boxes, auto_keep_topk=int(args.auto_keep_topk))
    _save_panel(
        image=img,
        boxes=boxes,
        out_path=Path(args.out_panel),
        note="Edit CSV: keep=1/0, class_id=0/1, x1/y1/x2/y2",
    )
    print(f"[ok] panel: {args.out_panel}")
    print(f"[ok] template csv: {args.out_template_csv}")
    print("Next: edit CSV, then run subcommand 'finalize'.")


def cmd_finalize(args: argparse.Namespace) -> None:
    image_path = Path(args.image)
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"failed to read image: {image_path}")
    h, w = img.shape[:2]

    selected = _read_selected_csv(Path(args.template_csv))
    n = len(selected)
    if n == 0:
        raise RuntimeError("no selected boxes in template_csv (keep=1)")
    expect = int(args.expect_count)

    if args.set_all_class is not None:
        cls = int(args.set_all_class)
        for b in selected:
            b.cls = cls
        blank_ids = _parse_ids(args.blank_ids)
        # blank_ids is 1-based index in selected order after keep-filter
        for i, b in enumerate(selected, start=1):
            if i in blank_ids:
                b.cls = 0

    if expect > 0 and n != expect and not args.force:
        raise RuntimeError(
            f"selected boxes={n}, expect_count={expect}. "
            "If intentional, re-run with --force."
        )

    out_label = Path(args.out_label)
    out_preview = Path(args.out_preview)
    out_index = Path(args.out_index_csv)
    _save_yolo(out_label, selected, w=w, h=h)
    _save_panel(img, selected, out_preview, note=f"FINAL n={n}")
    _write_index_csv(out_index, image_path, out_label, out_preview, n_boxes=n)
    n0 = sum(1 for b in selected if int(b.cls) == 0)
    n1 = sum(1 for b in selected if int(b.cls) == 1)
    print(f"[saved] label={out_label}")
    print(f"[saved] preview={out_preview}")
    print(f"[saved] index={out_index}")
    print(f"[stats] n={n} class0_blank={n0} class1_react={n1}")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Headless manual annotation helper (no GUI window required).")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-template", help="Export candidate panel + editable CSV template.")
    p_exp.add_argument("--image", required=True, type=str)
    p_exp.add_argument("--init-detections-json", type=str, default="")
    p_exp.add_argument("--init-label-txt", type=str, default="")
    p_exp.add_argument("--out-template-csv", required=True, type=str)
    p_exp.add_argument("--out-panel", required=True, type=str)
    p_exp.add_argument("--auto-keep-topk", type=int, default=12)
    p_exp.set_defaults(func=cmd_export_template)

    p_fin = sub.add_parser("finalize", help="Build final YOLO label from edited CSV template.")
    p_fin.add_argument("--image", required=True, type=str)
    p_fin.add_argument("--template-csv", required=True, type=str)
    p_fin.add_argument("--out-label", required=True, type=str)
    p_fin.add_argument("--out-preview", required=True, type=str)
    p_fin.add_argument("--out-index-csv", required=True, type=str)
    p_fin.add_argument("--expect-count", type=int, default=12)
    p_fin.add_argument("--set-all-class", type=int, default=None, help="Optional override class for all selected boxes.")
    p_fin.add_argument(
        "--blank-ids",
        type=str,
        default="",
        help="1-based selected indices to force class=0, e.g. '4' or '1,7'. Used with --set-all-class.",
    )
    p_fin.add_argument("--force", action="store_true")
    p_fin.set_defaults(func=cmd_finalize)

    return p


if __name__ == "__main__":
    args = _parser().parse_args()
    args.func(args)
