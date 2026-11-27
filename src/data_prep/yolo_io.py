"""Shared YOLO-format label parsing, coordinate conversion, and COCO class constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

COCO_NAMES: dict[int, str] = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench", 14: "bird",
    15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite", 34: "baseball bat",
    35: "baseball glove", 36: "skateboard", 37: "surfboard", 38: "tennis racket", 39: "bottle",
    40: "wine glass", 41: "cup", 42: "fork", 43: "knife", 44: "spoon",
    45: "bowl", 46: "banana", 47: "apple", 48: "sandwich", 49: "orange",
    50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza", 54: "donut",
    55: "cake", 56: "chair", 57: "couch", 58: "potted plant", 59: "bed",
    60: "dining table", 61: "toilet", 62: "tv", 63: "laptop", 64: "mouse",
    65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave", 69: "oven",
    70: "toaster", 71: "sink", 72: "refrigerator", 73: "book", 74: "clock",
    75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier", 79: "toothbrush",
}

COCO_NAME_TO_ID: dict[str, int] = {name: cid for cid, name in COCO_NAMES.items()}


@dataclass(frozen=True)
class YoloBox:
    """Single normalized YOLO bounding box row."""

    class_id: int
    xc: float
    yc: float
    w: float
    h: float

    def to_yolo_line(self) -> str:
        return f"{self.class_id} {self.xc:.6f} {self.yc:.6f} {self.w:.6f} {self.h:.6f}"


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config dictionary safely."""
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {config_path}, got {type(data)}")
    return data


def list_images(images_dir: Path) -> list[Path]:
    """Return sorted image files inside `images_dir` (recursively)."""
    if not images_dir.exists():
        return []
    return sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_yolo_label_file(label_path: Path) -> list[YoloBox]:
    """Parse a YOLO `.txt` label file into `YoloBox` objects."""
    if not label_path.exists():
        return []
    boxes: list[YoloBox] = []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return boxes
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        parts = raw_line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(
                f"{label_path}:{line_no} expected 5 columns, got {len(parts)}: {raw_line!r}"
            )
        cls_float = float(parts[0])
        if not cls_float.is_integer():
            raise ValueError(f"{label_path}:{line_no} non-integer class_id: {parts[0]!r}")
        boxes.append(
            YoloBox(
                class_id=int(cls_float),
                xc=float(parts[1]),
                yc=float(parts[2]),
                w=float(parts[3]),
                h=float(parts[4]),
            )
        )
    return boxes


def write_yolo_label_file(label_path: Path, boxes: Sequence[YoloBox]) -> None:
    """Write `YoloBox` rows to a YOLO `.txt` file (creates empty file if empty)."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(b.to_yolo_line() for b in boxes)
    if content:
        content += "\n"
    label_path.write_text(content, encoding="utf-8")


def yolo_to_xyxy(box: YoloBox, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Convert normalized YOLO `(xc, yc, w, h)` to clipped pixel `(x1, y1, x2, y2)`."""
    bw = box.w * img_w
    bh = box.h * img_h
    cx = box.xc * img_w
    cy = box.yc * img_h
    x1 = max(0, min(img_w, int(round(cx - 0.5 * bw))))
    y1 = max(0, min(img_h, int(round(cy - 0.5 * bh))))
    x2 = max(0, min(img_w, int(round(cx + 0.5 * bw))))
    y2 = max(0, min(img_h, int(round(cy + 0.5 * bh))))
    return x1, y1, x2, y2


def polygon_to_yolo_box(
    polygon: Any,
    img_w: int,
    img_h: int,
    class_id: int = 0,
) -> tuple[YoloBox, float, float] | None:
    """Convert a 4-point polygon into a normalized axis-aligned `YoloBox` + pixel (w, h)."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image size: {img_w}x{img_h}")
    xs = [float(pt[0]) for pt in polygon]
    ys = [float(pt[1]) for pt in polygon]
    x1 = max(0.0, min(float(img_w), min(xs)))
    x2 = max(0.0, min(float(img_w), max(xs)))
    y1 = max(0.0, min(float(img_h), min(ys)))
    y2 = max(0.0, min(float(img_h), max(ys)))

    pw = x2 - x1
    ph = y2 - y1
    if pw <= 0.0 or ph <= 0.0:
        return None

    xc = min(1.0, max(0.0, (x1 + 0.5 * pw) / img_w))
    yc = min(1.0, max(0.0, (y1 + 0.5 * ph) / img_h))
    nw = min(1.0, max(0.0, pw / img_w))
    nh = min(1.0, max(0.0, ph / img_h))
    return YoloBox(class_id=class_id, xc=xc, yc=yc, w=nw, h=nh), pw, ph
