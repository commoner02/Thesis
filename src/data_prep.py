"""Dataset curation, COCO subset filtering, RapidOCR pseudo-labeling, audit viewer & sanity check."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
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
    """Normalized YOLO bounding box row."""

    class_id: int
    xc: float
    yc: float
    w: float
    h: float

    def to_yolo_line(self) -> str:
        return f"{self.class_id} {self.xc:.6f} {self.yc:.6f} {self.w:.6f} {self.h:.6f}"


@dataclass
class SanityReport:
    """Dataset alignment and coordinate integrity report."""

    total_images: int = 0
    total_obj_boxes: int = 0
    total_txt_boxes: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0 and self.total_images > 0


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    return data


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    return sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_yolo_labels(label_path: Path) -> list[YoloBox]:
    if not label_path.exists():
        return []
    boxes: list[YoloBox] = []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return boxes
    for line_no, raw in enumerate(text.splitlines(), start=1):
        parts = raw.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no} expected 5 columns, got {len(parts)}")
        cls_f = float(parts[0])
        if not cls_f.is_integer():
            raise ValueError(f"{label_path}:{line_no} non-integer class_id: {parts[0]!r}")
        boxes.append(
            YoloBox(int(cls_f), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        )
    return boxes


def write_yolo_labels(label_path: Path, boxes: Sequence[YoloBox]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(b.to_yolo_line() for b in boxes)
    if content:
        content += "\n"
    label_path.write_text(content, encoding="utf-8")


def yolo_to_xyxy(box: YoloBox, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    bw, bh = box.w * img_w, box.h * img_h
    cx, cy = box.xc * img_w, box.yc * img_h
    return (
        max(0, min(img_w, int(round(cx - 0.5 * bw)))),
        max(0, min(img_h, int(round(cy - 0.5 * bh)))),
        max(0, min(img_w, int(round(cx + 0.5 * bw)))),
        max(0, min(img_h, int(round(cy + 0.5 * bh)))),
    )


def _is_point(x: Any) -> bool:
    return (
        isinstance(x, (list, tuple, np.ndarray))
        and len(x) == 2
        and isinstance(x[0], (int, float, np.number))
        and isinstance(x[1], (int, float, np.number))
    )


def _is_polygon(x: Any) -> bool:
    return isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 4 and all(_is_point(pt) for pt in x)


def extract_polygons(raw: Any) -> list[list[list[float]]]:
    """Normalize any RapidOCR detection output shape into a flat list of 4+ point polygons."""
    if raw is None:
        return []
    if hasattr(raw, "boxes"):
        raw = raw.boxes
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if _is_polygon(raw):
        return [[[float(pt[0]), float(pt[1])] for pt in raw]]
    out: list[list[list[float]]] = []
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if item is None or isinstance(item, (str, bytes, int, float, np.number, bool)):
                continue
            out.extend(extract_polygons(item))
    return out


def _sanitize_yolo_box(b: YoloBox) -> YoloBox | None:
    x1 = max(0.0, min(1.0, b.xc - 0.5 * b.w))
    y1 = max(0.0, min(1.0, b.yc - 0.5 * b.h))
    x2 = max(0.0, min(1.0, b.xc + 0.5 * b.w))
    y2 = max(0.0, min(1.0, b.yc + 0.5 * b.h))
    w, h = x2 - x1, y2 - y1
    if w <= 1e-6 or h <= 1e-6:
        return None
    return YoloBox(b.class_id, 0.5 * (x1 + x2), 0.5 * (y1 + y2), w, h)


def polygon_to_yolo_box(
    polygon: Any, img_w: int, img_h: int, class_id: int = 0
) -> tuple[YoloBox, float, float] | None:
    xs = [float(pt[0]) for pt in polygon]
    ys = [float(pt[1]) for pt in polygon]
    x1, x2 = max(0.0, min(float(img_w), min(xs))), max(0.0, min(float(img_w), max(xs)))
    y1, y2 = max(0.0, min(float(img_h), min(ys))), max(0.0, min(float(img_h), max(ys)))
    pw, ph = x2 - x1, y2 - y1
    if pw <= 0.0 or ph <= 0.0:
        return None
    return (
        YoloBox(
            class_id=class_id,
            xc=min(1.0, max(0.0, (x1 + 0.5 * pw) / img_w)),
            yc=min(1.0, max(0.0, (y1 + 0.5 * ph) / img_h)),
            w=min(1.0, max(0.0, pw / img_w)),
            h=min(1.0, max(0.0, ph / img_h)),
        ),
        pw,
        ph,
    )


def prepare_coco_subset(
    raw_images_dir: str | Path,
    raw_labels_dir: str | Path,
    output_dir: str | Path,
    target_classes: list[str],
    max_images: int = 5000,
    seed: int = 42,
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    filter_boxes_to_subset: bool = False,
) -> dict[str, Any]:
    """Filter COCO images for assistive classes and split deterministically preserving `labels_obj/`."""
    raw_img_root, raw_lbl_root, out_root = Path(raw_images_dir), Path(raw_labels_dir), Path(output_dir)
    target_ids = set()
    for name in target_classes:
        key = name.strip().lower()
        if key not in COCO_NAME_TO_ID:
            raise ValueError(f"Unknown COCO class: {name!r}")
        target_ids.add(COCO_NAME_TO_ID[key])

    matched: list[tuple[Path, list[YoloBox]]] = []
    for img_path in list_images(raw_img_root):
        rel = img_path.relative_to(raw_img_root)
        lbl_path = (raw_lbl_root / rel).with_suffix(".txt")
        if not lbl_path.exists():
            lbl_path = raw_lbl_root / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        raw_boxes = [sb for b in parse_yolo_labels(lbl_path) if (sb := _sanitize_yolo_box(b)) is not None]
        if not any(b.class_id in target_ids for b in raw_boxes):
            continue
        kept = [b for b in raw_boxes if b.class_id in target_ids] if filter_boxes_to_subset else raw_boxes
        matched.append((img_path, kept))

    rng = random.Random(seed)
    rng.shuffle(matched)
    if max_images > 0:
        matched = matched[:max_images]

    r_tr, r_va, r_te = split_ratios
    if abs((r_tr + r_va + r_te) - 1.0) > 1e-4:
        raise ValueError(f"Split ratios must sum to 1.0, got {r_tr + r_va + r_te}")
    n = len(matched)
    n_tr = int(round(n * r_tr))
    n_va = min(int(round(n * r_va)), max(0, n - n_tr))
    split_slices = {
        "train": matched[:n_tr],
        "val": matched[n_tr : n_tr + n_va],
        "test": matched[n_tr + n_va :],
    }

    split_summary: dict[str, dict[str, int]] = {}
    used_stems: set[str] = set()
    for split_name, items in split_slices.items():
        (out_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_root / "labels_obj" / split_name).mkdir(parents=True, exist_ok=True)
        box_count = 0
        for img_path, boxes in items:
            stem = img_path.stem if img_path.stem not in used_stems else f"{img_path.parent.name}_{img_path.stem}"
            used_stems.add(stem)
            shutil.copy2(img_path, out_root / "images" / split_name / f"{stem}{img_path.suffix.lower()}")
            write_yolo_labels(out_root / "labels_obj" / split_name / f"{stem}.txt", boxes)
            box_count += len(boxes)
        split_summary[split_name] = {"images": len(items), "object_boxes": box_count}

    manifest = {
        "seed": seed,
        "total_selected_images": n,
        "splits": split_summary,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def generate_text_pseudolabels(
    dataset_dir: str | Path,
    min_box_width_px: float = 8.0,
    min_box_height_px: float = 6.0,
    min_box_area_px: float = 64.0,
    splits: tuple[str, ...] = ("train", "val", "test"),
    detector: Callable[[np.ndarray], tuple[Any, float]] | None = None,
) -> dict[str, Any]:
    """Run offline RapidOCR text detection once and write `labels_txt/` without touching `labels_obj/`."""
    root = Path(dataset_dir)
    if detector is None:
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR()

        def det_fn(im: np.ndarray) -> tuple[Any, Any]:
            return engine(im, use_det=True, use_cls=False, use_rec=False)
    else:
        det_fn = detector

    total_imgs = imgs_with_txt = total_obj = total_txt = 0
    per_split: dict[str, dict[str, int]] = {}

    for split in splits:
        img_dir = root / "images" / split
        obj_dir = root / "labels_obj" / split
        txt_dir = root / "labels_txt" / split
        if not img_dir.exists():
            continue
        txt_dir.mkdir(parents=True, exist_ok=True)

        s_imgs = s_with_txt = s_obj = s_txt = 0
        for img_path in list_images(img_dir):
            img = cv2.imread(str(img_path))
            if img is None:
                raise ValueError(f"Unreadable image: {img_path}")
            h, w = img.shape[:2]
            raw_det = det_fn(img)

            kept: list[YoloBox] = []
            for poly in extract_polygons(raw_det):
                conv = polygon_to_yolo_box(poly, w, h, class_id=0)
                if conv is None:
                    continue
                ybox, pw, ph = conv
                if pw >= min_box_width_px and ph >= min_box_height_px and (pw * ph) >= min_box_area_px:
                    kept.append(ybox)

            write_yolo_labels(txt_dir / f"{img_path.stem}.txt", kept)
            s_imgs += 1
            s_obj += len(parse_yolo_labels(obj_dir / f"{img_path.stem}.txt"))
            s_txt += len(kept)
            if kept:
                s_with_txt += 1

        per_split[split] = {
            "images": s_imgs,
            "images_with_text": s_with_txt,
            "object_boxes": s_obj,
            "text_boxes": s_txt,
        }
        total_imgs += s_imgs
        imgs_with_txt += s_with_txt
        total_obj += s_obj
        total_txt += s_txt

    summary = {
        "total_images": total_imgs,
        "images_with_text": imgs_with_txt,
        "total_object_boxes": total_obj,
        "total_text_boxes": total_txt,
        "object_to_text_ratio": round(total_obj / total_txt, 4) if total_txt > 0 else None,
        "per_split": per_split,
    }
    (root / "pseudo_label_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def save_audit_overlays(
    dataset_dir: str | Path,
    audit_output_dir: str | Path,
    split: str = "val",
    max_samples: int = 50,
) -> int:
    """Save side-by-side Green (COCO objects) + Red (text_region) verification overlays."""
    root, out_dir = Path(dataset_dir), Path(audit_output_dir) / split
    img_dir = root / "images" / split
    obj_dir = root / "labels_obj" / split
    txt_dir = root / "labels_txt" / split
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for img_path in list_images(img_dir)[:max_samples]:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        left = img.copy()
        for b in parse_yolo_labels(obj_dir / f"{img_path.stem}.txt"):
            x1, y1, x2, y2 = yolo_to_xyxy(b, w, h)
            cv2.rectangle(left, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(left, COCO_NAMES.get(b.class_id, str(b.class_id)), (x1, max(18, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)

        right = img.copy()
        for b in parse_yolo_labels(txt_dir / f"{img_path.stem}.txt"):
            x1, y1, x2, y2 = yolo_to_xyxy(b, w, h)
            cv2.rectangle(right, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(right, "text_region", (x1, max(18, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        cv2.imwrite(str(out_dir / f"{img_path.stem}_audit.jpg"), np.hstack([left, right]))
        written += 1
    return written


def check_dataset_sanity(
    dataset_dir: str | Path, splits: tuple[str, ...] = ("train", "val", "test")
) -> SanityReport:
    """Validate 1-to-1 stem alignment, image readability, and normalized [0, 1] box validity."""
    root = Path(dataset_dir)
    report = SanityReport()
    eps = 1e-4

    for split in splits:
        img_dir = root / "images" / split
        obj_dir = root / "labels_obj" / split
        txt_dir = root / "labels_txt" / split
        if not img_dir.exists():
            continue

        imgs = list_images(img_dir)
        img_stems = {p.stem for p in imgs}
        obj_stems = {p.stem for p in obj_dir.glob("*.txt")} if obj_dir.exists() else set()
        txt_stems = {p.stem for p in txt_dir.glob("*.txt")} if txt_dir.exists() else set()

        for miss in sorted(img_stems - obj_stems):
            report.errors.append(f"[{split}] Missing labels_obj: {miss}.txt")
        for miss in sorted(img_stems - txt_stems):
            report.errors.append(f"[{split}] Missing labels_txt: {miss}.txt")

        for img_path in imgs:
            img = cv2.imread(str(img_path))
            if img is None or img.ndim != 3:
                report.errors.append(f"[{split}] Corrupted image: {img_path}")
                continue
            report.total_images += 1
            for lbl_dir, max_cid, attr in (
                (obj_dir, 79, "total_obj_boxes"),
                (txt_dir, 0, "total_txt_boxes"),
            ):
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if not lbl_path.exists():
                    continue
                try:
                    boxes = parse_yolo_labels(lbl_path)
                except ValueError as exc:
                    report.errors.append(str(exc))
                    continue
                setattr(report, attr, getattr(report, attr) + len(boxes))
                for idx, b in enumerate(boxes):
                    if not (0 <= b.class_id <= max_cid) or not (0.0 <= b.xc <= 1.0 and 0.0 <= b.yc <= 1.0):
                        report.errors.append(f"{lbl_path} box {idx}: invalid class or center")
                    if not (0.0 < b.w <= 1.0 and 0.0 < b.h <= 1.0):
                        report.errors.append(f"{lbl_path} box {idx}: invalid size")
                    if (b.xc - 0.5 * b.w) < -eps or (b.xc + 0.5 * b.w) > 1.0 + eps:
                        report.errors.append(f"{lbl_path} box {idx}: exceeds horizontal [0, 1]")
                    if (b.yc - 0.5 * b.h) < -eps or (b.yc + 0.5 * b.h) > 1.0 + eps:
                        report.errors.append(f"{lbl_path} box {idx}: exceeds vertical [0, 1]")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare indoor COCO subset, pseudo-labels & audit.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--audit-split", type=str, default="val")
    parser.add_argument("--audit-max", type=int, default=50)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds = cfg["dataset"]
    splits = ds["splits"]
    manifest = prepare_coco_subset(
        raw_images_dir=ds["raw_coco_images"],
        raw_labels_dir=ds["raw_coco_labels"],
        output_dir=ds["output_dir"],
        target_classes=ds["indoor_assistive_classes"],
        max_images=int(ds["max_images"]),
        seed=int(cfg["seed"]),
        split_ratios=(float(splits["train"]), float(splits["val"]), float(splits["test"])),
        filter_boxes_to_subset=bool(ds.get("filter_boxes_to_subset", False)),
    )
    pl = ds["pseudo_labeling"]
    summary = generate_text_pseudolabels(
        dataset_dir=ds["output_dir"],
        min_box_width_px=float(pl["min_box_width_px"]),
        min_box_height_px=float(pl["min_box_height_px"]),
        min_box_area_px=float(pl["min_box_area_px"]),
    )
    written = save_audit_overlays(ds["output_dir"], ds["audit_dir"], args.audit_split, args.audit_max)
    sanity = check_dataset_sanity(ds["output_dir"])
    print(json.dumps({"manifest": manifest, "summary": summary, "audit_overlays": written, "sanity_valid": sanity.is_valid}, indent=2))
    if not sanity.is_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
