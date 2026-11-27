"""Verify 1-to-1 image/label alignment, normalized [0, 1] box validity, and image integrity."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from src.data_prep.yolo_io import list_images, load_yaml_config, parse_yolo_label_file


@dataclass
class SanityReport:
    """Structured result of joint dataset integrity verification."""

    total_images: int = 0
    total_obj_boxes: int = 0
    total_txt_boxes: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0 and self.total_images > 0


def _validate_boxes_file(
    label_path: Path, max_class_id: int, errors: list[str]
) -> int:
    """Validate class IDs and [0, 1] coordinates in one YOLO `.txt` file."""
    try:
        boxes = parse_yolo_label_file(label_path)
    except ValueError as exc:
        errors.append(str(exc))
        return 0

    eps = 1e-4
    for idx, box in enumerate(boxes):
        if not 0 <= box.class_id <= max_class_id:
            errors.append(
                f"{label_path} box {idx}: class_id {box.class_id} outside [0, {max_class_id}]"
            )
        if not (0.0 <= box.xc <= 1.0 and 0.0 <= box.yc <= 1.0):
            errors.append(f"{label_path} box {idx}: center ({box.xc}, {box.yc}) outside [0, 1]")
        if not (0.0 < box.w <= 1.0 and 0.0 < box.h <= 1.0):
            errors.append(f"{label_path} box {idx}: size ({box.w}, {box.h}) invalid")
        x1, y1 = box.xc - 0.5 * box.w, box.yc - 0.5 * box.h
        x2, y2 = box.xc + 0.5 * box.w, box.yc + 0.5 * box.h
        if x1 < -eps or y1 < -eps or x2 > 1.0 + eps or y2 > 1.0 + eps:
            errors.append(f"{label_path} box {idx}: box edges exceed [0, 1]")
    return len(boxes)


def check_dataset_sanity(
    dataset_dir: str | Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> SanityReport:
    """Validate alignment, image decoding, and coordinates across all present splits."""
    root = Path(dataset_dir)
    report = SanityReport()
    found_any_split = False

    for split_name in splits:
        img_dir = root / "images" / split_name
        obj_dir = root / "labels_obj" / split_name
        txt_dir = root / "labels_txt" / split_name
        if not img_dir.exists():
            continue
        found_any_split = True

        images = list_images(img_dir)
        img_stems = {p.stem for p in images}
        obj_stems = {p.stem for p in obj_dir.glob("*.txt")} if obj_dir.exists() else set()
        txt_stems = {p.stem for p in txt_dir.glob("*.txt")} if txt_dir.exists() else set()

        for missing in sorted(img_stems - obj_stems):
            report.errors.append(f"[{split_name}] Missing labels_obj file for stem: {missing}")
        for missing in sorted(img_stems - txt_stems):
            report.errors.append(f"[{split_name}] Missing labels_txt file for stem: {missing}")
        for extra in sorted(obj_stems - img_stems):
            report.errors.append(f"[{split_name}] Orphan labels_obj file: {extra}.txt")
        for extra in sorted(txt_stems - img_stems):
            report.errors.append(f"[{split_name}] Orphan labels_txt file: {extra}.txt")

        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None or img.ndim != 3 or img.shape[0] <= 0 or img.shape[1] <= 0:
                report.errors.append(f"[{split_name}] Corrupted/unreadable image: {img_path}")
                continue
            report.total_images += 1
            obj_lbl = obj_dir / f"{img_path.stem}.txt"
            txt_lbl = txt_dir / f"{img_path.stem}.txt"
            if obj_lbl.exists():
                report.total_obj_boxes += _validate_boxes_file(obj_lbl, 79, report.errors)
            if txt_lbl.exists():
                report.total_txt_boxes += _validate_boxes_file(txt_lbl, 0, report.errors)

    if not found_any_split:
        report.errors.append(f"No split image directories found under {root / 'images'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify joint dataset alignment and coordinate sanity.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--dataset-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    ds_dir = args.dataset_dir or Path(cfg["paths"]["output_dir"])
    report = check_dataset_sanity(ds_dir)
    print(
        f"Sanity Report: valid={report.is_valid} | images={report.total_images} | "
        f"obj_boxes={report.total_obj_boxes} | txt_boxes={report.total_txt_boxes} | "
        f"errors={len(report.errors)}"
    )
    for err in report.errors[:20]:
        print(f"  ERROR: {err}")
    if not report.is_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
