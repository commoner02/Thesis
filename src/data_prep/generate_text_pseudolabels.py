"""Generate offline RapidOCR text-region pseudo-labels (`labels_txt/`) leaving `labels_obj/` intact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.data_prep.yolo_io import (
    YoloBox,
    list_images,
    load_yaml_config,
    parse_yolo_label_file,
    polygon_to_yolo_box,
    write_yolo_label_file,
)

TextDetectorFn = Callable[[np.ndarray], tuple[Any, float]]


class _RapidOCRDetectorWrapper:
    """Lazy-loaded offline RapidOCR text_det wrapper matching `rapidocr_onnxruntime` 1.4.x."""

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    def __call__(self, img_bgr: np.ndarray) -> tuple[Any, float]:
        return self._engine.text_det(img_bgr)


def generate_text_pseudolabels(
    dataset_dir: str | Path,
    min_box_width_px: float = 8.0,
    min_box_height_px: float = 6.0,
    min_box_area_px: float = 64.0,
    splits: tuple[str, ...] = ("train", "val", "test"),
    detector: TextDetectorFn | None = None,
) -> dict[str, Any]:
    """Run offline text detection once and write normalized `text_region` labels to `labels_txt/`."""
    root = Path(dataset_dir)
    det_fn = detector if detector is not None else _RapidOCRDetectorWrapper()

    total_images = 0
    images_with_text = 0
    total_object_boxes = 0
    total_text_boxes = 0
    per_split: dict[str, dict[str, int]] = {}

    for split_name in splits:
        img_dir = root / "images" / split_name
        obj_dir = root / "labels_obj" / split_name
        txt_dir = root / "labels_txt" / split_name
        if not img_dir.exists():
            continue
        txt_dir.mkdir(parents=True, exist_ok=True)

        split_images = 0
        split_with_text = 0
        split_obj_boxes = 0
        split_txt_boxes = 0

        for img_path in list_images(img_dir):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                raise ValueError(f"Unreadable image during pseudo-labeling: {img_path}")
            img_h, img_w = img_bgr.shape[:2]

            dt_boxes, _ = det_fn(img_bgr)
            filtered_boxes: list[YoloBox] = []
            if dt_boxes is not None:
                for polygon in dt_boxes:
                    converted = polygon_to_yolo_box(polygon, img_w, img_h, class_id=0)
                    if converted is None:
                        continue
                    yolo_box, pw, ph = converted
                    if pw < min_box_width_px or ph < min_box_height_px or (pw * ph) < min_box_area_px:
                        continue
                    filtered_boxes.append(yolo_box)

            write_yolo_label_file(txt_dir / f"{img_path.stem}.txt", filtered_boxes)

            obj_count = len(parse_yolo_label_file(obj_dir / f"{img_path.stem}.txt"))
            split_images += 1
            split_obj_boxes += obj_count
            split_txt_boxes += len(filtered_boxes)
            if filtered_boxes:
                split_with_text += 1

        per_split[split_name] = {
            "images": split_images,
            "images_with_text": split_with_text,
            "object_boxes": split_obj_boxes,
            "text_boxes": split_txt_boxes,
        }
        total_images += split_images
        images_with_text += split_with_text
        total_object_boxes += split_obj_boxes
        total_text_boxes += split_txt_boxes

    obj_to_txt_ratio = (
        round(total_object_boxes / total_text_boxes, 4) if total_text_boxes > 0 else None
    )
    summary = {
        "dataset_dir": str(root),
        "total_images": total_images,
        "images_with_text": images_with_text,
        "total_object_boxes": total_object_boxes,
        "total_text_boxes": total_text_boxes,
        "object_to_text_ratio": obj_to_txt_ratio,
        "filters": {
            "min_box_width_px": min_box_width_px,
            "min_box_height_px": min_box_height_px,
            "min_box_area_px": min_box_area_px,
        },
        "per_split": per_split,
    }
    (root / "pseudo_label_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RapidOCR text_region pseudo-labels.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    pl_cfg = cfg["pseudo_labeling"]
    summary = generate_text_pseudolabels(
        dataset_dir=cfg["paths"]["output_dir"],
        min_box_width_px=float(pl_cfg["min_box_width_px"]),
        min_box_height_px=float(pl_cfg["min_box_height_px"]),
        min_box_area_px=float(pl_cfg["min_box_area_px"]),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
