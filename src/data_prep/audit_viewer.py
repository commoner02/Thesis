"""Side-by-side COCO object + text_region audit visualizer and LabelImg/CVAT exporter."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

from src.data_prep.yolo_io import (
    COCO_NAMES,
    list_images,
    load_yaml_config,
    parse_yolo_label_file,
    yolo_to_xyxy,
)

COLOR_OBJECT_GREEN = (0, 200, 0)
COLOR_TEXT_RED = (0, 0, 255)


def _draw_labeled_boxes(
    img_bgr: np.ndarray,
    boxes: list[tuple[tuple[int, int, int, int], str]],
    color: tuple[int, int, int],
    header: str,
) -> np.ndarray:
    """Draw bounding boxes and a top header banner on a copy of `img_bgr`."""
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    for (x1, y1, x2, y2), label in boxes:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    banner = np.full((32, w, 3), 25, dtype=np.uint8)
    cv2.putText(banner, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return np.vstack([banner, canvas])


def generate_audit_overlays_and_export(
    dataset_dir: str | Path,
    audit_output_dir: str | Path,
    split: str = "val",
    max_samples: int = 50,
    export_labelimg_cvat: bool = True,
) -> dict[str, int | str]:
    """Create side-by-side green/red audit overlays and optional LabelImg/CVAT workspace."""
    root = Path(dataset_dir)
    out_root = Path(audit_output_dir)

    img_dir = root / "images" / split
    if not img_dir.exists() and list_images(root):
        # Support standalone custom folder of 1280x720 corridor frames
        img_dir = root
        obj_dir = root / "labels_obj"
        txt_dir = root / "labels_txt"
    else:
        obj_dir = root / "labels_obj" / split
        txt_dir = root / "labels_txt" / split

    images = list_images(img_dir)[:max_samples]
    overlays_dir = out_root / "overlays" / split
    overlays_dir.mkdir(parents=True, exist_ok=True)

    export_root = out_root / "labelimg_cvat_export" / split
    export_img_dir = export_root / "images"
    export_lbl_dir = export_root / "labels"
    if export_labelimg_cvat:
        export_img_dir.mkdir(parents=True, exist_ok=True)
        export_lbl_dir.mkdir(parents=True, exist_ok=True)

    exported_image_refs: list[str] = []
    overlays_written = 0

    for img_path in images:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_h, img_w = img_bgr.shape[:2]

        obj_boxes_raw = parse_yolo_label_file(obj_dir / f"{img_path.stem}.txt")
        txt_boxes_raw = parse_yolo_label_file(txt_dir / f"{img_path.stem}.txt")

        obj_draw = [
            (yolo_to_xyxy(b, img_w, img_h), COCO_NAMES.get(b.class_id, str(b.class_id)))
            for b in obj_boxes_raw
        ]
        txt_draw = [(yolo_to_xyxy(b, img_w, img_h), "text_region") for b in txt_boxes_raw]

        left_panel = _draw_labeled_boxes(
            img_bgr, obj_draw, COLOR_OBJECT_GREEN, f"COCO Objects ({len(obj_draw)})"
        )
        right_panel = _draw_labeled_boxes(
            img_bgr, txt_draw, COLOR_TEXT_RED, f"text_region ({len(txt_draw)})"
        )
        side_by_side = np.hstack([left_panel, right_panel])
        cv2.imwrite(str(overlays_dir / f"{img_path.stem}_audit.jpg"), side_by_side)
        overlays_written += 1

        if export_labelimg_cvat:
            dst_img = export_img_dir / img_path.name
            dst_lbl = export_lbl_dir / f"{img_path.stem}.txt"
            shutil.copy2(img_path, dst_img)
            src_txt = txt_dir / f"{img_path.stem}.txt"
            if src_txt.exists():
                shutil.copy2(src_txt, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")
            exported_image_refs.append(f"images/{img_path.name}")

    if export_labelimg_cvat:
        # LabelImg YOLO classes file + CVAT YOLO 1.1 metadata files
        (export_lbl_dir / "classes.txt").write_text("text_region\n", encoding="utf-8")
        (export_root / "obj.names").write_text("text_region\n", encoding="utf-8")
        (export_root / "train.txt").write_text(
            "\n".join(exported_image_refs) + ("\n" if exported_image_refs else ""),
            encoding="utf-8",
        )
        (export_root / "obj.data").write_text(
            "classes = 1\ntrain = train.txt\nnames = obj.names\nbackup = backup/\n",
            encoding="utf-8",
        )

    return {
        "split": split,
        "overlays_written": overlays_written,
        "overlays_dir": str(overlays_dir),
        "export_dir": str(export_root) if export_labelimg_cvat else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate side-by-side audit overlays & LabelImg/CVAT export.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--max-samples", type=int, default=50)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    ds_dir = args.dataset_dir or Path(cfg["paths"]["output_dir"])
    result = generate_audit_overlays_and_export(
        dataset_dir=ds_dir,
        audit_output_dir=cfg["paths"]["audit_dir"],
        split=args.split,
        max_samples=args.max_samples,
    )
    print(result)


if __name__ == "__main__":
    main()
