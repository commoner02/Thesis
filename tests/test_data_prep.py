"""End-to-end Phase 1 data pipeline tests using 5 synthetic indoor/text images."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.data_prep.audit_viewer import generate_audit_overlays_and_export
from src.data_prep.dataset_sanity import check_dataset_sanity
from src.data_prep.generate_text_pseudolabels import generate_text_pseudolabels
from src.data_prep.prepare_coco_subset import prepare_coco_subset
from src.data_prep.yolo_io import YoloBox, write_yolo_label_file


def _make_synthetic_scene(text_label: str, rect_color: tuple[int, int, int]) -> np.ndarray:
    """Create a 640x480 synthetic room frame with an object rectangle and clear sign text."""
    img = np.full((480, 640, 3), 230, dtype=np.uint8)
    # Simulated object (e.g., door / monitor / sign board)
    cv2.rectangle(img, (60, 140), (260, 420), rect_color, -1)
    cv2.rectangle(img, (60, 140), (260, 420), (30, 30, 30), 3)

    # High-contrast white plaque with dark printed sign text for real RapidOCR detection
    cv2.rectangle(img, (300, 120), (600, 220), (255, 255, 255), -1)
    cv2.rectangle(img, (300, 120), (600, 220), (0, 0, 0), 2)
    cv2.putText(
        img,
        text_label,
        (320, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (10, 10, 10),
        3,
        cv2.LINE_AA,
    )
    return img


def test_full_phase1_pipeline_on_synthetic_images(tmp_path: Path) -> None:
    raw_img_dir = tmp_path / "raw" / "images" / "train2017"
    raw_lbl_dir = tmp_path / "raw" / "labels" / "train2017"
    raw_img_dir.mkdir(parents=True)
    raw_lbl_dir.mkdir(parents=True)

    # 5 indoor assistive images + 1 non-subset image ('airplane', id=4) to test filtering
    specs = [
        ("indoor_01", "ROOM 101", (160, 110, 70), [YoloBox(56, 0.25, 0.58, 0.31, 0.58)]),   # chair
        ("indoor_02", "EXIT", (90, 140, 200), [YoloBox(11, 0.70, 0.35, 0.45, 0.20)]),       # stop sign
        ("indoor_03", "OFFICE", (120, 160, 120), [YoloBox(62, 0.25, 0.58, 0.31, 0.58)]),    # tv
        ("indoor_04", "LIBRARY", (180, 130, 90), [YoloBox(73, 0.25, 0.58, 0.31, 0.58)]),    # book
        ("indoor_05", "WARNING", (100, 100, 180), [YoloBox(0, 0.25, 0.58, 0.31, 0.58)]),    # person
        ("outdoor_skip", "SKY", (200, 200, 200), [YoloBox(4, 0.50, 0.50, 0.40, 0.40)]),     # airplane (excluded)
    ]
    for stem, text, color, boxes in specs:
        img = _make_synthetic_scene(text, color)
        cv2.imwrite(str(raw_img_dir / f"{stem}.jpg"), img)
        write_yolo_label_file(raw_lbl_dir / f"{stem}.txt", boxes)

    joint_dir = tmp_path / "joint_dataset"
    manifest = prepare_coco_subset(
        raw_images_dir=tmp_path / "raw" / "images",
        raw_labels_dir=tmp_path / "raw" / "labels",
        output_dir=joint_dir,
        target_classes=["person", "chair", "stop sign", "tv", "book"],
        max_images=50,
        seed=42,
        split_ratios=(0.60, 0.20, 0.20),
    )
    assert manifest["total_selected_images"] == 5
    assert manifest["splits"]["train"]["images"] == 3
    assert manifest["splits"]["val"]["images"] == 1
    assert manifest["splits"]["test"]["images"] == 1

    # Snapshot original labels_obj bytes before pseudo-labeling
    obj_snapshot = {
        p.relative_to(joint_dir): p.read_bytes()
        for p in sorted((joint_dir / "labels_obj").rglob("*.txt"))
    }
    assert len(obj_snapshot) == 5

    # Run REAL pre-trained RapidOCR detector offline
    summary = generate_text_pseudolabels(
        dataset_dir=joint_dir,
        min_box_width_px=8.0,
        min_box_height_px=6.0,
        min_box_area_px=64.0,
    )
    assert summary["total_images"] == 5
    assert summary["total_object_boxes"] == 5
    assert summary["images_with_text"] >= 4
    assert summary["total_text_boxes"] >= 4
    assert summary["object_to_text_ratio"] is not None
    assert (joint_dir / "pseudo_label_summary.json").exists()

    # Verify labels_obj was completely untouched
    obj_after = {
        p.relative_to(joint_dir): p.read_bytes()
        for p in sorted((joint_dir / "labels_obj").rglob("*.txt"))
    }
    assert obj_after == obj_snapshot

    # Verify audit viewer & LabelImg/CVAT export
    audit_dir = tmp_path / "audit"
    audit_res = generate_audit_overlays_and_export(
        dataset_dir=joint_dir,
        audit_output_dir=audit_dir,
        split="train",
        max_samples=10,
    )
    assert audit_res["overlays_written"] == 3
    overlay_files = list((audit_dir / "overlays" / "train").glob("*_audit.jpg"))
    assert len(overlay_files) == 3
    overlay_img = cv2.imread(str(overlay_files[0]))
    assert overlay_img is not None
    assert overlay_img.shape == (480 + 32, 640 * 2, 3)

    export_root = audit_dir / "labelimg_cvat_export" / "train"
    assert (export_root / "labels" / "classes.txt").read_text(encoding="utf-8").strip() == "text_region"
    assert (export_root / "obj.names").exists()
    assert (export_root / "obj.data").exists()
    assert len((export_root / "train.txt").read_text(encoding="utf-8").splitlines()) == 3

    # Verify sanity check passes on clean dataset
    sanity = check_dataset_sanity(joint_dir)
    assert sanity.is_valid is True
    assert sanity.total_images == 5
    assert sanity.total_obj_boxes == 5
    assert sanity.total_txt_boxes == summary["total_text_boxes"]
    assert sanity.errors == []

    # Verify sanity check catches out-of-range boxes
    bad_txt = next((joint_dir / "labels_txt" / "train").glob("*.txt"))
    bad_txt.write_text("0 1.25 0.50 0.20 0.10\n", encoding="utf-8")
    bad_report = check_dataset_sanity(joint_dir)
    assert bad_report.is_valid is False
    assert any("outside [0, 1]" in err for err in bad_report.errors)
