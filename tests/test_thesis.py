"""Unified test suite verifying data prep, metrics, unified training, assistive pipeline, OCR eval & ONNX."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from ultralytics.utils import ASSETS

from scripts.benchmark import evaluate_dataset, evaluate_ocr_end_to_end, run_unified_vs_baselines
from scripts.demo import run_demo
from src.data_prep import (
    YoloBox,
    check_dataset_sanity,
    extract_polygons,
    generate_text_pseudolabels,
    prepare_coco_subset,
    save_audit_overlays,
    write_yolo_labels,
)
from src.metrics import (
    compute_cer,
    compute_wer,
    evaluate_object_detections,
    evaluate_text_regions,
)
from src.model import PyTorchDetector, UnifiedDualHeadYOLO11n, export_onnx
from src.pipeline import (
    AssistivePipeline,
    CroppedRapidOCR,
    DetectionBox,
    GeometricAssociator,
    ONNXDetector,
    TextRegionBox,
    letterbox_image,
    unletterbox_boxes,
)
from src.trainer import train_text_only_baseline, train_unified


def _make_synthetic_dataset(root: Path, include_empty_text: bool = False) -> Path:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels_obj" / split).mkdir(parents=True)
        (root / "labels_txt" / split).mkdir(parents=True)
        for i in range(2):
            img = np.full((720, 1280, 3), 210, dtype=np.uint8)
            cv2.rectangle(img, (100, 140), (420, 620), (80, 120, 200), -1)
            if not (include_empty_text and split == "train" and i == 1):
                cv2.rectangle(img, (550, 160), (920, 260), (255, 255, 255), -1)
                cv2.putText(img, "EXIT 101", (580, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
                txt_b = [YoloBox(0, 0.574, 0.292, 0.289, 0.139)]
            else:
                txt_b = []
            stem = f"{split}_{i}"
            cv2.imwrite(str(root / "images" / split / f"{stem}.jpg"), img)
            write_yolo_labels(root / "labels_obj" / split / f"{stem}.txt", [YoloBox(0, 0.203, 0.528, 0.250, 0.667)])
            write_yolo_labels(root / "labels_txt" / split / f"{stem}.txt", txt_b)
    return root


def test_data_prep_pipeline_and_real_rapidocr(tmp_path: Path) -> None:
    raw_i, raw_l = tmp_path / "raw" / "images", tmp_path / "raw" / "labels"
    raw_i.mkdir(parents=True)
    raw_l.mkdir(parents=True)
    for stem, cid in (("in_1", 56), ("in_2", 0), ("in_3", 62), ("skip", 4)):
        img = np.full((480, 640, 3), 230, dtype=np.uint8)
        cv2.rectangle(img, (300, 120), (580, 220), (255, 255, 255), -1)
        cv2.putText(img, "ROOM 101", (320, 185), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
        cv2.imwrite(str(raw_i / f"{stem}.jpg"), img)
        write_yolo_labels(raw_l / f"{stem}.txt", [YoloBox(cid, 0.3, 0.5, 0.2, 0.3)])

    ds = tmp_path / "joint"
    manifest = prepare_coco_subset(raw_i, raw_l, ds, ["person", "chair", "tv"], max_images=10, split_ratios=(0.34, 0.33, 0.33))
    assert manifest["total_selected_images"] == 3

    obj_before = {p.name: p.read_bytes() for p in (ds / "labels_obj").rglob("*.txt")}
    summary = generate_text_pseudolabels(ds)
    assert summary["total_text_boxes"] >= 3
    assert {p.name: p.read_bytes() for p in (ds / "labels_obj").rglob("*.txt")} == obj_before
    assert save_audit_overlays(ds, tmp_path / "audit", split="train") == 1
    assert check_dataset_sanity(ds).is_valid is True

    # Verify extract_polygons handles all RapidOCR return variants (nested, tuple, rec-row, ndarray, object)
    poly = [[10.0, 20.0], [90.0, 20.0], [90.0, 50.0], [10.0, 50.0]]
    assert extract_polygons(([poly], [0.5])) == [poly]
    assert extract_polygons(([[poly]], [0.5])) == [poly]
    assert extract_polygons(([[poly, "ROOM", 0.9]], [0.5])) == [poly]
    assert extract_polygons(np.array([poly])) == [poly]
    assert extract_polygons(type("Out", (), {"boxes": np.array([poly])})()) == [poly]


def test_metrics_exact_math() -> None:
    gt_o = [[DetectionBox((0, 0, 10, 10), 1.0, 0, "person")]]
    pr_o = [[DetectionBox((0, 0, 8, 8), 0.9, 0, "person")]]
    om = evaluate_object_detections(gt_o, pr_o, conf_thres=0.25)
    assert om["obj_map50"] == pytest.approx(1.0)
    assert om["obj_map50_95"] == pytest.approx(0.3)

    gt_t = [[TextRegionBox((10, 10, 110, 60), 1.0), TextRegionBox((200, 10, 280, 60), 1.0)]]
    pr_t = [[TextRegionBox((10, 10, 110, 60), 0.9)]]
    tm = evaluate_text_regions(gt_t, pr_t, [1_000_000.0])
    assert tm["txt_small_recall"] == pytest.approx(0.5)
    assert compute_cer(["ROOM 101"], ["ROON 101"]) == pytest.approx(1.0 / 8.0)
    assert compute_wer(["EXIT DOOR"], ["EXIT"]) == pytest.approx(0.5)


def test_dual_head_architecture_frozen_preservation_and_staged_training(tmp_path: Path) -> None:
    model = UnifiedDualHeadYOLO11n("yolo11n.pt", freeze_base=True).eval()
    audit = model.parameter_audit()
    assert audit["frozen"] == audit["backbone_neck"] + audit["head_a"] + 16
    assert audit["trainable"] == audit["head_b"] - 16
    with torch.no_grad():
        oo, to = model(torch.randn(2, 3, 640, 640))
    assert tuple(oo[0].shape) == (2, 84, 8400)
    assert tuple(to[0].shape) == (2, 5, 8400)

    # Check bit-exact Head A preservation across unified_frozen
    ds = _make_synthetic_dataset(tmp_path / "ds", include_empty_text=True)
    probe = torch.randn(1, 3, 640, 640)
    ckpt_frozen = tmp_path / "ckpt_frozen"
    train_unified(ds, mode="unified_frozen", epochs=1, batch_size=2, checkpoint_dir=ckpt_frozen, device_str="cpu", run_val=False, max_steps=1)

    reloaded = UnifiedDualHeadYOLO11n("yolo11n.pt").eval()
    reloaded.load_state_dict(torch.load(ckpt_frozen / "last.pt", map_location="cpu", weights_only=False)["model_state"])
    with torch.no_grad():
        assert torch.equal(model(probe)[0][0], reloaded(probe)[0][0])

    # Check unified_staged Stage 1 -> Stage 2 + full val metrics + RAM cache + checkpoint resume
    ckpt_staged = tmp_path / "ckpt_staged"
    s1 = train_unified(ds, mode="unified_staged", stage1_epochs=1, stage2_epochs=0, warmup_epochs=1, batch_size=2, checkpoint_dir=ckpt_staged, device_str="cpu", run_val=True, baseline_obj_map50=0.80, max_steps=1, max_val_batches=1, cache_in_ram=True)
    assert len(s1["history"]) == 1 and s1["history"][0]["loss_obj"] == 0.0
    for key in ("obj_map50", "txt_map50", "txt_precision", "txt_recall", "txt_f1"):
        assert key in s1["history"][0]

    s2 = train_unified(ds, mode="unified_staged", stage1_epochs=1, stage2_epochs=1, warmup_epochs=1, batch_size=2, checkpoint_dir=ckpt_staged, resume_from=ckpt_staged / "last.pt", device_str="cpu", run_val=True, baseline_obj_map50=0.80, max_steps=1, max_val_batches=1, cache_in_ram=True)
    assert len(s2["history"]) == 2 and s2["history"][1]["stage"] == 2 and s2["history"][1]["loss_obj"] > 0.0


def test_assistive_pipeline_onnx_parity_eval_and_edge_isolation(tmp_path: Path) -> None:
    raw = np.full((720, 1280, 3), 220, dtype=np.uint8)
    _, sc, (pw, ph) = letterbox_image(raw, 640)
    assert unletterbox_boxes(np.array([[100.0, 215.0, 250.0, 365.0]]), sc, pw, ph, 720, 1280)[0] == pytest.approx([200.0, 150.0, 500.0, 450.0], abs=1.0)

    cv2.rectangle(raw, (160, 180), (420, 270), (255, 255, 255), -1)
    cv2.putText(raw, "ROOM 101", (175, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)

    class _StubDet:
        runtime_name = "stub"

        def detect(self, img: np.ndarray):
            return [DetectionBox((100, 120, 450, 620), 0.9, 56, "chair")], [TextRegionBox((160, 180, 420, 270), 0.9)]

    res = AssistivePipeline(_StubDet(), GeometricAssociator(), CroppedRapidOCR()).process_frame(raw)
    assert res.associations[0].zone == "Left"
    assert res.associations[0].linked_texts[0].text is not None and "101" in res.associations[0].linked_texts[0].text

    blank = np.full((60, 160, 3), 220, dtype=np.uint8)
    assert CroppedRapidOCR(min_laplacian_var=20.0).recognize_crop(blank) is None

    # End-to-end OCR CER/WER benchmark against Baseline_YOLO_plus_FullOCR
    ocr_dir = tmp_path / "ocr_eval"
    ocr_dir.mkdir()
    cv2.imwrite(str(ocr_dir / "hall.jpg"), raw)
    gt_json = ocr_dir / "ground_truth_ocr.json"
    gt_json.write_text(json.dumps([{"image": "hall.jpg", "regions": [{"xyxy": [160, 180, 420, 270], "text": "ROOM 101"}]}]), encoding="utf-8")
    ocr_rep = evaluate_ocr_end_to_end(gt_json, detector_override=_StubDet(), exp_id="StubUnified", warmup=0)
    assert ocr_rep["systems"]["StubUnified"]["matched_regions"] == 1
    assert ocr_rep["systems"]["StubUnified"]["ocr_cer"] <= 0.25
    assert "Baseline_YOLO_plus_FullOCR" in ocr_rep["systems"]

    proc = subprocess.run(
        [sys.executable, "-c", "import sys; import src.pipeline; assert 'torch' not in sys.modules and 'ultralytics' not in sys.modules"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr

    bus_path = Path(ASSETS) / "bus.jpg"
    bus_img = cv2.imread(str(bus_path))
    onnx_p = tmp_path / "dual.onnx"
    exp = export_onnx("yolo11n.pt", onnx_path=onnx_p, probe_image=bus_img, check_parity=True)
    assert exp["parity"]["obj_box_iou_agreement"] >= 0.98

    pt_objs, _ = PyTorchDetector("yolo11n.pt", device="cpu").detect(bus_img)
    ort_objs, _ = ONNXDetector(onnx_p).detect(bus_img)
    assert {o.class_name for o in pt_objs} == {o.class_name for o in ort_objs}

    demo_out = run_demo(bus_path, output_dir=tmp_path / "demo_out", runtime="onnx", onnx_path=onnx_p)
    assert len(demo_out) == 1 and (tmp_path / "demo_out" / "bus_out.jpg").exists()

    ds = _make_synthetic_dataset(tmp_path / "ds_eval")
    ev_uni = evaluate_dataset(ds, split="test", model_type="unified", runtime="onnx", onnx_path=onnx_p, stress=True)
    assert set(ev_uni["stress"].keys()) == {"clean", "motion_blur", "low_light"}
    ev_base = evaluate_dataset(ds, split="test", model_type="baseline_objects", weights="yolo11n.pt")
    assert "obj_map50" in ev_base["obj"] and ev_base["txt"] == {}

    txt_pt = train_text_only_baseline(ds, weights="yolo11n.pt", epochs=1, batch_size=2, imgsz=320, output_dir=tmp_path / "txt_only_ckpt", device_str="cpu", workers=0)
    assert txt_pt.exists()
    ev_txt = evaluate_dataset(ds, split="test", model_type="text_only", checkpoint=txt_pt)
    assert "txt_map50" in ev_txt["txt"] and ev_txt["obj"] == {}

    comp = run_unified_vs_baselines(onnx_path=onnx_p, image_source=bus_path, warmup=1, num_frames=1)
    assert "Baseline_YOLO_plus_FullOCR" in comp["models"] and "Unified_ONNX_With_CropOCR" in comp["models"]
