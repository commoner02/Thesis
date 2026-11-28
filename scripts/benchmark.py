"""Evaluate object/text accuracy, compare Unified vs. Baselines speed/RAM/FLOPs, and measure OCR CER/WER."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.data_prep import COCO_NAMES, extract_polygons, list_images, load_config, parse_yolo_labels, yolo_to_xyxy
from src.metrics import (
    append_ledger_row,
    box_iou_matrix,
    compute_cer,
    compute_wer,
    count_torch_params_and_gflops,
    evaluate_object_detections,
    evaluate_stress_conditions,
    evaluate_text_regions,
    profile_callable,
)
from src.model import PyTorchDetector
from src.pipeline import (
    AssistivePipeline,
    CroppedRapidOCR,
    DetectionBox,
    GeometricAssociator,
    ONNXDetector,
    TextRegionBox,
    crop_with_padding,
    decode_head_numpy,
    letterbox_image,
    unletterbox_boxes,
)


class _SingleHeadYOLODetector:
    """Adapter running a standalone single-task YOLO11n model under the unified detector contract."""

    def __init__(
        self,
        weights_or_ckpt: str | Path,
        kind: Literal["objects", "text"],
        imgsz: int = 640,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        device: str = "cpu",
    ) -> None:
        from ultralytics import YOLO

        self.kind = kind
        self.imgsz = int(imgsz)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
        self.model = YOLO(str(weights_or_ckpt)).model.to(self.device).eval()
        self.runtime_name = f"pytorch_{self.device.type}"

    @torch.no_grad()
    def detect(self, frame_bgr: np.ndarray) -> tuple[list[DetectionBox], list[TextRegionBox]]:
        oh, ow = frame_bgr.shape[:2]
        lb, sc, (pw, ph) = letterbox_image(frame_bgr, new_shape=self.imgsz)
        t = torch.from_numpy(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        xyxy, conf, cls_ids = decode_head_numpy(self.model(t)[0].cpu().numpy(), self.conf_thres, self.iou_thres)[0]
        raw = unletterbox_boxes(xyxy, sc, pw, ph, oh, ow)
        if self.kind == "objects":
            return [DetectionBox(tuple(float(v) for v in raw[i]), float(conf[i]), int(cls_ids[i]), COCO_NAMES.get(int(cls_ids[i]), str(int(cls_ids[i])))) for i in range(len(raw))], []
        return [], [TextRegionBox(tuple(float(v) for v in raw[i]), float(conf[i])) for i in range(len(raw))]


def _build_detector(
    model_type: Literal["unified", "baseline_objects", "text_only"],
    runtime: str,
    weights: str | Path,
    checkpoint: Path | None,
    onnx_path: Path | None,
    imgsz: int,
    conf_obj: float,
    conf_txt: float,
    iou_thres: float = 0.45,
    device: str = "cpu",
) -> Any:
    if model_type == "baseline_objects":
        return _SingleHeadYOLODetector(weights, "objects", imgsz, conf_obj, iou_thres, device)
    if model_type == "text_only":
        return _SingleHeadYOLODetector(checkpoint or weights, "text", imgsz, conf_txt, iou_thres, device)
    if runtime == "onnx":
        if onnx_path is None:
            raise ValueError("--onnx-path is required when --runtime onnx")
        return ONNXDetector(onnx_path, imgsz, conf_obj, conf_txt, iou_thres)
    return PyTorchDetector(weights, checkpoint, imgsz, conf_obj, conf_txt, iou_thres, device)


def run_unified_vs_baselines(
    onnx_path: Path | None = None,
    weights: str = "yolo11n.pt",
    checkpoint: Path | None = None,
    config_path: Path = Path("config.yaml"),
    image_source: Path | None = None,
    warmup: int = 5,
    num_frames: int = 15,
) -> dict[str, Any]:
    """Compare standalone baselines vs. Unified Model (PyTorch & ONNX) fairly on CPU."""
    from rapidocr_onnxruntime import RapidOCR
    from ultralytics import YOLO

    cfg = load_config(config_path)
    p_cfg, a_cfg, o_cfg = cfg["pipeline"], cfg["pipeline"]["association"], cfg["pipeline"]["ocr"]
    imgsz = int(p_cfg["detector_imgsz"])

    if image_source is not None and image_source.exists():
        raw_frames = [cv2.imread(str(p)) for p in ([image_source] if image_source.is_file() else list_images(image_source))]
        frames = [f for f in raw_frames if f is not None]
    else:
        synth = np.full((720, 1280, 3), 210, dtype=np.uint8)
        cv2.rectangle(synth, (100, 140), (400, 620), (80, 120, 200), -1)
        cv2.putText(synth, "EXIT 101", (565, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 3)
        frames = [synth]

    std_frames = [cv2.resize(f, (1280, 720)) if (f.shape[1], f.shape[0]) != (1280, 720) else f for f in frames]
    bench_inputs = [(i, std_frames[i % len(std_frames)]) for i in range(max(1, num_frames))]

    ocr_engine = RapidOCR()
    cropped_ocr = CroppedRapidOCR(
        min_crop_width_px=int(o_cfg["min_crop_width_px"]),
        min_crop_height_px=int(o_cfg["min_crop_height_px"]),
        min_laplacian_var=float(o_cfg["min_laplacian_var"]),
        use_cls=bool(o_cfg.get("use_cls", False)),
        ocr_callable=ocr_engine,
    )
    associator = GeometricAssociator(
        iota_containment_thres=float(a_cfg["iota_containment_thres"]),
        max_center_dist_norm=float(a_cfg["max_center_dist_norm"]),
    )

    ref_boxes: list[list[TextRegionBox]] = []
    for f in std_frames:
        raw_det = ocr_engine(f, use_det=True, use_cls=False, use_rec=False)
        bs = [TextRegionBox((min(p[0] for p in poly), min(p[1] for p in poly), max(p[0] for p in poly), max(p[1] for p in poly)), 0.9) for poly in extract_polygons(raw_det)]
        ref_boxes.append(bs[: int(a_cfg["top_k_ocr"])])

    yolo_obj = YOLO(weights).model.cpu().eval()
    obj_p, obj_g = count_torch_params_and_gflops(yolo_obj, imgsz=imgsz)

    yolo_txt = copy.deepcopy(yolo_obj)
    yolo_txt.model[-1].nc = 1
    yolo_txt.model[-1].no = 1 + yolo_txt.model[-1].reg_max * 4
    for br in yolo_txt.model[-1].cv3:
        br[-1] = nn.Conv2d(br[-1].in_channels, 1, kernel_size=1)
    txt_p, txt_g = count_torch_params_and_gflops(yolo_txt, imgsz=imgsz)

    @torch.no_grad()
    def _run_yolo(m: nn.Module, frame: np.ndarray, conf: float) -> Any:
        lb, _, _ = letterbox_image(frame, imgsz)
        t = torch.from_numpy(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return decode_head_numpy(m(t)[0].numpy(), conf, float(p_cfg["iou_thres"]))

    def _crop_ocr(frame: np.ndarray, boxes: list[TextRegionBox]) -> None:
        for tb in boxes:
            c, _ = crop_with_padding(frame, tb.xyxy, pad_ratio=float(o_cfg["crop_padding_ratio"]))
            cropped_ocr.recognize_crop(c)

    pt_unified = PyTorchDetector(weights, checkpoint, imgsz, float(p_cfg["conf_thres_obj"]), float(p_cfg["conf_thres_txt"]), float(p_cfg["iou_thres"]), "cpu")
    uni_p, uni_g = count_torch_params_and_gflops(copy.deepcopy(pt_unified.model).eval(), imgsz=imgsz)

    runners: list[tuple[str, float, float, Any]] = [
        ("Baseline_YOLO_plus_FullOCR", obj_p, obj_g, lambda x: (_run_yolo(yolo_obj, x[1], float(p_cfg["conf_thres_obj"])), ocr_engine(x[1], use_det=True, use_cls=False, use_rec=True))),
        ("Baseline_Two_YOLOs_plus_CropOCR", obj_p + txt_p, obj_g + txt_g, lambda x: (_run_yolo(yolo_obj, x[1], float(p_cfg["conf_thres_obj"])), _run_yolo(yolo_txt, x[1], float(p_cfg["conf_thres_txt"])), _crop_ocr(x[1], ref_boxes[x[0] % len(std_frames)]))),
        ("Unified_PyTorch_DetOnly", uni_p, uni_g, lambda x: pt_unified.detect(x[1])),
        ("Unified_PyTorch_With_CropOCR", uni_p, uni_g, lambda x: (associator.associate(pt_unified.detect(x[1])[0], ref_boxes[x[0] % len(std_frames)], x[1].shape[:2]), _crop_ocr(x[1], ref_boxes[x[0] % len(std_frames)]))),
    ]
    if onnx_path is not None and Path(onnx_path).exists():
        ort_unified = ONNXDetector(onnx_path, imgsz, float(p_cfg["conf_thres_obj"]), float(p_cfg["conf_thres_txt"]), float(p_cfg["iou_thres"]))
        runners.extend([
            ("Unified_ONNX_DetOnly", uni_p, uni_g, lambda x: ort_unified.detect(x[1])),
            ("Unified_ONNX_With_CropOCR", uni_p, uni_g, lambda x: (associator.associate(ort_unified.detect(x[1])[0], ref_boxes[x[0] % len(std_frames)], x[1].shape[:2]), _crop_ocr(x[1], ref_boxes[x[0] % len(std_frames)]))),
        ])

    models_out: dict[str, Any] = {}
    for name, pm, gf, fn in runners:
        perf = profile_callable(fn, bench_inputs, warmup=warmup)
        models_out[name] = {
            "params_m": round(pm, 3), "gflops": round(gf, 3),
            "mean_ms": round(perf["mean_ms"], 2), "p95_ms": round(perf["p95_ms"], 2),
            "fps": round(1000.0 / perf["mean_ms"], 2) if perf["mean_ms"] > 0 else 0.0,
            "peak_ram_mb": round(perf["peak_ram_mb"], 2),
        }
    return {"active_text_boxes": len(ref_boxes[0]), "num_frames": len(bench_inputs), "models": models_out}


def evaluate_dataset(
    dataset_dir: Path,
    split: str = "test",
    model_type: Literal["unified", "baseline_objects", "text_only"] = "unified",
    runtime: str = "pytorch",
    weights: str = "yolo11n.pt",
    checkpoint: Path | None = None,
    onnx_path: Path | None = None,
    exp_id: str | None = None,
    ledger_path: Path | None = None,
    stress: bool = False,
) -> dict[str, Any]:
    """Evaluate object/text accuracy (and optional stress tests) on a prepared joint dataset."""
    img_paths = list_images(dataset_dir / "images" / split)
    if not img_paths:
        raise FileNotFoundError(f"No images in {dataset_dir / 'images' / split}")

    frames, gt_o, gt_t, areas = [], [], [], []
    for p in img_paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        frames.append(im)
        areas.append(float(h * w))
        gt_o.append([DetectionBox(tuple(float(v) for v in yolo_to_xyxy(b, w, h)), 1.0, b.class_id, COCO_NAMES.get(b.class_id, str(b.class_id))) for b in parse_yolo_labels(dataset_dir / "labels_obj" / split / f"{p.stem}.txt")])
        gt_t.append([TextRegionBox(tuple(float(v) for v in yolo_to_xyxy(b, w, h)), 1.0) for b in parse_yolo_labels(dataset_dir / "labels_txt" / split / f"{p.stem}.txt")])

    detector = _build_detector(model_type, runtime, weights, checkpoint, onnx_path, 640, 0.01, 0.01)
    p_o, p_t = [], []
    for f in frames:
        objs, txts = detector.detect(f)
        p_o.append(objs)
        p_t.append(txts)

    obj_m = evaluate_object_detections(gt_o, p_o, conf_thres=0.25) if model_type in {"unified", "baseline_objects"} else {}
    txt_m = evaluate_text_regions(gt_t, p_t, areas, conf_thres=0.25) if model_type in {"unified", "text_only"} else {}
    perf = profile_callable(detector.detect, [frames[i % len(frames)] for i in range(min(20, len(frames) * 5))], warmup=3)
    tag = exp_id or model_type
    res: dict[str, Any] = {"exp_id": tag, "model_type": model_type, "obj": obj_m, "txt": txt_m, "perf": perf}

    if stress:
        res["stress"] = evaluate_stress_conditions(detector, frames, gt_o, gt_t, conf_thres=0.25)

    if ledger_path is not None:
        append_ledger_row(
            ledger_path,
            {
                "exp_id": tag, "description": f"{tag} eval ({split}, N={len(frames)})",
                "runtime": detector.runtime_name,
                "obj_map50": obj_m.get("obj_map50"), "obj_map50_95": obj_m.get("obj_map50_95"),
                "txt_map50": txt_m.get("txt_map50"), "txt_f1": txt_m.get("txt_f1"),
                "txt_small_recall": txt_m.get("txt_small_recall"),
                "mean_ms": perf["mean_ms"], "p95_ms": perf["p95_ms"], "peak_ram_mb": perf["peak_ram_mb"],
            },
        )
    return res


def _score_ocr_regions(
    gt_per_frame: list[list[tuple[tuple[float, float, float, float], str]]],
    pred_per_frame: list[list[tuple[tuple[float, float, float, float], str]]],
    iou_thres: float = 0.30,
) -> dict[str, Any]:
    refs_ci, hyps_ci, refs_ex, hyps_ex = [], [], [], []
    matched = total = 0
    for gts, preds in zip(gt_per_frame, pred_per_frame):
        p_boxes = np.array([p[0] for p in preds], dtype=np.float64) if preds else np.zeros((0, 4), dtype=np.float64)
        used: set[int] = set()
        for g_box, g_txt in gts:
            total += 1
            pred_txt = ""
            if len(p_boxes):
                ious = box_iou_matrix(np.array([g_box], dtype=np.float64), p_boxes)[0]
                best_i = max((i for i in range(len(preds)) if i not in used and ious[i] >= iou_thres), key=lambda i: ious[i], default=None)
                if best_i is not None:
                    used.add(best_i)
                    matched += 1
                    pred_txt = preds[best_i][1]
            ex_r, ex_h = " ".join(g_txt.split()), " ".join(pred_txt.split())
            refs_ex.append(ex_r)
            hyps_ex.append(ex_h)
            refs_ci.append(ex_r.lower())
            hyps_ci.append(ex_h.lower())

    return {
        "ocr_cer": round(compute_cer(refs_ci, hyps_ci), 4),
        "ocr_wer": round(compute_wer(refs_ci, hyps_ci), 4),
        "ocr_cer_exact": round(compute_cer(refs_ex, hyps_ex), 4),
        "ocr_wer_exact": round(compute_wer(refs_ex, hyps_ex), 4),
        "matched_regions": matched,
        "total_regions": total,
    }


def evaluate_ocr_end_to_end(
    ocr_gt_path: Path,
    image_root: Path | None = None,
    config_path: Path = Path("config.yaml"),
    runtime: str = "pytorch",
    weights: str = "yolo11n.pt",
    checkpoint: Path | None = None,
    onnx_path: Path | None = None,
    detector_override: Any | None = None,
    exp_id: str = "Unified_OCR",
    ledger_path: Path | None = None,
    warmup: int = 1,
) -> dict[str, Any]:
    """Compare Unified cropped OCR vs. Baseline (YOLO + full RapidOCR) on annotated GT regions."""
    from rapidocr_onnxruntime import RapidOCR

    raw_gt = json.loads(ocr_gt_path.read_text(encoding="utf-8"))
    entries = [{"image": k, "regions": v} for k, v in raw_gt.items()] if isinstance(raw_gt, dict) else list(raw_gt)
    root = image_root or ocr_gt_path.parent

    frames, gt_regions = [], []
    for item in entries:
        img_p = Path(item["image"]) if Path(item["image"]).is_absolute() else (root / item["image"])
        im = cv2.imread(str(img_p))
        if im is None:
            raise FileNotFoundError(f"Unreadable OCR test image: {img_p}")
        frames.append(im)
        gt_regions.append([(tuple(float(v) for v in r["xyxy"]), str(r["text"])) for r in item["regions"]])

    cfg = load_config(config_path)
    p_cfg, a_cfg, o_cfg = cfg["pipeline"], cfg["pipeline"]["association"], cfg["pipeline"]["ocr"]
    ocr_engine = RapidOCR()

    det = detector_override or _build_detector(
        "unified", runtime, weights, checkpoint, onnx_path,
        int(p_cfg["detector_imgsz"]), float(p_cfg["conf_thres_obj"]), float(p_cfg["conf_thres_txt"]), float(p_cfg["iou_thres"]),
    )
    pipeline = AssistivePipeline(
        detector=det,
        associator=GeometricAssociator(float(a_cfg["iota_containment_thres"]), float(a_cfg["max_center_dist_norm"]), float(a_cfg["zone_left_max"]), float(a_cfg["zone_center_max"])),
        recognizer=CroppedRapidOCR(int(o_cfg["min_crop_width_px"]), int(o_cfg["min_crop_height_px"]), float(o_cfg["min_laplacian_var"]), bool(o_cfg.get("use_cls", False)), ocr_callable=ocr_engine),
        crop_padding_ratio=float(o_cfg["crop_padding_ratio"]),
        top_k_ocr=int(a_cfg["top_k_ocr"]),
    )
    base_obj = _SingleHeadYOLODetector(weights, "objects", int(p_cfg["detector_imgsz"]), float(p_cfg["conf_thres_obj"]), float(p_cfg["iou_thres"]))

    def _run_unified(im: np.ndarray) -> list[tuple[tuple[float, float, float, float], str]]:
        res = pipeline.process_frame(im)
        return [(tb.xyxy, tb.text or "") for tb in res.text_regions]

    def _run_baseline(im: np.ndarray) -> list[tuple[tuple[float, float, float, float], str]]:
        base_obj.detect(im)
        res = ocr_engine(im, use_det=True, use_cls=bool(o_cfg.get("use_cls", False)), use_rec=True)
        if hasattr(res, "boxes") and hasattr(res, "txts"):
            polys = extract_polygons(res.boxes)
            txts = [str(t) for t in (res.txts or [])]
            return [((min(p[0] for p in poly), min(p[1] for p in poly), max(p[0] for p in poly), max(p[1] for p in poly)), txts[i] if i < len(txts) else "") for i, poly in enumerate(polys)]
        raw = res[0] if isinstance(res, tuple) and len(res) == 2 else res
        out = []
        for row in (raw or []):
            polys = extract_polygons(row)
            if not polys:
                continue
            poly = polys[0]
            txt = next((str(x) for x in row if isinstance(x, str)), "")
            out.append(((min(p[0] for p in poly), min(p[1] for p in poly), max(p[0] for p in poly), max(p[1] for p in poly)), txt))
        return out

    systems = {
        exp_id: (getattr(det, "runtime_name", "custom"), _run_unified),
        "Baseline_YOLO_plus_FullOCR": (base_obj.runtime_name, _run_baseline),
    }
    report: dict[str, Any] = {"num_frames": len(frames), "systems": {}}
    for name, (rt_name, fn) in systems.items():
        preds = [fn(f) for f in frames]
        ocr_m = _score_ocr_regions(gt_regions, preds)
        perf = profile_callable(fn, frames, warmup=min(warmup, len(frames)))
        report["systems"][name] = {**ocr_m, "mean_ms": round(perf["mean_ms"], 2), "p95_ms": round(perf["p95_ms"], 2), "peak_ram_mb": round(perf["peak_ram_mb"], 2)}
        if ledger_path is not None:
            append_ledger_row(
                ledger_path,
                {
                    "exp_id": name, "description": f"{name} OCR eval (N={len(frames)})", "runtime": rt_name,
                    "ocr_cer": ocr_m["ocr_cer"], "ocr_wer": ocr_m["ocr_wer"],
                    "mean_ms": perf["mean_ms"], "p95_ms": perf["p95_ms"], "peak_ram_mb": perf["peak_ram_mb"],
                    "notes": f"matched={ocr_m['matched_regions']}/{ocr_m['total_regions']}",
                },
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate accuracy, OCR CER/WER, or speed/RAM/FLOPs.")
    parser.add_argument("--mode", choices=["compare", "eval", "ocr_eval"], default="compare")
    parser.add_argument("--model-type", choices=["unified", "baseline_objects", "text_only"], default="unified")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--runtime", choices=["pytorch", "onnx"], default="pytorch")
    parser.add_argument("--weights", type=str, default="yolo11n.pt")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--onnx-path", type=Path, default=None)
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--ocr-gt", type=Path, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--num-frames", type=int, default=15)
    args = parser.parse_args()

    if args.mode == "compare":
        out = run_unified_vs_baselines(args.onnx_path, args.weights, args.checkpoint, args.config, args.source, args.warmup, args.num_frames)
    elif args.mode == "eval":
        cfg = load_config(args.config)
        ds = args.dataset_dir or Path(cfg["dataset"]["output_dir"])
        out = evaluate_dataset(ds, args.split, args.model_type, args.runtime, args.weights, args.checkpoint, args.onnx_path, args.exp_id, args.ledger, args.stress)
    else:
        if args.ocr_gt is None:
            raise ValueError("--ocr-gt <ground_truth_ocr.json> is required when --mode ocr_eval")
        out = evaluate_ocr_end_to_end(args.ocr_gt, args.source, args.config, args.runtime, args.weights, args.checkpoint, args.onnx_path, exp_id=args.exp_id or "Unified_OCR", ledger_path=args.ledger, warmup=args.warmup)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
