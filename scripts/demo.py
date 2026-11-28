"""Run the end-to-end assistive vision pipeline (PyTorch or ONNX) on an image, folder, or video."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from src.data_prep import IMAGE_EXTENSIONS, list_images, load_config
from src.pipeline import AssistivePipeline, CroppedRapidOCR, GeometricAssociator, ONNXDetector, render_overlay


def run_demo(
    source: Path,
    config_path: Path = Path("config.yaml"),
    output_dir: Path = Path("outputs/demo"),
    runtime: str | None = None,
    checkpoint: Path | None = None,
    onnx_path: Path | None = None,
    device: str = "auto",
    max_frames: int = 300,
) -> list[dict]:
    cfg = load_config(config_path)
    p_cfg, a_cfg, o_cfg = cfg["pipeline"], cfg["pipeline"]["association"], cfg["pipeline"]["ocr"]
    active_rt = (runtime or str(p_cfg["runtime"])).lower()

    if active_rt == "onnx":
        detector = ONNXDetector(
            onnx_path=onnx_path or Path(p_cfg["onnx_path"]),
            imgsz=int(p_cfg["detector_imgsz"]),
            conf_thres_obj=float(p_cfg["conf_thres_obj"]),
            conf_thres_txt=float(p_cfg["conf_thres_txt"]),
            iou_thres=float(p_cfg["iou_thres"]),
        )
    else:
        from src.model import PyTorchDetector

        detector = PyTorchDetector(
            weights=str(p_cfg["weights"]),
            checkpoint=checkpoint,
            imgsz=int(p_cfg["detector_imgsz"]),
            conf_thres_obj=float(p_cfg["conf_thres_obj"]),
            conf_thres_txt=float(p_cfg["conf_thres_txt"]),
            iou_thres=float(p_cfg["iou_thres"]),
            device=device,
        )

    pipeline = AssistivePipeline(
        detector=detector,
        associator=GeometricAssociator(
            iota_containment_thres=float(a_cfg["iota_containment_thres"]),
            max_center_dist_norm=float(a_cfg["max_center_dist_norm"]),
            zone_left_max=float(a_cfg["zone_left_max"]),
            zone_center_max=float(a_cfg["zone_center_max"]),
        ),
        recognizer=CroppedRapidOCR(
            min_crop_width_px=int(o_cfg["min_crop_width_px"]),
            min_crop_height_px=int(o_cfg["min_crop_height_px"]),
            min_laplacian_var=float(o_cfg["min_laplacian_var"]),
            use_cls=bool(o_cfg.get("use_cls", False)),
        ),
        crop_padding_ratio=float(o_cfg["crop_padding_ratio"]),
        top_k_ocr=int(a_cfg["top_k_ocr"]),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    img_paths = list_images(source) if source.is_dir() else ([source] if source.suffix.lower() in IMAGE_EXTENSIONS else [])

    if img_paths:
        for i, p in enumerate(img_paths):
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            res = pipeline.process_frame(frame, frame_id=i)
            results.append({"source": p.name, **res.to_dict()})
            cv2.imwrite(str(output_dir / f"{p.stem}_out.jpg"), render_overlay(frame, res))
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise ValueError(f"Could not open source: {source}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(output_dir / f"{source.stem}_out.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 25.0, (w, h))
        fid = 0
        while fid < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            res = pipeline.process_frame(frame, frame_id=fid)
            results.append(res.to_dict())
            writer.write(render_overlay(frame, res))
            fid += 1
        cap.release()
        writer.release()

    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run assistive pipeline demo on image, folder, or video.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--runtime", choices=["pytorch", "onnx"], default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--onnx-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out = run_demo(args.source, args.config, args.output_dir, args.runtime, args.checkpoint, args.onnx_path, args.device)
    print(f"Processed {len(out)} frame(s) -> {args.output_dir}/")


if __name__ == "__main__":
    main()
