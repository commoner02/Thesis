# Unified Dual-Head Assistive Vision System (HOW IT WORKS)

> **Thesis Goal:** Detect everyday obstacles (`Head A`) and readable scene text regions (`Head B`) simultaneously using **one shared YOLO11n backbone**, link them geometrically into spatial zones, and selectively read cropped signs via recognition-only `RapidOCR`.

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TD
    IN["1. Raw Camera Frame\n1280 x 720 BGR"]
    LB["Letterbox Resize + Pad\n1 x 3 x 640 x 640 RGB"]

    subgraph MODEL["2. UnifiedDualHeadYOLO11n (3.070M Params | 8.467 GFLOPs | 10.155 MB ONNX)"]
        direction TB
        BB["Shared YOLO11n Backbone + FPN/PAN Neck\nLayers 0..22 (2,159,168 params)\nOutputs P3 (80x80), P4 (40x40), P5 (20x20) at layers 16, 19, 22"]
        HA["Head A: Object Detect Head\n80 COCO classes (464,912 params)\nOutput: 1 x 84 x 8400"]
        HB["Head B: Text-Region Detect Head\n1 class 'text_region' (445,715 params)\nOutput: 1 x 5 x 8400"]
        BB --> HA
        BB --> HB
    end

    NMS_A["Class-Aware NMS + Un-Letterbox\nDetectionBox list in 1280 x 720"]
    NMS_B["NMS + Un-Letterbox\nTextRegionBox list in 1280 x 720"]
    ASSOC["3. GeometricAssociator\nIoTA containment >= 0.40 or proximity <= 0.25\nAssigns Left / Center / Right zones"]
    CROP["4. Selective High-Res Cropping\nCrop Top-K boxes from Raw 1280 x 720 (+15% pad)"]
    OCR["5. CroppedRapidOCR\nEnglish RapidOCR (use_det=False, use_rec=True)"]
    OUT["6. Structured Output\nresults.json + Annotated Overlay"]

    IN --> LB --> BB
    IN --> CROP
    HA --> NMS_A --> ASSOC
    HB --> NMS_B --> ASSOC
    ASSOC --> CROP --> OCR --> OUT
    ASSOC --> OUT
```

### Plain-English Flow
1. **Input (`1280×720`):** The full high-res frame is kept for sharp text cropping while a `640×640` letterboxed copy feeds the detector.
2. **Shared Backbone + Neck (`Layers 0..22`):** Extracts edges, textures, and multi-scale pyramids `[P3, P4, P5]` **once** per frame (`2.16M` params).
3. **Parallel Dual Heads:**
   * **Head A (`464,912` params):** Pre-trained 80-class COCO object detector (`[1, 84, 8400]`).
   * **Head B (`445,715` params):** Cloned `cv2` box-regression priors + 1-class `text_region` classifier (`[1, 5, 8400]`).
4. **Geometric Association & Zones:** Links text boxes to overlapping/nearby objects (`IoTA >= 0.40` or normalized center distance `<= 0.25`), keeps standalone signs, and assigns `Left` / `Center` / `Right` spatial zones.
5. **Selective Cropped OCR:** Crops only prioritized text regions from the raw `1280×720` frame (`+15%` pad) and runs English `RapidOCR` with **`use_det=False`** (recognition-only; optional `min_laplacian_var` blur filter disabled by default at `0.0`).

---

## 2. Clean Repository Layout

```text
Thesis - Assistive Glass/
├── config.yaml               # Single config for dataset, training, and pipeline
├── requirements.txt          # Dependencies
├── HOW_IT_WORKS.md           # This architecture & usage guide
├── EXPERIMENT_LEDGER.csv     # Measured accuracy, CER/WER, and latency results
├── yolo11n.pt                # Base pretrained weights
├── src/
│   ├── data_prep.py          # COCO subset filter, RapidOCR pseudo-labeler, overlay viewer, sanity check
│   ├── model.py              # UnifiedDualHeadYOLO11n, DualHeadLoss, PyTorchDetector, ONNX export & parity
│   ├── trainer.py            # JointDetectionDataset + text_only / unified training routines
│   ├── pipeline.py           # Pure-NumPy coords/NMS, ONNXDetector, Associator, CroppedRapidOCR, AssistivePipeline
│   └── metrics.py            # mAP@0.5, mAP@0.5:0.95, P/R/F1, small-text recall, CER/WER, stress tests, profiler
├── scripts/
│   ├── train.py              # Train text_only, unified_frozen, unified_joint, or unified_staged
│   ├── demo.py               # Run assistive pipeline on image, folder, or video (PyTorch or ONNX)
│   └── benchmark.py          # Evaluate test splits, compare Unified vs. Baselines, and measure OCR CER/WER
└── tests/
    └── test_thesis.py        # Complete unit & integration verification suite
```

---

## 3. Workflow & CLI Commands

| Step | What It Does | Command |
| :--- | :--- | :--- |
| **1. Data Prep** | Filter indoor COCO classes, generate offline RapidOCR `labels_txt/`, save green/red audit overlays, check sanity | `.venv/bin/python -m src.data_prep --config config.yaml` |
| **2. Text-Only Baseline** | Train standalone single-task `YOLO11n` on `labels_txt/` | `.venv/bin/python scripts/train.py --mode text_only` |
| **3. Unified Frozen** | Train only Head B while backbone + Head A stay frozen | `.venv/bin/python scripts/train.py --mode unified_frozen` |
| **4. Unified Joint** | Unfreeze all weights and train objects + text jointly from epoch 0 | `.venv/bin/python scripts/train.py --mode unified_joint` |
| **5. Unified Staged** | Stage 1 (frozen base Head B warmup) $\rightarrow$ Stage 2 (unfrozen differential LR co-training) | `.venv/bin/python scripts/train.py --mode unified_staged --baseline-obj-map50 <val>` |
| **6. Detection Eval** | Evaluate `baseline_objects`, `text_only`, or `unified` accuracy (+ optional `--stress`) | `.venv/bin/python scripts/benchmark.py --mode eval --model-type unified --checkpoint checkpoints/unified_staged/best.pt --stress` |
| **7. End-to-End OCR Eval** | Compare Unified cropped OCR vs. separate `YOLO + Full RapidOCR` (`CER`/`WER`/speed) | `.venv/bin/python scripts/benchmark.py --mode ocr_eval --ocr-gt path/to/ground_truth_ocr.json --checkpoint checkpoints/unified_staged/best.pt` |
| **8. Speed Comparison** | Compare CPU latency/FPS/RAM/FLOPs vs. separate baselines | `.venv/bin/python scripts/benchmark.py --mode compare --source data/samples/sample_bus.jpg` |
| **9. Live Demo** | Run full assistive pipeline on any photo, folder, or video (`*_out.jpg` / `.mp4`) | `.venv/bin/python scripts/demo.py --source <path> --checkpoint checkpoints/unified_staged/best.pt` |
| **10. ONNX Export (Pi 5 later)** | Export unified model to `1×3×640×640` FP32 ONNX (`src/pipeline.py` has zero `torch` imports) | `.venv/bin/python -m src.model --checkpoint checkpoints/unified_staged/best.pt --output exports/unified_staged.onnx` |
| **Run All Tests** | Verify full codebase end-to-end | `.venv/bin/pytest` |
