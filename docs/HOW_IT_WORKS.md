# How It Works — Unified Assistive Vision Pipeline (E1–E6)

> Living architectural guide kept strictly in sync with implemented code.  
> **Current Milestone:** Prompt 1 — Repository Scaffold & Modular Interfaces (no model surgery or training code implemented yet).

---

## 1. System Goal & Target Hardware

This repository implements an offline, modular computer-vision pipeline tailored for **Raspberry Pi 5 (CPU-only, 8 GB RAM)** to assist visually impaired users with two simultaneous tasks:
1. **Obstacle & Navigation Awareness (`Head A`):** Detecting everyday COCO objects (`person`, `chair`, `bench`, `stop sign`, etc.).
2. **Scene Text Localization & Selective Reading (`Head B` + `Cropped OCR`):** Locating `text_region` bounding boxes from shared backbone/neck features, linking them geometrically to nearby objects, and running recognition-only OCR (`RapidOCR` with `use_det=False`) strictly on prioritized high-resolution crops.

---

## 2. Planned End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    IN["Raw Camera Frame (1280 × 720 BGR)"] --> SCHED["BaseFrameScheduler<br/>(PassThroughFrameScheduler stub for E1–E6)"]
    SCHED --> DET["BaseDualHeadDetector<br/>(Shared YOLO11n Backbone/Neck -> Head A + Head B at 640 × 640)"]
    DET --> OBJS["list[DetectionBox]<br/>80 COCO classes"]
    DET --> TXTS["list[TextRegionBox]<br/>1 class: text_region"]
    OBJS & TXTS --> ASSOC["BaseAssociationEngine<br/>Links signs to objects, removes duplicates, assigns 2D zone (Left/Center/Right)"]
    ASSOC --> OCR["BaseTextRecognizer<br/>Crops top-K raw 1280 × 720 regions -> RapidOCR (use_det=False)"]
    OCR --> OUT["FrameResult<br/>Structured detections, linked texts, zones, and stage timings (ms)"]
```

---

## 3. Modular Interfaces (`src/interfaces.py`)

Every stage communicates exclusively through typed dataclasses and abstract base classes so runtimes (`PyTorch`, `ONNX`, `OpenVINO`), association heuristics, and OCR engines remain hot-swappable:

| Contract | Role | Key Fields / Methods |
| :--- | :--- | :--- |
| `DetectionBox` | Output of Head A / object baseline | `(xyxy, conf, class_id, class_name)` + `width`, `height`, `area`, `center` |
| `TextRegionBox` | Output of Head B / offline teacher | `(xyxy, conf, text=None, ocr_conf=None)` |
| `AssociatedObject` | Object–text link & layout | `(obj, linked_texts, priority_score, zone)` where `zone` $\in \{\text{Left}, \text{Center}, \text{Right}\}$ |
| `FrameResult` | Per-frame pipeline output | `(frame_id, objects, text_regions, associations, timings_ms)` + `.to_dict()` |
| `BaseDualHeadDetector` | Swappable detector backend | `runtime_name`, `detect(frame_bgr)` |
| `BaseAssociationEngine` | Geometric linker & prioritizer | `associate(objects, text_regions, frame_shape)` |
| `BaseTextRecognizer` | Swappable cropped OCR engine | `engine_name`, `recognize_crop(crop_bgr)` |
| `BaseFrameScheduler` | Optional E7 adaptive hook | `should_process(frame_id, frame_bgr)` (default `PassThroughFrameScheduler`) |

---

## 4. Planned Ablation Ladder (E1–E6)

* **E1:** Separate baselines (`E1a` stock YOLO11n objects, `E1b` standalone `text_region` YOLO11n, `E1c` sequential YOLO11n + full-frame RapidOCR).
* **E2:** Basic unified dual-head YOLO11n (`e2_frozen` vs `e2_naive`).
* **E3:** Staged training (Stage 1 Head B warmup $\rightarrow$ Stage 2 differential LR co-training).
* **E4:** Kendall homoscedastic uncertainty loss weighting (`s_obj`, `s_txt`).
* **E5:** Lightweight task-specific `[P3, P4, P5]` feature refinement gates.
* **E6:** Full geometric association + selective high-res cropped RapidOCR (`use_det=False`) + 2D zones.
