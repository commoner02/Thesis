# Unified Dual-Head Assistive Vision System — Complete Thesis Guide

> **In One Sentence:** Instead of running two heavy neural networks back-to-back on every camera frame (one for obstacles, one for finding text), this thesis trains **one shared `YOLO11n` network with two heads** so a low-power device (laptop CPU / Raspberry Pi 5) can spot obstacles and text regions simultaneously in a single pass, link them into `Left / Center / Right` spatial zones, and run lightweight recognition-only OCR (`RapidOCR` with `use_det=False`) exclusively on small high-resolution text crops.

---

## 1. The Real-World Problem (Why Standard Tools Fall Short)

Imagine a visually impaired person wearing camera glasses walking through a university corridor or crossing a street. Every camera frame needs **two simultaneous answers**:

1. **Obstacle awareness:** *"There is a person on my Left and a chair in the Center."*
2. **Text reading:** *"The sign on the door says `ROOM 205`, or the bus ahead says `CERO EMISIONES`."*

Why existing off-the-shelf tools struggle on CPU-only edge hardware:
* **Standard Object Detection (`YOLO11n`)** is trained on the 80 COCO classes (`person`, `chair`, `bus`, `laptop`, `stop sign`, `book`, etc.). It **cannot see generic text signs** like room numbers, `"EXIT"` plaques, warning notices, or shop boards.
* **Standard Full-Image OCR (`RapidOCR`)** is actually **two separate neural networks**:
  1. **Text Detector (`DBNet`):** Scans the entire `1280×720` image pixel-by-pixel to *locate* bounding boxes around words (very slow on CPU!).
  2. **Text Recognizer (`CRNN`):** Reads the characters *inside* each found box (fast when run only on small cropped patches).

---

## 2. How the Baselines Work vs. Your Unified Architecture

To prove scientifically whether sharing one visual backbone helps, your thesis evaluates **two separate-model baselines** against **one unified dual-head model**.

### Side-by-Side Architecture Diagram

```mermaid
flowchart LR
    subgraph B1["Baseline 1: Separate YOLO + Full RapidOCR"]
        direction TB
        F1["Camera Frame (1280x720)"] --> Y1["YOLO11n Backbone + Head (80 objects)"]
        F1 --> D1["RapidOCR DBNet Text Detector (scans full image)"]
        D1 --> R1["RapidOCR Text Recognizer"]
        Y1 --> O1["Slow: 2 full backbones (781.5 ms / 1.28 FPS)"]
        R1 --> O1
    end

    subgraph B2["Baseline 2: Two Separate YOLOs + Cropped OCR"]
        direction TB
        F2["Camera Frame (640x640)"] --> Y2A["YOLO11n #1 (Objects)"]
        F2 --> Y2B["YOLO11n #2 (Text Regions)"]
        Y2B --> R2["Cropped RapidOCR (use_det=False)"]
        Y2A --> O2["2x Backbone Cost: 5.23M params / 13.24 GFLOPs (244.2 ms)"]
        R2 --> O2
    end

    subgraph UNI["Your Unified Model (1 Shared Backbone + 2 Heads)"]
        direction TB
        F3["Camera Frame"] --> BB["Shared YOLO11n Backbone + Neck (RUNS ONCE)"]
        BB --> HA["Head A (80 COCO Objects)"]
        BB --> HB["Head B (1 class: text_region)"]
        HA --> GA["Geometric Association + Zones"]
        HB --> GA
        GA --> CR["Cropped RapidOCR on High-Res Patch (use_det=False)"]
        CR --> OU["1 Backbone: 3.07M params / 8.47 GFLOPs"]
    end
```

### Plain-English Breakdown of the Baselines

1. **`Baseline_Objects` (Stock `YOLO11n`):** Pre-trained on 80 COCO object classes (`yolo11n.pt`). Strong on obstacles (`obj_mAP50 = 0.5257`), blind to text.
2. **`Text_Only` (Standalone `YOLO11n` trained on text):** A separate `YOLO11n` retrained exclusively to draw boxes around `text_region` (`txt_mAP50 = 0.6866`, `txt_F1 = 0.6659`), blind to objects.
3. **`Baseline_Two_YOLOs_plus_CropOCR`:** Runs `Baseline_Objects` **and** `Text_Only` one after another, then crops text boxes for `RapidOCR (use_det=False)`. Works well, but computes low-level edges/textures **twice** (`5.229M` params, `13.240` GFLOPs, `244.24 ms` on laptop CPU).
4. **`Baseline_YOLO_plus_FullOCR`:** Runs stock `YOLO11n` + full-frame `RapidOCR` (`use_det=True`). On your laptop CPU this took **`781.49 ms` (`1.28 FPS`)** — too slow for real-time walking assistance.

---

## 3. Your Unified Dual-Head Architecture (Explained Step by Step)

```mermaid
flowchart TD
    IN["1. Raw Camera Frame (1280 x 720 BGR)"]
    LB["2. Letterbox Resize + Gray Pad (1 x 3 x 640 x 640 RGB)"]

    subgraph NET["3. UnifiedDualHeadYOLO11n (3,069,795 Params | 8.467 GFLOPs | 11.85 MB ONNX)"]
        direction TB
        BB["Shared Backbone + Neck: Layers 0..22 (2,159,168 params)\nExtracts multi-scale feature maps ONCE:\nP3 (80x80x64) + P4 (40x40x128) + P5 (20x20x256)"]
        HA["Head A: Object Head (464,912 params)\n80 COCO classes -> Tensor (1, 84, 8400)"]
        HB["Head B: Text-Region Head (445,715 params)\n1 class 'text_region' -> Tensor (1, 5, 8400)"]
        BB --> HA
        BB --> HB
    end

    NMSA["4a. Class-Aware NMS + Un-Letterbox -> DetectionBox list"]
    NMSB["4b. NMS + Un-Letterbox -> TextRegionBox list"]
    ASSOC["5. GeometricAssociator\nOverlap IoTA >= 0.40 or center distance <= 0.25\nAssigns Left / Center / Right zones"]
    CROP["6. High-Res Cropping on Raw 1280 x 720 Frame\nTop-K text boxes + 15% padding"]
    OCR["7. CroppedRapidOCR (English, use_det=False, use_rec=True)\nReads characters ONLY (no DBNet detector)"]
    OUT["8. Output: results.json + Annotated Overlay"]

    IN --> LB --> BB
    IN --> CROP
    HA --> NMSA --> ASSOC
    HB --> NMSB --> ASSOC
    ASSOC --> CROP --> OCR --> OUT
    ASSOC --> OUT
```

### Understanding Every Stage (No Prior ML Knowledge Needed)

#### Stage 1 & 2: Keeping Both `1280×720` and `640×640`
* Neural detectors like YOLO expect fixed square inputs (`640×640`), so we **letterbox** (resize keeping aspect ratio + gray padding) the frame for fast detection.
* However, shrinking a `1280×720` hallway image down to `640×640` blurs small letters on distant signs. So we **keep the crisp `1280×720` original frame in memory** solely for cropping text later.

#### Stage 3: Inside `UnifiedDualHeadYOLO11n` (`src/model.py`)
* **Backbone + Neck (`Layers 0..22`, `2,159,168` parameters):**  
  Reads the `640×640` image once and builds three feature grids (`feat_indices = [16, 19, 22]`):
  * `P3` (`80×80`, `64` channels): fine grid (`6,400` cells) for small objects and small distant signs.
  * `P4` (`40×40`, `128` channels): medium grid (`1,600` cells) for mid-sized items.
  * `P5` (`20×20`, `256` channels): coarse grid (`400` cells) for large close obstacles.
  * Total candidate anchor cells checked per frame = `6,400 + 1,600 + 400 = 8,400`.
* **Head A — Objects (`464,912` parameters, output `1 × 84 × 8400`):**  
  For each of the `8,400` cells, predicts `4` box coordinates `[cx, cy, w, h]` + `80` COCO object class probabilities.
* **Head B — Text Regions (`445,715` parameters, output `1 × 5 × 8400`):**  
  Cloned from Head A's bounding-box filters (`cv2`), with its class layer replaced by a single `1`-channel classifier (`text_region` probability) initialized near `0.01`. For each cell, predicts `4` box coordinates + `1` text score.

#### How Head B Learned Without Manual Human Box Drawing (Teacher Pseudo-Labeling)
You did **not** have to hand-draw text boxes on thousands of images:
1. During offline data prep (`src/data_prep.py`), pre-trained `RapidOCR` (`use_det=True`) acted as a **Teacher**, scanning all `3,769` COCO images **once** to write text bounding boxes into `labels_txt/`.
2. During GPU training (`src/trainer.py`), **Head B (the Student)** learned to predict those same boxes directly from YOLO's shared `[P3, P4, P5]` features (`DualHeadLoss` using Ultralytics `v8DetectionLoss`: CIoU + DFL + BCE).
3. At deployment (`src/pipeline.py`), **we turn `RapidOCR`'s slow `DBNet` detector completely OFF (`use_det=False`)** because Head B now finds the boxes inside YOLO's single forward pass.

#### Why We Tested Three Training Strategies (`Frozen` vs. `Joint` vs. `Staged`)

```text
1. Unified_Frozen : [Backbone + Head A FROZEN]  + [Head B trains]  -> Keeps 100% objects (0.5257), weak text (0.2338)
2. Unified_Joint  : [ALL weights unfrozen at lr=0.001 from ep 0]    -> Good text (0.5368), DESTROYS objects (0.0840!)
3. Unified_Staged : Stage 1 (15 ep frozen Head B warmup @ lr=0.001)
                 -> Stage 2 (35 ep all unfrozen w/ 2-ep warmup:
                             Backbone+Head A @ lr=0.0001, Head B @ lr=0.0005)
                                                                    -> Best balance: 0.4282 obj & 0.4907 txt
```

* **Catastrophic Forgetting:** When `Unified_Joint` hit pre-trained COCO weights with `lr = 0.001` while Head B had random initial gradients, the shared backbone overwrote its object filters (`0.5257` $\rightarrow$ `0.0840`).
* **Staged Co-Training:** Warming up Head B first on frozen features and then co-training gently with a `5×` lower learning rate (`0.0001` vs. `0.0005`) keeps `5.1×` more object accuracy than naive joint training while more than doubling text `mAP` over frozen features (`0.4907` vs. `0.2338`).

#### Stage 4 & 5: Un-Letterbox, NMS & `GeometricAssociator` (`src/pipeline.py`)
1. `decode_head_numpy()` applies confidence thresholding (`0.35` objects, `0.30` text) + class-aware Non-Maximum Suppression (`iou_thres = 0.45`) and maps boxes back onto `1280×720` coordinates.
2. `GeometricAssociator` uses lightweight pure-geometry heuristics (no extra neural network):
   * **Containment (`IoTA`):** $\text{Intersection Area} / \text{Text Box Area} \ge 0.40$ (e.g., `"CERO EMISIONES"` inside a `bus` box).
   * **Center Proximity:** Normalized distance between box centers $\le 0.25$ of frame diagonal.
   * **Standalone Text Fallback:** Text not near any COCO object (e.g., `"EXIT"` on a wall/door, since COCO has no `door` class) is kept with `obj=None`.
   * **Spatial Audio Zones:** Horizontal box center assigns `Left` (`< 33.3%`), `Center` (`33.3%–66.7%`), or `Right` (`> 66.7%`).

#### Stage 6 & 7: High-Resolution Selective Cropping + `CroppedRapidOCR`
* Top `K` (`top_k_ocr = 5`) prioritized text boxes are cropped from the **original `1280×720` frame** with `+15%` padding around each edge so letters aren't clipped.
* `CroppedRapidOCR` passes each crop to English `RapidOCR` with **`use_det=False, use_cls=False, use_rec=True`** (blur filter `min_laplacian_var: 0.0` disabled by default).

#### Stage 8: PyTorch vs. ONNX Runtime (`src/pipeline.py` has ZERO `torch` imports)
* Training uses PyTorch ([`src/model.py`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/src/model.py)).
* Deployment exports `Unified_Staged` to [`exports/dual_head_yolo11n.onnx`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/exports/dual_head_yolo11n.onnx) (`11.847 MB`, `1.0` box IoU parity) so [`src/pipeline.py`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/src/pipeline.py) runs on Raspberry Pi 5 using only `onnxruntime`, `numpy`, `opencv-python`, and `rapidocr-onnxruntime`.

---

## 4. Progress & Verified Results So Far

### A. Prepared Dataset (`data/joint_dataset/`, built on Kaggle from COCO `val2017` + 20 Indoor Classes)
* **Total images:** `3,769` (`train: 2,638`, `val: 565`, `test: 566`)
* **Labels:** `32,087` human COCO object boxes (`labels_obj/`) + `2,841` `RapidOCR` teacher text boxes (`labels_txt/`) across `1,054` text-bearing images.

### B. Detection Accuracy on Test Split (`N = 566`, `EXPERIMENT_LEDGER.csv`)

| `exp_id` | Description | `obj_map50` | `obj_map50_95` | `txt_map50` | `txt_f1` | `txt_small_recall` | Kaggle CPU `mean_ms` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Baseline_Objects`** | Stock `YOLO11n` (separate) | **`0.5257`** | **`0.3680`** | — | — | — | `168.55 ms` |
| **`Text_Only`** | Standalone `YOLO11n` on text | — | — | **`0.6866`** | **`0.6659`** | **`0.7261`** | `160.79 ms` |
| **`Unified_Frozen`** | Backbone + Head A frozen | **`0.5257`** | **`0.3680`** | `0.2338` | `0.3349` | `0.2707` | `167.50 ms` |
| **`Unified_Joint`** | Unfrozen naive (`lr=0.001`) | `0.0840` | `0.0476` | **`0.5368`** | **`0.5821`** | **`0.5446`** | `194.60 ms` |
| **`Unified_Staged`** | **Staged (`15 + 35` ep, final)** | **`0.4282`** | **`0.2773`** | **`0.4907`** | **`0.5687`** | **`0.4904`** | `184.04 ms` |

### C. Laptop CPU Speed & Resource Benchmark (`1280×720`, `12` frames, `5` active text boxes)

| System | Params / GFLOPs | Mean Latency | P95 Latency | FPS | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Baseline_YOLO_plus_FullOCR`** | `2.624M` / `6.673` | `781.49 ms` | `1091.50 ms` | `1.28` | `511.09 MB` |
| **`Baseline_Two_YOLOs_plus_CropOCR`** | `5.229M` / `13.240` | `244.24 ms` | `278.64 ms` | `4.09` | `511.82 MB` |
| **`Unified_PyTorch_DetOnly`** | `3.070M` / `8.467` | `95.68 ms` | `131.09 ms` | `10.45` | `520.83 MB` |
| **`Unified_PyTorch_With_CropOCR`** | `3.070M` / `8.467` | `199.64 ms` | `309.14 ms` | `5.01` | `520.83 MB` |
| **`Unified_ONNX_DetOnly`** | `3.070M` / `8.467` | **`77.52 ms`** | **`86.13 ms`** | **`12.90`** | `561.30 MB` |
| **`Unified_ONNX_With_CropOCR`** *(default threads)* | `3.070M` / `8.467` | `234.95 ms` | `301.70 ms` | `4.26` | `561.30 MB` |

* **Live trained sample check (`outputs/laptop_demo/`):** Detected and read `STOP`, `R00M 205` (`Left`), `EXIT` (`Right`), `COMPUTER LAB` (`Center`), `LIBRARY QUIET ZONE`, `OPEN 8AM - 8PM`, and bus text (`ASNT`, `emisiones`, `cero`) in `99.7–347.1 ms`, with `[]` false text on `sample_zidane.jpg`.
* **Automated code tests (`pytest`):** All `4` test suites in [`tests/test_thesis.py`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/tests/test_thesis.py) pass.

---

## 5. What Can Be Improved Further

### A. Speed Improvements (Zero Re-Training Required — Code/Config Only)
1. **Pin ONNX Runtime CPU threads (`ONNXDetector` in [`src/pipeline.py`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/src/pipeline.py)):**  
   By default `InferenceSession` oversubscribes logical cores and contends with `RapidOCR`'s ONNX sessions. A 20-frame laptop test measured:
   * `ONNX_default`: `86.0 ms` (`DetOnly`) / `250.4 ms` (`WithCropOCR`)
   * **`ONNX` with `intra_op_num_threads=4, inter_op_num_threads=1, ORT_ENABLE_ALL`**: **`80.8 ms` (`DetOnly`) / `153.4 ms` (`WithCropOCR`)** (`1.39×` faster, beating PyTorch's `203.2 ms`). Also matches Raspberry Pi 5's 4 physical cores.
2. **Lower `top_k_ocr` from `5` to `2` or `3` in [`config.yaml`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/config.yaml):** Cuts OCR cost roughly in half on busy scenes.
3. **Optional ONNX INT8 quantization / temporal frame skipping:** Only when deploying to Raspberry Pi 5 if more FPS headroom is needed.

### B. Accuracy Improvements (Would Require Re-Training)
1. **Scale dataset to full COCO `train2017` (`max_images: 5000`):** Current models trained on `2,638` images from `val2017`; doubling training images will boost both `obj_map50` and `txt_map50`.
2. **Add Mosaic & Scale Augmentation to `JointDetectionDataset` (`src/trainer.py`):** Explaining why standalone `Text_Only` reached `0.6866` (`YOLO.train()` uses mosaic + HSV + scale jitter, whereas `JointDetectionDataset` currently uses horizontal flip + mild brightness jitter).
3. **Cleaner Text Supervision (`COCO-Text v2` or custom corridor images):** `RapidOCR` pseudo-labels occasionally miss small/angled signs; mixing human-verified text boxes or adding `door` / `stairs` classes would directly improve real corridor performance.

---

## 6. Next Tests & Deployment Roadmap (To Be Done Later)

1. **Apply `ONNXDetector` `SessionOptions(intra_op_num_threads=4)`** in [`src/pipeline.py`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/src/pipeline.py).
2. **Real-World Corridor OCR Accuracy (`CER` & `WER` — currently blank in `EXPERIMENT_LEDGER.csv`):**
   * Record 4–5 short `1280×720` hallway clips (~150–250 frames), create `ground_truth_ocr.json`, and run:
     ```bash
     .venv/bin/python scripts/benchmark.py \
       --mode ocr_eval \
       --ocr-gt path/to/ground_truth_ocr.json \
       --runtime onnx \
       --onnx-path exports/dual_head_yolo11n.onnx \
       --ledger EXPERIMENT_LEDGER.csv
     ```
   * This tests your **Unified + Cropped OCR** vs. **`Baseline_YOLO_plus_FullOCR`** on the exact same frames, avoiding any circular pseudo-label evaluation.
3. **Raspberry Pi 5 (8 GB, CPU-Only) Deployment & Profiling:**
   * Copy [`src/pipeline.py`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/src/pipeline.py), [`src/data_prep.py`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/src/data_prep.py) (`COCO_NAMES`), [`config.yaml`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/config.yaml), [`scripts/demo.py`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/scripts/demo.py), and [`exports/dual_head_yolo11n.onnx`](file:///home/shuvo/Documents/Thesis%20-%20Assistive%20Glass/exports/dual_head_yolo11n.onnx) (no `torch` / `ultralytics` needed on the Pi).
   * Measure real Pi 5 latency, FPS, peak RAM, CPU %, and sustained temperature.

---

## 7. Repository Map & Quick Command Reference

```text
Thesis - Assistive Glass/
├── config.yaml                  # Central settings (dataset, training, thresholds, OCR)
├── requirements.txt             # Python dependencies
├── HOW_IT_WORKS.md              # This complete system & thesis guide
├── EXPERIMENT_LEDGER.csv        # Saved evaluation results table
├── yolo11n.pt                   # Base pre-trained YOLO11n weights
├── checkpoints/                 # Trained weights (unified_frozen, unified_joint, unified_staged)
├── runs/detect/checkpoints/     # Trained standalone text_only weights
├── exports/dual_head_yolo11n.onnx # Exported FP32 ONNX model (Unified_Staged, 11.847 MB)
├── outputs/laptop_demo/         # Visual demo results on data/samples/
├── src/
│   ├── data_prep.py             # COCO filter, RapidOCR pseudo-labeler, audit viewer, sanity check
│   ├── model.py                 # UnifiedDualHeadYOLO11n, DualHeadLoss, PyTorchDetector, ONNX export
│   ├── trainer.py               # JointDetectionDataset + text_only / unified training loops
│   ├── pipeline.py              # PyTorch-free ONNXDetector, GeometricAssociator, CroppedRapidOCR
│   └── metrics.py               # mAP@0.5, mAP@0.5:0.95, P/R/F1, CER/WER, stress & CPU profiler
├── scripts/
│   ├── train.py                 # Train text_only, unified_frozen, unified_joint, or unified_staged
│   ├── demo.py                  # Run live assistive pipeline on image, folder, or video
│   └── benchmark.py             # --mode eval | ocr_eval | compare
└── tests/
    └── test_thesis.py           # End-to-end automated test suite
```

| Task | Command |
| :--- | :--- |
| Run live ONNX demo on photos/video | `.venv/bin/python scripts/demo.py --source data/samples --runtime onnx --onnx-path exports/dual_head_yolo11n.onnx --output-dir outputs/laptop_demo` |
| Run CPU speed/RAM/FLOPs comparison | `.venv/bin/python scripts/benchmark.py --mode compare --checkpoint checkpoints/unified_staged/best.pt --onnx-path exports/dual_head_yolo11n.onnx --source data/samples` |
| Evaluate test split (`--stress` optional) | `.venv/bin/python scripts/benchmark.py --mode eval --model-type unified --runtime onnx --onnx-path exports/dual_head_yolo11n.onnx --stress` |
| Evaluate end-to-end `CER`/`WER` | `.venv/bin/python scripts/benchmark.py --mode ocr_eval --ocr-gt <path/ground_truth_ocr.json> --runtime onnx --onnx-path exports/dual_head_yolo11n.onnx` |
| Run all automated tests | `.venv/bin/pytest` |
