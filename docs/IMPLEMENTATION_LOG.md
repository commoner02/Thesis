# Implementation Log — Unified Assistive Vision Thesis (E1–E6)

Chronological engineering diary recording every file created/modified, installed package checks, design decisions, and verified test runs.

---

## Milestone 1 (Prompt 1) — Workspace Scaffold, Modular Interfaces & Living Docs

* **Date:** 2026-11-27
* **Environment Audited (before coding):**
  * OS / Python: Linux, `Python 3.12.16` (`.venv`)
  * `torch`: `2.15.0+cpu`, `torchvision`: `0.29.2+cpu`
  * `ultralytics`: `8.4.218`
  * `rapidocr-onnxruntime`: `1.4.4`
  * `onnxruntime`: `1.32.0`
  * `opencv-python`: `5.1.0.95`
  * `numpy`: `2.5.4`
  * `pytest`: `9.2.0` (installed into `.venv` for verification gates)
* **Workspace Transitions:**
  * Archived prior exploratory M1 scripts/samples (`unified_demo.py`, `sample.jpg`, `input-2.webp`, `output.jpg`, `ARCHITECTURE.md`) into `archive_m1/` while preserving `.venv/` and `yolo11n.pt`.
  * Initialized local Git repository (`main` branch, remote `origin` set to `https://github.com/commoner02/Thesis.git`, nothing pushed).
* **Files Created:**
  * `AGENT_RULES.md` — Locked project scope and engineering/scientific guardrails.
  * `.gitignore` & `pytest.ini` — Ignores `.venv/`, `data/`, model weights, and configures `pythonpath = .`.
  * `requirements.txt` & `requirements-pi5.txt` — Separates full training dependencies from PyTorch-free Raspberry Pi 5 runtime dependencies.
  * `configs/` — Created YAML templates: `dataset.yaml`, `e1_baselines.yaml`, `e2_unified_naive.yaml`, `e3_staged.yaml`, `e4_uncertainty.yaml`, `e5_gated.yaml`, `e6_pipeline.yaml`.
  * `src/interfaces.py` & package `__init__.py` tree (`src/data_prep`, `src/models`, `src/training`, `src/association`, `src/ocr`, `src/pipeline`, `src/evaluation`, `src/deployment`).
  * `docs/HOW_IT_WORKS.md`, `docs/IMPLEMENTATION_LOG.md`, `docs/EXPERIMENT_LEDGER.csv`.
  * `tests/test_interfaces.py`.
* **Design Choices:**
  * Factored shared bounding-box validation and geometric properties (`width`, `height`, `area`, `center`) into `_BBoxMixin` so `DetectionBox` and `TextRegionBox` reuse one validation path without duplicating logic.
  * Preserved exact positional constructor signatures requested in Prompt 1 while adding optional `text=None` and `ocr_conf=None` fields on `TextRegionBox` and allowing `obj: DetectionBox | None` on `AssociatedObject` so standalone wall signs (`obj=None`) can also be represented cleanly in E6.
  * Implemented `PassThroughFrameScheduler` as a concrete stub subclass of `BaseFrameScheduler` so future E7 adaptive frame skipping plugs in without touching core pipeline code.
* **Verification (Gate 1):**
  * Ran `.venv/bin/pytest tests/test_interfaces.py` -> **`4 passed in 0.18s`**:
    * `test_detection_and_text_box_geometry_and_validation` PASSED
    * `test_associated_object_and_frame_result_serialization` PASSED
    * `test_abstract_interfaces_cannot_be_instantiated_directly` PASSED
    * `test_concrete_swappable_stubs_and_passthrough_scheduler` PASSED


---

## Milestone 2 (Prompt 2) — Phase 1: Joint Dataset Pipeline & Audit Tool

* **Date:** 2026-11-27
* **Library Inspection (Guardrail #1):**
  * Inspected `rapidocr-onnxruntime 1.4.4`:
    * `RapidOCR.text_det(img: np.ndarray)` returns `(dt_boxes, elapse)` where `dt_boxes` is `(N, 4, 2)` or `None`.
    * `RapidOCR.__call__(img_content, use_det=..., use_cls=..., use_rec=...)` explicitly supports `use_det=False` (documented for Prompt 7).
  * Inspected `ultralytics 8.4.218` `YOLO('yolo11n.pt').names` (80 canonical COCO classes `0..79`, matching `configs/dataset.yaml`).
* **Workspace Changes:**
  * Removed temporary `archive_m1/` folder as requested.
  * Updated `configs/dataset.yaml` with `filter_boxes_to_subset: false`.
* **Files Created:**
  * `src/data_prep/yolo_io.py` — Shared `YoloBox`, canonical `COCO_NAMES`/`COCO_NAME_TO_ID`, YOLO `.txt` parser/writer, and polygon-to-YOLO box converter.
  * `src/data_prep/prepare_coco_subset.py` — Deterministic indoor COCO subset filter & `train`/`val`/`test` splitter writing `images/` + `labels_obj/` + `dataset_manifest.json`.
  * `src/data_prep/generate_text_pseudolabels.py` — Offline `RapidOCR.text_det` runner writing `labels_txt/` (`class_id=0`) and `pseudo_label_summary.json` (total images, images with text, total object/text boxes, `object_to_text_ratio`).
  * `src/data_prep/audit_viewer.py` — Side-by-side green/red visual audit generator + LabelImg/CVAT export (`classes.txt`, `obj.names`, `obj.data`, `train.txt`).
  * `src/data_prep/dataset_sanity.py` — Checks 1-to-1 stem alignment, image decoding, and `[0, 1]` bounding-box/class validity.
  * `tests/test_data_prep.py` — End-to-end test using 5 synthetic indoor scenes + 1 excluded scene running real `RapidOCR` detection.
* **Design Choices:**
  * Kept `labels_obj/` and `labels_txt/` strictly separated per image stem so `text_region` (`0`) never collides with COCO class `0` (`person`), and `labels_obj/` remains untouched during pseudo-labeling.
  * Defaulted `filter_boxes_to_subset: false` so every selected indoor image retains all native COCO boxes (`0..79`), avoiding false-negative penalties on Head A during Stage 2 co-training.
* **Verification (Gate 2):**
  * Ran `.venv/bin/pytest tests/test_interfaces.py tests/test_data_prep.py` -> **`5 passed in 2.29s`** (`test_full_phase1_pipeline_on_synthetic_images` verified subset filtering, bit-exact `labels_obj/` preservation, real `RapidOCR` text detection on synthetic images, side-by-side overlays, LabelImg/CVAT export, and `SanityReport` error catching).
