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
