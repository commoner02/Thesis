"""Unit tests for core dataclasses, validation, and abstract interfaces."""

import numpy as np
import pytest

from src.interfaces import (
    AssociatedObject,
    BaseAssociationEngine,
    BaseDualHeadDetector,
    BaseFrameScheduler,
    BaseTextRecognizer,
    DetectionBox,
    FrameResult,
    PassThroughFrameScheduler,
    TextRegionBox,
)


def test_detection_and_text_box_geometry_and_validation() -> None:
    obj = DetectionBox((10.0, 20.0, 110.0, 220.0), 0.92, 0, "person")
    assert obj.width == pytest.approx(100.0)
    assert obj.height == pytest.approx(200.0)
    assert obj.area == pytest.approx(20000.0)
    assert obj.center == pytest.approx((60.0, 120.0))

    txt = TextRegionBox((30.0, 40.0, 90.0, 70.0), 0.85)
    assert txt.width == pytest.approx(60.0)
    assert txt.height == pytest.approx(30.0)
    assert txt.text is None
    assert txt.ocr_conf is None

    with pytest.raises(ValueError):
        DetectionBox((100.0, 20.0, 50.0, 220.0), 0.9, 0, "person")
    with pytest.raises(ValueError):
        TextRegionBox((0.0, 0.0, 10.0, 10.0), 1.5)
    with pytest.raises(ValueError):
        DetectionBox((0.0, 0.0, 10.0, 10.0), 0.5, -1, "invalid")


def test_associated_object_and_frame_result_serialization() -> None:
    obj = DetectionBox((0.0, 0.0, 50.0, 100.0), 0.88, 56, "chair")
    txt = TextRegionBox((10.0, 10.0, 40.0, 25.0), 0.77, text="RESERVED", ocr_conf=0.95)
    assoc = AssociatedObject(obj, [txt], 0.91, "Center")

    frame_res = FrameResult(
        frame_id=7,
        objects=[obj],
        text_regions=[txt],
        associations=[assoc],
        timings_ms={"detector": 42.5, "ocr": 8.1},
    )
    serialized = frame_res.to_dict()
    assert serialized["frame_id"] == 7
    assert serialized["associations"][0]["zone"] == "Center"
    assert serialized["associations"][0]["linked_texts"][0]["text"] == "RESERVED"
    assert serialized["timings_ms"]["detector"] == pytest.approx(42.5)

    with pytest.raises(ValueError):
        AssociatedObject(obj, [txt], 0.5, "Top")  # type: ignore[arg-type]


def test_abstract_interfaces_cannot_be_instantiated_directly() -> None:
    for abc_cls in (
        BaseDualHeadDetector,
        BaseAssociationEngine,
        BaseTextRecognizer,
        BaseFrameScheduler,
    ):
        with pytest.raises(TypeError):
            abc_cls()  # type: ignore[abstract]


def test_concrete_swappable_stubs_and_passthrough_scheduler() -> None:
    class DummyDetector(BaseDualHeadDetector):
        @property
        def runtime_name(self) -> str:
            return "dummy"

        def detect(
            self, frame_bgr: np.ndarray
        ) -> tuple[list[DetectionBox], list[TextRegionBox]]:
            return (
                [DetectionBox((0.0, 0.0, 20.0, 20.0), 0.9, 0, "person")],
                [TextRegionBox((2.0, 2.0, 18.0, 10.0), 0.8)],
            )

    class DummyAssociator(BaseAssociationEngine):
        def associate(
            self,
            objects: list[DetectionBox],
            text_regions: list[TextRegionBox],
            frame_shape: tuple[int, int],
        ) -> list[AssociatedObject]:
            return [AssociatedObject(objects[0], text_regions, 0.95, "Left")]

    class DummyRecognizer(BaseTextRecognizer):
        @property
        def engine_name(self) -> str:
            return "dummy_ocr"

        def recognize_crop(self, crop_bgr: np.ndarray) -> tuple[str, float] | None:
            return ("EXIT", 0.99) if crop_bgr.size > 0 else None

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    scheduler = PassThroughFrameScheduler()
    assert scheduler.should_process(0, frame) is True

    detector = DummyDetector()
    associator = DummyAssociator()
    recognizer = DummyRecognizer()

    objs, txts = detector.detect(frame)
    assocs = associator.associate(objs, txts, frame.shape[:2])
    text_out = recognizer.recognize_crop(frame[:20, :20])

    assert detector.runtime_name == "dummy"
    assert recognizer.engine_name == "dummy_ocr"
    assert len(assocs) == 1
    assert text_out == ("EXIT", 0.99)
