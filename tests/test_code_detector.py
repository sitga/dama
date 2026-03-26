"""测试二维码/条形码检测模块"""

import pytest
import numpy as np

from dama.code_detector import CodeDetector, CodeRegion, CodeType


class TestCodeRegion:
    """测试CodeRegion数据类"""

    def test_bbox_property(self):
        region = CodeRegion(x=10, y=20, width=100, height=100, code_type=CodeType.QR_CODE)
        assert region.bbox == (10, 20, 100, 100)

    def test_rect_property(self):
        region = CodeRegion(x=10, y=20, width=100, height=100, code_type=CodeType.QR_CODE)
        assert region.rect == (10, 20, 110, 120)

    def test_default_values(self):
        region = CodeRegion(x=0, y=0, width=10, height=10, code_type=CodeType.UNKNOWN)
        assert region.data is None
        assert region.confidence == 1.0


class TestCodeDetector:
    """测试CodeDetector类"""

    def test_detector_initialization(self):
        detector = CodeDetector()
        assert detector.qr_detector is not None

    def test_detect_empty_image(self, sample_image):
        detector = CodeDetector(use_pyzbar=False)
        codes = detector.detect(sample_image)
        assert isinstance(codes, list)

    def test_detect_qr_only(self, sample_image):
        detector = CodeDetector()
        codes = detector.detect_qr_only(sample_image)
        assert isinstance(codes, list)
        for code in codes:
            assert code.code_type == CodeType.QR_CODE

    def test_detect_barcode_only(self, sample_image):
        detector = CodeDetector()
        codes = detector.detect_barcode_only(sample_image)
        assert isinstance(codes, list)
        for code in codes:
            assert code.code_type == CodeType.BARCODE

    def test_iou_calculation(self):
        box1 = CodeRegion(x=0, y=0, width=100, height=100, code_type=CodeType.QR_CODE)
        box2 = CodeRegion(x=50, y=50, width=100, height=100, code_type=CodeType.QR_CODE)

        iou = CodeDetector._iou(box1, box2)
        assert 0 < iou < 1

    def test_iou_no_overlap(self):
        box1 = CodeRegion(x=0, y=0, width=50, height=50, code_type=CodeType.QR_CODE)
        box2 = CodeRegion(x=100, y=100, width=50, height=50, code_type=CodeType.QR_CODE)

        iou = CodeDetector._iou(box1, box2)
        assert iou == 0.0

    def test_iou_complete_overlap(self):
        box1 = CodeRegion(x=0, y=0, width=100, height=100, code_type=CodeType.QR_CODE)
        box2 = CodeRegion(x=0, y=0, width=100, height=100, code_type=CodeType.QR_CODE)

        iou = CodeDetector._iou(box1, box2)
        assert iou == 1.0

    def test_remove_duplicates(self):
        detector = CodeDetector()

        codes = [
            CodeRegion(x=0, y=0, width=100, height=100, code_type=CodeType.QR_CODE),
            CodeRegion(x=5, y=5, width=100, height=100, code_type=CodeType.QR_CODE),
            CodeRegion(x=200, y=200, width=100, height=100, code_type=CodeType.QR_CODE),
        ]

        unique = detector._remove_duplicates(codes, threshold=0.5)
        assert len(unique) < len(codes)
