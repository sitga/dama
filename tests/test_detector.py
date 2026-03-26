"""检测模块测试."""

import numpy as np
import pytest

from image_desensitizer.detector import (
    DetectionResult,
    DetectorPipeline,
    FaceDetector,
    QRCodeDetector,
)
from image_desensitizer.exceptions import CorruptedImageError, DetectionError, PermissionError


class TestDetectionResult:
    """测试检测结果数据类."""

    def test_detection_result_creation(self):
        """测试创建检测结果."""
        result = DetectionResult(bbox=(10, 20, 100, 200), confidence=0.95, label="face")
        assert result.bbox == (10, 20, 100, 200)
        assert result.confidence == 0.95
        assert result.label == "face"


class TestFaceDetector:
    """测试人脸检测器."""

    def test_detector_initialization(self):
        """测试检测器初始化."""
        detector = FaceDetector()
        assert detector.face_cascade is not None

    def test_detector_invalid_cascade(self):
        """测试无效级联文件."""
        with pytest.raises(DetectionError):
            FaceDetector(cascade_path="/invalid/path.xml")

    def test_detect_from_array(self, sample_image_array):
        """测试从数组检测."""
        detector = FaceDetector()
        results = detector.detect(sample_image_array)
        # 随机图片可能检测不到人脸,但不应该报错
        assert isinstance(results, list)

    def test_detect_from_path(self, sample_face_image_path):
        """测试从路径检测."""
        detector = FaceDetector()
        results = detector.detect(sample_face_image_path)
        assert isinstance(results, list)

    def test_detect_corrupted_image(self, corrupted_image_path):
        """测试检测损坏图片."""
        detector = FaceDetector()
        with pytest.raises(CorruptedImageError):
            detector.detect(corrupted_image_path)

    def test_detect_nonexistent_file(self, temp_dir):
        """测试检测不存在的文件."""
        detector = FaceDetector()
        with pytest.raises(CorruptedImageError):
            detector.detect(temp_dir / "nonexistent.jpg")

    def test_confidence_estimation(self, sample_image_array):
        """测试置信度估算."""
        detector = FaceDetector()
        # 使用私有方法测试
        gray = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        confidence = detector._estimate_confidence(gray, 10, 10, 50, 50)
        assert 0 <= confidence <= 1

    def test_confidence_empty_roi(self, sample_image_array):
        """测试空ROI的置信度."""
        detector = FaceDetector()
        gray = np.zeros((100, 100), dtype=np.uint8)
        confidence = detector._estimate_confidence(gray, 0, 0, 0, 0)
        assert confidence == 0.0


class TestQRCodeDetector:
    """测试二维码检测器."""

    def test_detector_initialization(self):
        """测试检测器初始化."""
        detector = QRCodeDetector()
        assert detector.cv_detector is not None

    def test_detect_from_array(self, sample_image_array):
        """测试从数组检测."""
        detector = QRCodeDetector()
        results = detector.detect(sample_image_array)
        assert isinstance(results, list)

    def test_detect_qrcode(self, sample_qrcode_path):
        """测试检测二维码."""
        detector = QRCodeDetector()
        results = detector.detect(sample_qrcode_path)
        assert isinstance(results, list)
        # 应该能检测到二维码
        assert len(results) > 0
        assert any(r.label == "qrcode" for r in results)

    def test_detect_corrupted_image(self, corrupted_image_path):
        """测试检测损坏图片."""
        detector = QRCodeDetector()
        with pytest.raises(CorruptedImageError):
            detector.detect(corrupted_image_path)

    def test_points_to_bbox(self, sample_image_array):
        """测试点转边界框."""
        detector = QRCodeDetector()
        points = np.array([[10, 20], [100, 20], [100, 150], [10, 150]], dtype=np.float32)
        bbox = detector._points_to_bbox(points)
        assert bbox == (10, 20, 90, 130)

    def test_classify_barcode(self, sample_image_array):
        """测试条码分类."""
        detector = QRCodeDetector()
        assert detector._classify_barcode("QRCODE") == "qrcode"
        assert detector._classify_barcode("MICROQR") == "qrcode"
        assert detector._classify_barcode("CODE128") == "barcode"
        assert detector._classify_barcode("EAN13") == "barcode"

    def test_is_duplicate(self, sample_image_array):
        """测试重复检测判断."""
        detector = QRCodeDetector()
        existing = [
            DetectionResult(bbox=(10, 10, 50, 50), confidence=0.9, label="qrcode")
        ]
        # 重叠的框
        assert detector._is_duplicate((20, 20, 50, 50), existing, threshold=0.3) is True
        # 不重叠的框
        assert detector._is_duplicate((200, 200, 50, 50), existing, threshold=0.3) is False


class TestDetectorPipeline:
    """测试检测管道."""

    def test_pipeline_initialization(self):
        """测试管道初始化."""
        pipeline = DetectorPipeline(detect_faces=True, detect_qrcodes=True)
        assert len(pipeline.detectors) == 2

    def test_pipeline_faces_only(self):
        """测试仅人脸检测."""
        pipeline = DetectorPipeline(detect_faces=True, detect_qrcodes=False)
        assert len(pipeline.detectors) == 1
        assert pipeline.detectors[0][0] == "face"

    def test_pipeline_qrcodes_only(self):
        """测试仅二维码检测."""
        pipeline = DetectorPipeline(detect_faces=False, detect_qrcodes=True)
        assert len(pipeline.detectors) == 1
        assert pipeline.detectors[0][0] == "qrcode"

    def test_pipeline_no_detectors(self):
        """测试无检测器."""
        pipeline = DetectorPipeline(detect_faces=False, detect_qrcodes=False)
        assert len(pipeline.detectors) == 0

    def test_detect(self, sample_image_array):
        """测试综合检测."""
        pipeline = DetectorPipeline()
        results = pipeline.detect(sample_image_array)
        assert isinstance(results, list)

    def test_detect_from_path(self, sample_qrcode_path):
        """测试从路径检测."""
        pipeline = DetectorPipeline()
        results = pipeline.detect(sample_qrcode_path)
        assert isinstance(results, list)
