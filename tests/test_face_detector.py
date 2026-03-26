"""测试人脸检测模块"""

import pytest
import numpy as np
import cv2

from dama.face_detector import FaceDetector, FaceRegion


class TestFaceRegion:
    """测试FaceRegion数据类"""

    def test_bbox_property(self):
        region = FaceRegion(x=10, y=20, width=100, height=150)
        assert region.bbox == (10, 20, 100, 150)

    def test_rect_property(self):
        region = FaceRegion(x=10, y=20, width=100, height=150)
        assert region.rect == (10, 20, 110, 170)

    def test_default_confidence(self):
        region = FaceRegion(x=0, y=0, width=10, height=10)
        assert region.confidence == 1.0


class TestFaceDetector:
    """测试FaceDetector类"""

    def test_detector_initialization(self):
        detector = FaceDetector()
        assert detector.cascade is not None
        assert not detector.cascade.empty()

    def test_detect_no_faces(self, sample_image):
        detector = FaceDetector()
        faces = detector.detect(sample_image)
        assert isinstance(faces, list)

    def test_detect_with_gray_image(self):
        gray_image = np.zeros((200, 200), dtype=np.uint8)
        detector = FaceDetector()
        faces = detector.detect(gray_image)
        assert isinstance(faces, list)

    def test_detect_with_parameters(self, sample_image):
        detector = FaceDetector()
        faces = detector.detect(
            sample_image,
            scale_factor=1.2,
            min_neighbors=3
        )
        assert isinstance(faces, list)

    def test_detect_with_padding(self, sample_image):
        detector = FaceDetector()
        faces = detector.detect_with_padding(sample_image, padding=0.3)
        assert isinstance(faces, list)

    def test_min_size_parameter(self):
        detector = FaceDetector(min_size=(50, 50))
        assert detector.min_size == (50, 50)

    def test_face_region_bounds(self, sample_image):
        detector = FaceDetector()
        faces = detector.detect_with_padding(sample_image, padding=0.5)
        h, w = sample_image.shape[:2]

        for face in faces:
            assert face.x >= 0
            assert face.y >= 0
            assert face.x + face.width <= w
            assert face.y + face.height <= h
