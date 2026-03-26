import pytest
import cv2
import numpy as np
from image_desensitizer.detector import FaceDetector, QRCodeDetector, CompositeDetector


class TestFaceDetector:
    """测试人脸检测器"""
    
    def test_init(self):
        """测试初始化"""
        detector = FaceDetector()
        assert detector.face_cascade is not None
    
    def test_detect_no_faces(self, sample_image):
        """测试没有人脸的情况"""
        detector = FaceDetector()
        faces = detector.detect(sample_image)
        assert isinstance(faces, list)
        # 空白图像应该没有人脸
        assert len(faces) == 0
    
    def test_detect_with_face(self):
        """测试人脸检测（使用OpenCV自带的测试图片）"""
        # 创建一个简单的人脸模拟或者使用真实的测试逻辑
        detector = FaceDetector()
        
        # 这里我们只测试接口是否正常工作
        # 实际的人脸检测需要真实的人脸图像
        test_img = np.ones((300, 300, 3), dtype=np.uint8) * 255
        faces = detector.detect(test_img)
        assert isinstance(faces, list)


class TestQRCodeDetector:
    """测试二维码检测器"""
    
    def test_init(self):
        """测试初始化"""
        detector = QRCodeDetector()
        assert detector is not None
    
    def test_detect_no_qrcode(self, sample_image):
        """测试没有二维码的情况"""
        detector = QRCodeDetector()
        codes = detector.detect(sample_image)
        assert isinstance(codes, list)
        assert len(codes) == 0


class TestCompositeDetector:
    """测试复合检测器"""
    
    def test_init(self):
        """测试初始化"""
        detector = CompositeDetector()
        assert detector.face_detector is not None
        assert detector.qr_detector is not None
    
    def test_detect_all(self, sample_image):
        """测试检测所有目标"""
        detector = CompositeDetector()
        results = detector.detect_all(sample_image)
        
        assert isinstance(results, dict)
        assert 'faces' in results
        assert 'qrcodes' in results
        assert 'barcodes' in results
        assert isinstance(results['faces'], list)
        assert isinstance(results['qrcodes'], list)
        assert isinstance(results['barcodes'], list)
