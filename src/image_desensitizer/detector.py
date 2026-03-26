"""检测模块 - 人脸、二维码、条形码检测."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from pyzbar.pyzbar import decode

from .exceptions import CorruptedImageError, DetectionError, PermissionError
from .utils import load_image_safe


@dataclass
class DetectionResult:
    """检测结果数据类."""

    bbox: Tuple[int, int, int, int]  # (x, y, width, height)
    confidence: float
    label: str


class FaceDetector:
    """人脸检测器."""

    def __init__(self, cascade_path: Optional[str] = None):
        """初始化人脸检测器.

        Args:
            cascade_path: Haar级联分类器路径,默认使用OpenCV内置的
        """
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

        if not os.path.exists(cascade_path):
            raise DetectionError(f"级联分类器文件不存在: {cascade_path}")

        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise DetectionError("无法加载级联分类器")

    def detect(
        self,
        image: Union[str, Path, np.ndarray],
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: Tuple[int, int] = (30, 30),
    ) -> List[DetectionResult]:
        """检测人脸.

        Args:
            image: 图片路径或numpy数组
            scale_factor: 每次图像尺寸减小的比例
            min_neighbors: 每个候选矩形应保留的最小邻居数
            min_size: 最小检测窗口大小

        Returns:
            检测结果列表
        """
        try:
            img_array = load_image_safe(image)
        except (CorruptedImageError, PermissionError):
            raise
        except Exception as e:
            raise DetectionError(f"加载图片失败: {e}")

        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
        )

        results = []
        for (x, y, w, h) in faces:
            confidence = self._estimate_confidence(gray, x, y, w, h)
            results.append(DetectionResult(bbox=(x, y, w, h), confidence=confidence, label="face"))

        return results

    def _estimate_confidence(self, gray: np.ndarray, x: int, y: int, w: int, h: int) -> float:
        """估算检测置信度.

        基于局部对比度和边缘特征估算
        """
        face_roi = gray[y : y + h, x : x + w]
        if face_roi.size == 0:
            return 0.0

        # 计算局部标准差作为质量指标
        std_dev = np.std(face_roi)
        confidence = min(std_dev / 50.0, 1.0)

        return round(confidence, 2)


class QRCodeDetector:
    """二维码/条形码检测器."""

    def __init__(self):
        """初始化二维码检测器."""
        self.cv_detector = cv2.QRCodeDetector()

    def detect(
        self,
        image: Union[str, Path, np.ndarray],
        detect_barcodes: bool = True,
    ) -> List[DetectionResult]:
        """检测二维码和条形码.

        Args:
            image: 图片路径或numpy数组
            detect_barcodes: 是否同时检测条形码

        Returns:
            检测结果列表
        """
        try:
            img_array = load_image_safe(image)
        except (CorruptedImageError, PermissionError):
            raise
        except Exception as e:
            raise DetectionError(f"加载图片失败: {e}")

        results = []

        # OpenCV QRCode检测
        ret, decoded_info, points, _ = self.cv_detector.detectAndDecodeMulti(img_array)

        if ret and points is not None:
            for i, point_set in enumerate(points):
                if point_set is not None:
                    bbox = self._points_to_bbox(point_set)
                    label = "qrcode"
                    info = decoded_info[i] if i < len(decoded_info) else ""
                    confidence = 0.9 if info else 0.7
                    results.append(DetectionResult(bbox=bbox, confidence=confidence, label=label))

        # pyzbar 检测 (支持条形码和更多二维码格式)
        if detect_barcodes:
            try:
                barcodes = decode(img_array)
                for barcode in barcodes:
                    bbox = self._barcode_rect_to_bbox(barcode.rect)
                    label = self._classify_barcode(barcode.type)
                    # 避免重复检测
                    if not self._is_duplicate(bbox, results):
                        results.append(DetectionResult(bbox=bbox, confidence=0.85, label=label))
            except Exception as e:
                # pyzbar 可能失败,但不影响其他检测
                pass

        return results

    def _points_to_bbox(self, points: np.ndarray) -> Tuple[int, int, int, int]:
        """将检测点转换为边界框."""
        points = points.reshape(-1, 2)
        x_min, y_min = np.min(points, axis=0)
        x_max, y_max = np.max(points, axis=0)
        return (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))

    def _barcode_rect_to_bbox(
        self, rect
    ) -> Tuple[int, int, int, int]:
        """将pyzbar的rect转换为bbox."""
        return (rect.left, rect.top, rect.width, rect.height)

    def _classify_barcode(self, barcode_type: str) -> str:
        """分类条码类型."""
        qrcode_types = ["QRCODE", "MICROQR"]
        if barcode_type.upper() in qrcode_types:
            return "qrcode"
        return "barcode"

    def _is_duplicate(
        self, bbox: Tuple[int, int, int, int], existing: List[DetectionResult], threshold: float = 0.5
    ) -> bool:
        """检查是否是重复检测."""
        x1, y1, w1, h1 = bbox
        area1 = w1 * h1

        for result in existing:
            x2, y2, w2, h2 = result.bbox
            area2 = w2 * h2

            # 计算IoU
            xi = max(x1, x2)
            yi = max(y1, y2)
            wi = min(x1 + w1, x2 + w2) - xi
            hi = min(y1 + h1, y2 + h2) - yi

            if wi > 0 and hi > 0:
                intersection = wi * hi
                union = area1 + area2 - intersection
                iou = intersection / union if union > 0 else 0
                if iou > threshold:
                    return True

        return False


class DetectorPipeline:
    """检测管道 - 组合多种检测器."""

    def __init__(
        self,
        detect_faces: bool = True,
        detect_qrcodes: bool = True,
        face_cascade_path: Optional[str] = None,
    ):
        """初始化检测管道.

        Args:
            detect_faces: 是否启用人脸检测
            detect_qrcodes: 是否启用二维码检测
            face_cascade_path: 人脸检测器路径
        """
        self.detectors = []

        if detect_faces:
            self.detectors.append(("face", FaceDetector(face_cascade_path)))

        if detect_qrcodes:
            self.detectors.append(("qrcode", QRCodeDetector()))

    def detect(self, image: Union[str, Path, np.ndarray]) -> List[DetectionResult]:
        """使用所有启用的检测器进行检测.

        Args:
            image: 图片路径或numpy数组

        Returns:
            合并的检测结果列表
        """
        all_results = []

        for name, detector in self.detectors:
            try:
                results = detector.detect(image)
                all_results.extend(results)
            except DetectionError:
                # 单个检测器失败不影响其他
                continue

        return all_results
