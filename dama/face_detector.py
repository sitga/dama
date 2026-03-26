"""人脸检测模块"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class FaceRegion:
    """人脸区域数据类"""
    x: int
    y: int
    width: int
    height: int
    confidence: float = 1.0

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """返回边界框 (x, y, w, h)"""
        return (self.x, self.y, self.width, self.height)

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        """返回矩形 (x1, y1, x2, y2)"""
        return (self.x, self.y, self.x + self.width, self.y + self.height)


class FaceDetector:
    """人脸检测器"""

    def __init__(self, cascade_path: Optional[str] = None, min_size: Tuple[int, int] = (30, 30)):
        self.min_size = min_size
        if cascade_path:
            self.cascade = cv2.CascadeClassifier(cascade_path)
        else:
            self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        if self.cascade.empty():
            raise RuntimeError("无法加载人脸检测模型")

    def detect(self, image: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 5) -> List[FaceRegion]:
        """
        检测图片中的人脸

        Args:
            image: 输入图片 (BGR格式)
            scale_factor: 缩放因子
            min_neighbors: 最小邻居数

        Returns:
            人脸区域列表
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        return [FaceRegion(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]

    def detect_with_padding(self, image: np.ndarray, padding: float = 0.2, **kwargs) -> List[FaceRegion]:
        """
        检测人脸并添加padding

        Args:
            image: 输入图片
            padding: padding比例
            **kwargs: detect方法的参数

        Returns:
            带padding的人脸区域列表
        """
        faces = self.detect(image, **kwargs)
        padded_faces = []

        for face in faces:
            pad_w = int(face.width * padding)
            pad_h = int(face.height * padding)

            h, w = image.shape[:2]

            new_x = max(0, face.x - pad_w)
            new_y = max(0, face.y - pad_h)
            new_w = min(w - new_x, face.width + 2 * pad_w)
            new_h = min(h - new_y, face.height + 2 * pad_h)

            padded_faces.append(FaceRegion(new_x, new_y, new_w, new_h, face.confidence))

        return padded_faces
