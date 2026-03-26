"""打码/模糊/覆盖处理模块"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Union
from enum import Enum
from dataclasses import dataclass


class MaskType(Enum):
    """打码类型枚举"""
    MOSAIC = "mosaic"
    BLUR = "blur"
    SOLID = "solid"
    PIXELATE = "pixelate"


@dataclass
class MaskRegion:
    """打码区域"""
    x: int
    y: int
    width: int
    height: int

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)


class Masker:
    """打码处理器"""

    def __init__(self, mask_type: MaskType = MaskType.MOSAIC, strength: int = 10):
        """
        初始化打码处理器

        Args:
            mask_type: 打码类型
            strength: 打码强度 (模糊核大小或马赛克块大小)
        """
        self.mask_type = mask_type
        self.strength = max(1, strength)

    def apply(self, image: np.ndarray, regions: List[MaskRegion]) -> np.ndarray:
        """
        对指定区域应用打码

        Args:
            image: 输入图片
            regions: 打码区域列表

        Returns:
            打码后的图片
        """
        result = image.copy()

        for region in regions:
            result = self._apply_to_region(result, region)

        return result

    def _apply_to_region(self, image: np.ndarray, region: MaskRegion) -> np.ndarray:
        """对单个区域应用打码"""
        h, w = image.shape[:2]
        x1 = max(0, region.x)
        y1 = max(0, region.y)
        x2 = min(w, region.x + region.width)
        y2 = min(h, region.y + region.height)

        if x2 <= x1 or y2 <= y1:
            return image

        roi = image[y1:y2, x1:x2]

        if self.mask_type == MaskType.MOSAIC:
            processed = self._mosaic(roi)
        elif self.mask_type == MaskType.BLUR:
            processed = self._blur(roi)
        elif self.mask_type == MaskType.SOLID:
            processed = self._solid(roi)
        elif self.mask_type == MaskType.PIXELATE:
            processed = self._pixelate(roi)
        else:
            processed = self._mosaic(roi)

        image[y1:y2, x1:x2] = processed
        return image

    def _mosaic(self, roi: np.ndarray) -> np.ndarray:
        """马赛克效果"""
        h, w = roi.shape[:2]
        block_size = max(1, self.strength)

        small = cv2.resize(roi, (max(1, w // block_size), max(1, h // block_size)), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    def _blur(self, roi: np.ndarray) -> np.ndarray:
        """高斯模糊"""
        kernel_size = self.strength * 2 + 1
        return cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)

    def _solid(self, roi: np.ndarray, color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
        """纯色覆盖"""
        return np.full_like(roi, color)

    def _pixelate(self, roi: np.ndarray) -> np.ndarray:
        """像素化效果"""
        return self._mosaic(roi)


class BlurProcessor:
    """模糊处理器"""

    def __init__(self, kernel_size: int = 31, sigma: float = 0):
        """
        初始化模糊处理器

        Args:
            kernel_size: 模糊核大小
            sigma: 高斯核标准差
        """
        self.kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        self.sigma = sigma

    def blur_region(self, image: np.ndarray, region: MaskRegion) -> np.ndarray:
        """对指定区域进行模糊"""
        h, w = image.shape[:2]
        x1 = max(0, region.x)
        y1 = max(0, region.y)
        x2 = min(w, region.x + region.width)
        y2 = min(h, region.y + region.height)

        if x2 <= x1 or y2 <= y1:
            return image

        roi = image[y1:y2, x1:x2]
        blurred = cv2.GaussianBlur(roi, (self.kernel_size, self.kernel_size), self.sigma)
        image[y1:y2, x1:x2] = blurred
        return image

    def blur_regions(self, image: np.ndarray, regions: List[MaskRegion]) -> np.ndarray:
        """对多个区域进行模糊"""
        result = image.copy()
        for region in regions:
            result = self.blur_region(result, region)
        return result

    def blur_full(self, image: np.ndarray) -> np.ndarray:
        """整图模糊"""
        return cv2.GaussianBlur(image, (self.kernel_size, self.kernel_size), self.sigma)


class OverlayProcessor:
    """覆盖处理器"""

    def __init__(self, color: Tuple[int, int, int] = (0, 0, 0), opacity: float = 1.0):
        """
        初始化覆盖处理器

        Args:
            color: 覆盖颜色 (BGR)
            opacity: 不透明度 (0.0-1.0)
        """
        self.color = color
        self.opacity = max(0.0, min(1.0, opacity))

    def overlay_region(self, image: np.ndarray, region: MaskRegion) -> np.ndarray:
        """对指定区域进行覆盖"""
        h, w = image.shape[:2]
        x1 = max(0, region.x)
        y1 = max(0, region.y)
        x2 = min(w, region.x + region.width)
        y2 = min(h, region.y + region.height)

        if x2 <= x1 or y2 <= y1:
            return image

        overlay = np.full((y2 - y1, x2 - x1, 3), self.color, dtype=np.uint8)
        roi = image[y1:y2, x1:x2]

        if self.opacity < 1.0:
            blended = cv2.addWeighted(roi, 1 - self.opacity, overlay, self.opacity, 0)
            image[y1:y2, x1:x2] = blended
        else:
            image[y1:y2, x1:x2] = overlay

        return image

    def overlay_regions(self, image: np.ndarray, regions: List[MaskRegion]) -> np.ndarray:
        """对多个区域进行覆盖"""
        result = image.copy()
        for region in regions:
            result = self.overlay_region(result, region)
        return result

    def overlay_with_image(self, image: np.ndarray, region: MaskRegion, overlay_img: np.ndarray) -> np.ndarray:
        """使用图片进行覆盖"""
        h, w = image.shape[:2]
        x1 = max(0, region.x)
        y1 = max(0, region.y)
        x2 = min(w, region.x + region.width)
        y2 = min(h, region.y + region.height)

        if x2 <= x1 or y2 <= y1:
            return image

        target_h, target_w = y2 - y1, x2 - x1
        resized_overlay = cv2.resize(overlay_img, (target_w, target_h))

        if self.opacity < 1.0:
            roi = image[y1:y2, x1:x2]
            blended = cv2.addWeighted(roi, 1 - self.opacity, resized_overlay, self.opacity, 0)
            image[y1:y2, x1:x2] = blended
        else:
            image[y1:y2, x1:x2] = resized_overlay

        return image
