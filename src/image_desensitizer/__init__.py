"""图片自动化脱敏工具."""

__version__ = "0.1.0"

from .detector import FaceDetector, QRCodeDetector
from .processor import ImageProcessor
from .watermark import WatermarkProcessor
from .exceptions import (
    ImageDesensitizeError,
    CorruptedImageError,
    TransparentImageError,
    PermissionError,
)

__all__ = [
    "FaceDetector",
    "QRCodeDetector",
    "ImageProcessor",
    "WatermarkProcessor",
    "ImageDesensitizeError",
    "CorruptedImageError",
    "TransparentImageError",
    "PermissionError",
]
