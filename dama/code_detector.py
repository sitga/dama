"""二维码/条形码检测模块"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

try:
    from pyzbar import pyzbar
    from pyzbar.pyzbar import ZBarSymbol
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False


class CodeType(Enum):
    """码类型枚举"""
    QR_CODE = "QR_CODE"
    BARCODE = "BARCODE"
    UNKNOWN = "UNKNOWN"


@dataclass
class CodeRegion:
    """码区域数据类"""
    x: int
    y: int
    width: int
    height: int
    code_type: CodeType
    data: Optional[str] = None
    confidence: float = 1.0

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """返回边界框 (x, y, w, h)"""
        return (self.x, self.y, self.width, self.height)

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        """返回矩形 (x1, y1, x2, y2)"""
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    @property
    def polygon(self) -> Optional[List[Tuple[int, int]]]:
        """返回多边形顶点"""
        return None


@dataclass
class CodeRegionWithPolygon(CodeRegion):
    """带多边形信息的码区域"""
    polygon_points: Optional[List[Tuple[int, int]]] = None

    @property
    def polygon(self) -> Optional[List[Tuple[int, int]]]:
        return self.polygon_points


class CodeDetector:
    """二维码/条形码检测器"""

    def __init__(self, use_pyzbar: bool = True):
        """
        初始化检测器

        Args:
            use_pyzbar: 是否使用pyzbar库
        """
        self.use_pyzbar = use_pyzbar and PYZBAR_AVAILABLE
        self.qr_detector = cv2.QRCodeDetector()

    def detect(self, image: np.ndarray) -> List[CodeRegion]:
        """
        检测图片中的二维码和条形码

        Args:
            image: 输入图片 (BGR格式)

        Returns:
            码区域列表
        """
        codes = []

        if self.use_pyzbar:
            codes.extend(self._detect_with_pyzbar(image))

        codes.extend(self._detect_with_opencv(image))

        return self._remove_duplicates(codes)

    def _detect_with_pyzbar(self, image: np.ndarray) -> List[CodeRegion]:
        """使用pyzbar检测"""
        if not PYZBAR_AVAILABLE:
            return []

        codes = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        decoded_objects = pyzbar.decode(gray)

        for obj in decoded_objects:
            points = obj.polygon
            if len(points) >= 4:
                x_coords = [p.x for p in points]
                y_coords = [p.y for p in points]
                x, y = min(x_coords), min(y_coords)
                w, h = max(x_coords) - x, max(y_coords) - y

                code_type = CodeType.QR_CODE if obj.type == 'QRCODE' else CodeType.BARCODE

                codes.append(CodeRegionWithPolygon(
                    x=int(x),
                    y=int(y),
                    width=int(w),
                    height=int(h),
                    code_type=code_type,
                    data=obj.data.decode('utf-8', errors='ignore'),
                    polygon_points=[(int(p.x), int(p.y)) for p in points]
                ))

        return codes

    def _detect_with_opencv(self, image: np.ndarray) -> List[CodeRegion]:
        """使用OpenCV检测二维码"""
        codes = []

        data, bbox, _ = self.qr_detector.detectAndDecode(image)

        if bbox is not None and len(bbox) > 0:
            bbox = bbox[0]
            x_coords = [int(p[0]) for p in bbox]
            y_coords = [int(p[1]) for p in bbox]
            x, y = min(x_coords), min(y_coords)
            w, h = max(x_coords) - x, max(y_coords) - y

            codes.append(CodeRegionWithPolygon(
                x=x,
                y=y,
                width=w,
                height=h,
                code_type=CodeType.QR_CODE,
                data=data if data else None,
                polygon_points=[(int(p[0]), int(p[1])) for p in bbox]
            ))

        return codes

    def _remove_duplicates(self, codes: List[CodeRegion], threshold: float = 0.5) -> List[CodeRegion]:
        """移除重复检测"""
        if len(codes) <= 1:
            return codes

        unique_codes = []
        for code in codes:
            is_duplicate = False
            for existing in unique_codes:
                if self._iou(code, existing) > threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_codes.append(code)

        return unique_codes

    @staticmethod
    def _iou(box1: CodeRegion, box2: CodeRegion) -> float:
        """计算两个区域的IoU"""
        x1 = max(box1.x, box2.x)
        y1 = max(box1.y, box2.y)
        x2 = min(box1.x + box1.width, box2.x + box2.width)
        y2 = min(box1.y + box1.height, box2.y + box2.height)

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = box1.width * box1.height
        area2 = box2.width * box2.height
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def detect_qr_only(self, image: np.ndarray) -> List[CodeRegion]:
        """仅检测二维码"""
        codes = self.detect(image)
        return [c for c in codes if c.code_type == CodeType.QR_CODE]

    def detect_barcode_only(self, image: np.ndarray) -> List[CodeRegion]:
        """仅检测条形码"""
        codes = self.detect(image)
        return [c for c in codes if c.code_type == CodeType.BARCODE]
