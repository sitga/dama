"""图片处理模块 - 打码、模糊、覆盖."""

from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

from .detector import DetectionResult, DetectorPipeline
from .exceptions import DetectionError, ProcessingError
from .utils import create_blur, create_cover, create_mosaic, load_image_safe, save_image_safe


class BlurMethod(Enum):
    """模糊方法枚举."""

    MOSAIC = "mosaic"  # 马赛克
    GAUSSIAN = "gaussian"  # 高斯模糊
    SOLID = "solid"  # 纯色覆盖


class ImageProcessor:
    """图片处理器."""

    def __init__(
        self,
        detect_faces: bool = True,
        detect_qrcodes: bool = True,
        face_cascade_path: Optional[str] = None,
    ):
        """初始化图片处理器.

        Args:
            detect_faces: 是否启用人脸检测
            detect_qrcodes: 是否启用二维码检测
            face_cascade_path: 人脸检测器路径
        """
        self.detector = DetectorPipeline(
            detect_faces=detect_faces,
            detect_qrcodes=detect_qrcodes,
            face_cascade_path=face_cascade_path,
        )

    def process(
        self,
        image: Union[str, Path, np.ndarray],
        method: BlurMethod = BlurMethod.MOSAIC,
        output_path: Optional[Union[str, Path]] = None,
        face_method: Optional[BlurMethod] = None,
        qrcode_method: Optional[BlurMethod] = None,
        mosaic_block_size: int = 10,
        blur_kernel_size: int = 51,
        solid_color: Tuple[int, int, int] = (0, 0, 0),
        padding: int = 0,
        min_confidence: float = 0.5,
    ) -> Tuple[np.ndarray, List[DetectionResult]]:
        """处理图片,检测并脱敏敏感信息.

        Args:
            image: 输入图片
            method: 默认脱敏方法
            output_path: 输出路径 (可选)
            face_method: 人脸专用脱敏方法 (可选)
            qrcode_method: 二维码专用脱敏方法 (可选)
            mosaic_block_size: 马赛克块大小
            blur_kernel_size: 高斯模糊核大小
            solid_color: 纯色覆盖颜色 (BGR)
            padding: 检测框扩展像素
            min_confidence: 最小置信度阈值

        Returns:
            (处理后的图片, 检测结果列表)
        """
        # 加载图片
        try:
            img_array = load_image_safe(image)
        except Exception as e:
            raise ProcessingError(f"无法加载图片: {e}")

        # 检测
        try:
            detections = self.detector.detect(img_array)
        except DetectionError as e:
            raise ProcessingError(f"检测失败: {e}")

        # 过滤低置信度
        detections = [d for d in detections if d.confidence >= min_confidence]

        # 应用脱敏
        result = img_array.copy()
        for detection in detections:
            result = self._apply_blur(
                result,
                detection,
                method,
                face_method,
                qrcode_method,
                mosaic_block_size,
                blur_kernel_size,
                solid_color,
                padding,
            )

        # 保存结果
        if output_path is not None:
            save_image_safe(result, output_path)

        return result, detections

    def _apply_blur(
        self,
        image: np.ndarray,
        detection: DetectionResult,
        default_method: BlurMethod,
        face_method: Optional[BlurMethod],
        qrcode_method: Optional[BlurMethod],
        mosaic_block_size: int,
        blur_kernel_size: int,
        solid_color: Tuple[int, int, int],
        padding: int,
    ) -> np.ndarray:
        """应用脱敏效果."""
        x, y, w, h = detection.bbox

        # 应用padding
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = w + 2 * padding
        h = h + 2 * padding

        # 选择方法
        if detection.label == "face" and face_method is not None:
            method = face_method
        elif detection.label in ("qrcode", "barcode") and qrcode_method is not None:
            method = qrcode_method
        else:
            method = default_method

        # 应用效果
        if method == BlurMethod.MOSAIC:
            return create_mosaic(image, x, y, w, h, mosaic_block_size)
        elif method == BlurMethod.GAUSSIAN:
            return create_blur(image, x, y, w, h, blur_kernel_size)
        elif method == BlurMethod.SOLID:
            return create_cover(image, x, y, w, h, solid_color)
        else:
            return create_mosaic(image, x, y, w, h, mosaic_block_size)

    def process_batch(
        self,
        input_paths: List[Union[str, Path]],
        output_dir: Union[str, Path],
        method: BlurMethod = BlurMethod.MOSAIC,
        **kwargs,
    ) -> List[Tuple[Path, List[DetectionResult]]]:
        """批量处理图片.

        Args:
            input_paths: 输入图片路径列表
            output_dir: 输出目录
            method: 脱敏方法
            **kwargs: 其他process参数

        Returns:
            处理结果列表 [(输出路径, 检测结果), ...]
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = []
        for input_path in input_paths:
            input_path = Path(input_path)
            if not input_path.exists():
                continue

            output_path = output_dir / input_path.name

            try:
                _, detections = self.process(
                    input_path,
                    method=method,
                    output_path=output_path,
                    **kwargs,
                )
                results.append((output_path, detections))
            except Exception:
                # 批量处理时跳过失败的文件
                continue

        return results

    def preview_detections(
        self,
        image: Union[str, Path, np.ndarray],
        output_path: Optional[Union[str, Path]] = None,
        min_confidence: float = 0.5,
    ) -> np.ndarray:
        """预览检测结果 (绘制检测框).

        Args:
            image: 输入图片
            output_path: 输出路径 (可选)
            min_confidence: 最小置信度阈值

        Returns:
            带检测框的图片
        """
        try:
            img_array = load_image_safe(image)
        except Exception as e:
            raise ProcessingError(f"无法加载图片: {e}")

        try:
            detections = self.detector.detect(img_array)
        except DetectionError as e:
            raise ProcessingError(f"检测失败: {e}")

        result = img_array.copy()

        colors = {
            "face": (0, 255, 0),  # 绿色
            "qrcode": (255, 0, 0),  # 蓝色
            "barcode": (0, 0, 255),  # 红色
        }

        for detection in detections:
            if detection.confidence < min_confidence:
                continue

            x, y, w, h = detection.bbox
            color = colors.get(detection.label, (128, 128, 128))

            # 绘制矩形框
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)

            # 绘制标签
            label = f"{detection.label}: {detection.confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_y = max(y, label_size[1] + 10)

            cv2.rectangle(
                result,
                (x, label_y - label_size[1] - 4),
                (x + label_size[0], label_y + 4),
                color,
                -1,
            )
            cv2.putText(
                result,
                label,
                (x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        if output_path is not None:
            save_image_safe(result, output_path)

        return result
