"""批量处理模块"""

import cv2
import numpy as np
import os
from typing import List, Optional, Callable, Dict, Any
from dataclasses import dataclass, field
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

from .image_loader import ImageLoader
from .face_detector import FaceDetector, FaceRegion
from .code_detector import CodeDetector, CodeRegion
from .masker import Masker, MaskRegion, MaskType, BlurProcessor, OverlayProcessor
from .watermark import WatermarkProcessor, WatermarkPosition
from .exceptions import DamaError, ImageCorruptedError, PermissionDeniedError


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ProcessingResult:
    """处理结果"""
    input_path: str
    output_path: Optional[str] = None
    success: bool = True
    error: Optional[str] = None
    faces_detected: int = 0
    codes_detected: int = 0
    processing_time: float = 0.0


@dataclass
class ProcessingConfig:
    """处理配置"""
    detect_faces: bool = True
    detect_codes: bool = True
    mask_faces: bool = True
    mask_codes: bool = True
    mask_type: MaskType = MaskType.MOSAIC
    mask_strength: int = 10
    add_watermark: bool = False
    watermark_text: Optional[str] = None
    watermark_image: Optional[str] = None
    watermark_opacity: float = 0.5
    watermark_position: WatermarkPosition = WatermarkPosition.BOTTOM_RIGHT
    output_format: str = "jpg"
    output_quality: int = 95
    output_suffix: str = "_masked"
    handle_transparent: bool = True
    face_padding: float = 0.2
    num_workers: int = 4


class BatchProcessor:
    """批量处理器"""

    def __init__(self, config: Optional[ProcessingConfig] = None):
        self.config = config or ProcessingConfig()
        self.face_detector = FaceDetector() if self.config.detect_faces else None
        self.code_detector = CodeDetector() if self.config.detect_codes else None
        self.masker = Masker(self.config.mask_type, self.config.mask_strength)
        self.watermark_processor = WatermarkProcessor(
            opacity=self.config.watermark_opacity,
            position=self.config.watermark_position
        )

    def process_single(self, input_path: str, output_path: Optional[str] = None) -> ProcessingResult:
        """
        处理单个图片

        Args:
            input_path: 输入路径
            output_path: 输出路径

        Returns:
            处理结果
        """
        import time
        start_time = time.time()

        result = ProcessingResult(input_path=input_path)

        try:
            image = ImageLoader.load(input_path, self.config.handle_transparent)

            mask_regions: List[MaskRegion] = []

            if self.config.detect_faces and self.face_detector:
                faces = self.face_detector.detect_with_padding(
                    image, padding=self.config.face_padding
                )
                result.faces_detected = len(faces)

                if self.config.mask_faces:
                    mask_regions.extend([
                        MaskRegion(f.x, f.y, f.width, f.height) for f in faces
                    ])

            if self.config.detect_codes and self.code_detector:
                codes = self.code_detector.detect(image)
                result.codes_detected = len(codes)

                if self.config.mask_codes:
                    mask_regions.extend([
                        MaskRegion(c.x, c.y, c.width, c.height) for c in codes
                    ])

            if mask_regions:
                image = self.masker.apply(image, mask_regions)

            if self.config.add_watermark:
                if self.config.watermark_text:
                    image = self.watermark_processor.add_text_watermark(
                        image, self.config.watermark_text
                    )
                elif self.config.watermark_image:
                    wm_img = cv2.imread(self.config.watermark_image)
                    if wm_img is not None:
                        image = self.watermark_processor.add_image_watermark(image, wm_img)

            if output_path is None:
                input_path_obj = Path(input_path)
                output_path = str(input_path_obj.parent / f"{input_path_obj.stem}{self.config.output_suffix}.{self.config.output_format}")

            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
            ImageLoader.save(image, output_path, self.config.output_quality)

            result.output_path = output_path
            result.success = True

        except DamaError as e:
            result.success = False
            result.error = str(e)
            logger.error(f"处理失败 {input_path}: {e}")

        except Exception as e:
            result.success = False
            result.error = f"未知错误: {str(e)}"
            logger.error(f"处理失败 {input_path}: {e}")

        result.processing_time = time.time() - start_time
        return result

    def process_batch(
        self,
        input_paths: List[str],
        output_dir: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, ProcessingResult], None]] = None
    ) -> List[ProcessingResult]:
        """
        批量处理图片

        Args:
            input_paths: 输入路径列表
            output_dir: 输出目录
            progress_callback: 进度回调函数

        Returns:
            处理结果列表
        """
        results = []

        def get_output_path(input_path: str) -> str:
            if output_dir:
                input_path_obj = Path(input_path)
                return os.path.join(
                    output_dir,
                    f"{input_path_obj.stem}{self.config.output_suffix}.{self.config.output_format}"
                )
            return None

        with ThreadPoolExecutor(max_workers=self.config.num_workers) as executor:
            future_to_path = {
                executor.submit(self.process_single, path, get_output_path(path)): path
                for path in input_paths
            }

            completed = 0
            total = len(input_paths)

            for future in as_completed(future_to_path):
                result = future.result()
                results.append(result)
                completed += 1

                if progress_callback:
                    progress_callback(completed, total, result)

        return results

    def process_directory(
        self,
        input_dir: str,
        output_dir: Optional[str] = None,
        recursive: bool = False,
        extensions: Optional[List[str]] = None
    ) -> List[ProcessingResult]:
        """
        处理目录中的所有图片

        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            recursive: 是否递归处理子目录
            extensions: 文件扩展名列表

        Returns:
            处理结果列表
        """
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp']

        input_paths = []

        if recursive:
            for root, _, files in os.walk(input_dir):
                for file in files:
                    if Path(file).suffix.lower() in extensions:
                        input_paths.append(os.path.join(root, file))
        else:
            for file in os.listdir(input_dir):
                if Path(file).suffix.lower() in extensions:
                    input_paths.append(os.path.join(input_dir, file))

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        logger.info(f"找到 {len(input_paths)} 个图片文件")

        return self.process_batch(input_paths, output_dir)


def create_processor(
    mask_type: str = "mosaic",
    mask_strength: int = 10,
    detect_faces: bool = True,
    detect_codes: bool = True,
    watermark_text: Optional[str] = None,
    **kwargs
) -> BatchProcessor:
    """
    创建处理器的便捷函数

    Args:
        mask_type: 打码类型
        mask_strength: 打码强度
        detect_faces: 是否检测人脸
        detect_codes: 是否检测二维码/条形码
        watermark_text: 水印文字
        **kwargs: 其他配置参数

    Returns:
        BatchProcessor实例
    """
    mask_type_map = {
        "mosaic": MaskType.MOSAIC,
        "blur": MaskType.BLUR,
        "solid": MaskType.SOLID,
        "pixelate": MaskType.PIXELATE
    }

    config = ProcessingConfig(
        detect_faces=detect_faces,
        detect_codes=detect_codes,
        mask_type=mask_type_map.get(mask_type, MaskType.MOSAIC),
        mask_strength=mask_strength,
        add_watermark=watermark_text is not None,
        watermark_text=watermark_text,
        **kwargs
    )

    return BatchProcessor(config)
