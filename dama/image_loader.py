"""图片加载和验证模块"""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional
import os

from .exceptions import (
    ImageCorruptedError,
    TransparentImageError,
    PermissionDeniedError,
    UnsupportedFormatError
)


SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


class ImageLoader:
    """图片加载器"""

    @staticmethod
    def load(path: str, handle_transparent: bool = True) -> np.ndarray:
        """
        加载图片

        Args:
            path: 图片路径
            handle_transparent: 是否处理透明通道

        Returns:
            图片数组 (BGR格式)

        Raises:
            ImageCorruptedError: 图片损坏
            TransparentImageError: 透明图片需要特殊处理
            PermissionDeniedError: 无权限访问
            UnsupportedFormatError: 不支持的格式
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"文件不存在: {path}")

        if not os.access(path, os.R_OK):
            raise PermissionDeniedError(path)

        ext = os.path.splitext(path)[1].lower()
        if ext not in SUPPORTED_FORMATS:
            raise UnsupportedFormatError(path, ext)

        try:
            pil_image = Image.open(path)
            pil_image.load()
        except Exception as e:
            raise ImageCorruptedError(path, f"无法读取图片: {str(e)}")

        if pil_image.mode == 'RGBA':
            if handle_transparent:
                background = Image.new('RGB', pil_image.size, (255, 255, 255))
                background.paste(pil_image, mask=pil_image.split()[3])
                pil_image = background
            else:
                raise TransparentImageError(path)

        elif pil_image.mode == 'P':
            if 'transparency' in pil_image.info:
                if handle_transparent:
                    pil_image = pil_image.convert('RGBA')
                    background = Image.new('RGB', pil_image.size, (255, 255, 255))
                    background.paste(pil_image, mask=pil_image.split()[3])
                    pil_image = background
                else:
                    raise TransparentImageError(path)
            else:
                pil_image = pil_image.convert('RGB')

        elif pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')

        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    @staticmethod
    def load_with_alpha(path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        加载图片并保留透明通道

        Args:
            path: 图片路径

        Returns:
            (BGR图片, Alpha通道) 或 (BGR图片, None)
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"文件不存在: {path}")

        if not os.access(path, os.R_OK):
            raise PermissionDeniedError(path)

        try:
            pil_image = Image.open(path)
            pil_image.load()
        except Exception as e:
            raise ImageCorruptedError(path, f"无法读取图片: {str(e)}")

        if pil_image.mode == 'RGBA':
            rgb = cv2.cvtColor(np.array(pil_image.convert('RGB')), cv2.COLOR_RGB2BGR)
            alpha = np.array(pil_image.split()[3])
            return rgb, alpha

        elif pil_image.mode == 'P' and 'transparency' in pil_image.info:
            rgba = pil_image.convert('RGBA')
            rgb = cv2.cvtColor(np.array(rgba.convert('RGB')), cv2.COLOR_RGB2BGR)
            alpha = np.array(rgba.split()[3])
            return rgb, alpha

        else:
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR), None

    @staticmethod
    def save(image: np.ndarray, path: str, quality: int = 95):
        """
        保存图片

        Args:
            image: 图片数组 (BGR格式)
            path: 保存路径
            quality: 图片质量 (1-100)
        """
        ext = os.path.splitext(path)[1].lower()

        if ext in ['.jpg', '.jpeg']:
            cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        elif ext == '.png':
            cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        elif ext == '.webp':
            cv2.imwrite(path, image, [cv2.IMWRITE_WEBP_QUALITY, quality])
        else:
            cv2.imwrite(path, image)

    @staticmethod
    def save_with_alpha(image: np.ndarray, alpha: np.ndarray, path: str):
        """
        保存带透明通道的图片

        Args:
            image: BGR图片
            alpha: Alpha通道
            path: 保存路径
        """
        b, g, r = cv2.split(image)
        rgba = cv2.merge([b, g, r, alpha])
        cv2.imwrite(path, rgba, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    @staticmethod
    def validate(path: str) -> Tuple[bool, Optional[str]]:
        """
        验证图片是否有效

        Args:
            path: 图片路径

        Returns:
            (是否有效, 错误信息)
        """
        try:
            ImageLoader.load(path)
            return True, None
        except Exception as e:
            return False, str(e)

    @staticmethod
    def get_info(path: str) -> dict:
        """
        获取图片信息

        Args:
            path: 图片路径

        Returns:
            图片信息字典
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"文件不存在: {path}")

        pil_image = Image.open(path)

        return {
            'path': path,
            'size': pil_image.size,
            'mode': pil_image.mode,
            'format': pil_image.format,
            'width': pil_image.width,
            'height': pil_image.height,
            'has_transparency': pil_image.mode in ('RGBA', 'LA') or
                               (pil_image.mode == 'P' and 'transparency' in pil_image.info)
        }
