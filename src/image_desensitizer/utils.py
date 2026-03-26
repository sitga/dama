"""工具函数模块."""

import os
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image

from .exceptions import CorruptedImageError, PermissionError, TransparentImageError


def load_image_safe(image: Union[str, Path, np.ndarray]) -> np.ndarray:
    """安全加载图片.

    Args:
        image: 图片路径或numpy数组

    Returns:
        OpenCV格式的图片数组 (BGR)

    Raises:
        CorruptedImageError: 图片损坏
        PermissionError: 无权限访问
        TransparentImageError: 透明图片警告
    """
    if isinstance(image, np.ndarray):
        return image

    path = Path(image)
    path_str = str(path)

    # 检查文件是否存在且有权限
    if not path.exists():
        raise CorruptedImageError(path_str, f"文件不存在: {path}")

    if not os.access(path, os.R_OK):
        raise PermissionError(path_str, f"无读取权限: {path}")

    # 尝试用PIL加载以检测更多问题
    try:
        pil_img = Image.open(path)
        pil_img.verify()  # 验证图片完整性
    except Exception as e:
        raise CorruptedImageError(path_str, f"图片验证失败: {e}")

    # 重新打开以获取数据 (verify后需要重新打开)
    try:
        pil_img = Image.open(path)
    except Exception as e:
        raise CorruptedImageError(path_str, f"无法打开图片: {e}")

    # 检查透明通道
    if pil_img.mode in ("RGBA", "P"):
        if pil_img.mode == "RGBA":
            alpha = np.array(pil_img)[:, :, 3]
            if np.any(alpha < 255):
                # 有透明像素,转换为RGB处理
                pil_img = pil_img.convert("RGB")

    # 转换为OpenCV格式
    try:
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        img_array = np.array(pil_img)
        # RGB to BGR
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise CorruptedImageError(path_str, f"图片格式转换失败: {e}")

    if img_array is None or img_array.size == 0:
        raise CorruptedImageError(path_str, "图片为空或无法读取")

    return img_array


def save_image_safe(
    image: np.ndarray,
    output_path: Union[str, Path],
    quality: int = 95,
) -> None:
    """安全保存图片.

    Args:
        image: OpenCV格式的图片数组
        output_path: 输出路径
        quality: JPEG质量 (1-100)

    Raises:
        PermissionError: 无权限写入
        ProcessingError: 保存失败
    """
    from .exceptions import ProcessingError

    path = Path(output_path)
    path_str = str(path)

    # 确保输出目录存在且有权限
    parent = path.parent
    if not parent.exists():
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise PermissionError(path_str, f"无法创建输出目录: {e}")

    if parent.exists() and not os.access(parent, os.W_OK):
        raise PermissionError(path_str, f"无写入权限: {parent}")

    # 转换格式并保存
    try:
        # BGR to RGB
        if len(image.shape) == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = image

        pil_img = Image.fromarray(rgb_image)

        # 根据扩展名选择格式
        suffix = path.suffix.lower()
        if suffix in (".jpg", ".jpeg"):
            pil_img.save(path, quality=quality, optimize=True)
        elif suffix == ".png":
            pil_img.save(path, optimize=True)
        else:
            # 默认JPEG
            pil_img.save(path, quality=quality, optimize=True)

    except Exception as e:
        raise ProcessingError(f"保存图片失败: {e}")


def get_image_info(image: Union[str, Path, np.ndarray]) -> dict:
    """获取图片信息.

    Args:
        image: 图片路径或numpy数组

    Returns:
        包含图片信息的字典
    """
    if isinstance(image, np.ndarray):
        height, width = image.shape[:2]
        channels = image.shape[2] if len(image.shape) > 2 else 1
        return {
            "width": width,
            "height": height,
            "channels": channels,
            "mode": "BGR" if channels == 3 else "GRAY",
        }

    path = Path(image)
    try:
        with Image.open(path) as img:
            return {
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
                "format": img.format,
                "file_size": path.stat().st_size if path.exists() else None,
            }
    except Exception:
        return {}


def is_valid_image(path: Union[str, Path]) -> bool:
    """检查是否是有效的图片文件.

    Args:
        path: 文件路径

    Returns:
        是否是有效图片
    """
    path = Path(path)
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

    if path.suffix.lower() not in valid_extensions:
        return False

    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def create_mosaic(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    block_size: int = 10,
) -> np.ndarray:
    """创建马赛克效果.

    Args:
        image: 原图
        x, y: 起始坐标
        width, height: 区域宽高
        block_size: 马赛克块大小

    Returns:
        处理后的图片
    """
    result = image.copy()

    # 确保坐标在有效范围内
    h, w = image.shape[:2]
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    width = min(width, w - x)
    height = min(height, h - y)

    roi = result[y : y + height, x : x + width]

    # 缩小再放大实现马赛克
    small = cv2.resize(
        roi,
        (max(1, width // block_size), max(1, height // block_size)),
        interpolation=cv2.INTER_LINEAR,
    )
    mosaic = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)

    result[y : y + height, x : x + width] = mosaic

    return result


def create_blur(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    kernel_size: int = 51,
) -> np.ndarray:
    """创建高斯模糊效果.

    Args:
        image: 原图
        x, y: 起始坐标
        width, height: 区域宽高
        kernel_size: 模糊核大小

    Returns:
        处理后的图片
    """
    result = image.copy()

    # 确保坐标在有效范围内
    h, w = image.shape[:2]
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    width = min(width, w - x)
    height = min(height, h - y)

    roi = result[y : y + height, x : x + width]

    # 确保kernel_size是奇数
    if kernel_size % 2 == 0:
        kernel_size += 1

    # 限制kernel_size不超过区域大小
    kernel_size = min(kernel_size, width, height)
    if kernel_size < 3:
        kernel_size = 3

    blurred = cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)
    result[y : y + height, x : x + width] = blurred

    return result


def create_cover(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """创建纯色覆盖效果.

    Args:
        image: 原图
        x, y: 起始坐标
        width, height: 区域宽高
        color: 覆盖颜色 (BGR格式)

    Returns:
        处理后的图片
    """
    result = image.copy()

    # 确保坐标在有效范围内
    h, w = image.shape[:2]
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    width = min(width, w - x)
    height = min(height, h - y)

    result[y : y + height, x : x + width] = color

    return result


from typing import Tuple
