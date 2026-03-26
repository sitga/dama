import cv2
import numpy as np
from PIL import Image
import os
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageLoadError(Exception):
    """图片加载异常"""
    pass


class ImageSaveError(Exception):
    """图片保存异常"""
    pass


class TransparentImageError(Exception):
    """透明图片异常"""
    pass


def load_image(image_path: str) -> Tuple[np.ndarray, bool]:
    """
    加载图片，处理各种异常情况
    返回: (图像数组, 是否包含透明通道)
    """
    if not os.path.exists(image_path):
        raise ImageLoadError(f"文件不存在: {image_path}")
    
    if not os.access(image_path, os.R_OK):
        raise ImageLoadError(f"无读取权限: {image_path}")
    
    try:
        # 先尝试用PIL检测是否有透明通道
        with Image.open(image_path) as img:
            has_transparency = img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info)
        
        # 使用OpenCV加载
        if has_transparency:
            # 带透明通道加载
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        else:
            image = cv2.imread(image_path)
        
        if image is None:
            raise ImageLoadError(f"图片文件损坏或格式不支持: {image_path}")
        
        return image, has_transparency
    
    except ImageLoadError:
        raise
    except PermissionError:
        raise ImageLoadError(f"无权限访问文件: {image_path}")
    except Exception as e:
        raise ImageLoadError(f"加载图片失败 {image_path}: {str(e)}")


def save_image(image: np.ndarray, output_path: str, has_transparency: bool = False) -> None:
    """
    保存图片，处理各种异常情况
    """
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    if not os.access(output_dir if output_dir else '.', os.W_OK):
        raise ImageSaveError(f"无写入权限: {output_dir}")
    
    try:
        if has_transparency:
            # 保存带透明通道的图片
            cv2.imwrite(output_path, image)
        else:
            cv2.imwrite(output_path, image)
        
        if not os.path.exists(output_path):
            raise ImageSaveError(f"保存图片失败: {output_path}")
        
        logger.info(f"图片已保存: {output_path}")
    
    except ImageSaveError:
        raise
    except PermissionError:
        raise ImageSaveError(f"无权限写入文件: {output_path}")
    except Exception as e:
        raise ImageSaveError(f"保存图片失败 {output_path}: {str(e)}")


def check_image_health(image_path: str) -> Tuple[bool, str]:
    """
    检查图片健康状态
    返回: (是否健康, 状态信息)
    """
    try:
        image, has_transparency = load_image(image_path)
        
        # 检查图像尺寸
        if image.shape[0] <= 0 or image.shape[1] <= 0:
            return False, "图像尺寸无效"
        
        # 检查是否为透明图
        if has_transparency:
            return True, "透明图片"
        
        return True, "正常图片"
    
    except ImageLoadError as e:
        return False, str(e)


def get_image_info(image_path: str) -> dict:
    """
    获取图片信息
    """
    try:
        image, has_transparency = load_image(image_path)
        
        return {
            "path": image_path,
            "height": image.shape[0],
            "width": image.shape[1],
            "channels": image.shape[2] if len(image.shape) > 2 else 1,
            "has_transparency": has_transparency,
            "file_size": os.path.getsize(image_path)
        }
    
    except Exception as e:
        return {
            "path": image_path,
            "error": str(e)
        }


def convert_to_bgr(image: np.ndarray) -> np.ndarray:
    """
    将图像转换为BGR格式（OpenCV默认格式）
    """
    if len(image.shape) == 2:
        # 灰度图转BGR
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        # BGRA转BGR
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image
