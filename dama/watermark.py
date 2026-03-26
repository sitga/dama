"""水印模块"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Tuple, Optional, Union, List
from enum import Enum
import os


class WatermarkPosition(Enum):
    """水印位置枚举"""
    TOP_LEFT = "top_left"
    TOP_RIGHT = "top_right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_RIGHT = "bottom_right"
    CENTER = "center"
    TILE = "tile"


class WatermarkProcessor:
    """水印处理器"""

    def __init__(
        self,
        opacity: float = 0.5,
        position: WatermarkPosition = WatermarkPosition.BOTTOM_RIGHT,
        margin: int = 20,
        font_size: int = 36,
        font_color: Tuple[int, int, int] = (255, 255, 255)
    ):
        """
        初始化水印处理器

        Args:
            opacity: 水印透明度 (0.0-1.0)
            position: 水印位置
            margin: 边距
            font_size: 字体大小
            font_color: 字体颜色 (RGB)
        """
        self.opacity = max(0.0, min(1.0, opacity))
        self.position = position
        self.margin = margin
        self.font_size = font_size
        self.font_color = font_color

    def add_text_watermark(
        self,
        image: np.ndarray,
        text: str,
        font_path: Optional[str] = None
    ) -> np.ndarray:
        """
        添加文字水印

        Args:
            image: 输入图片 (BGR格式)
            text: 水印文字
            font_path: 字体文件路径

        Returns:
            添加水印后的图片
        """
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)

        try:
            if font_path and os.path.exists(font_path):
                font = ImageFont.truetype(font_path, self.font_size)
            else:
                font = ImageFont.truetype("arial.ttf", self.font_size)
        except (OSError, IOError):
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        x, y = self._calculate_position(pil_image.size, (text_width, text_height))

        if self.position == WatermarkPosition.TILE:
            return self._add_tiled_text_watermark(image, text, font)

        overlay = Image.new('RGBA', pil_image.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.text((x, y), text, font=font, fill=(*self.font_color, int(255 * self.opacity)))

        pil_image = pil_image.convert('RGBA')
        pil_image = Image.alpha_composite(pil_image, overlay)
        pil_image = pil_image.convert('RGB')

        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    def _add_tiled_text_watermark(
        self,
        image: np.ndarray,
        text: str,
        font: ImageFont.FreeTypeFont
    ) -> np.ndarray:
        """添加平铺文字水印"""
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        overlay = Image.new('RGBA', pil_image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        spacing_x = text_width + 100
        spacing_y = text_height + 100

        for y in range(-text_height, pil_image.height + spacing_y, spacing_y):
            for x in range(-text_width, pil_image.width + spacing_x, spacing_x):
                draw.text((x, y), text, font=font, fill=(*self.font_color, int(255 * self.opacity)))

        pil_image = pil_image.convert('RGBA')
        pil_image = Image.alpha_composite(pil_image, overlay)
        pil_image = pil_image.convert('RGB')

        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    def add_image_watermark(
        self,
        image: np.ndarray,
        watermark: np.ndarray,
        scale: float = 0.2
    ) -> np.ndarray:
        """
        添加图片水印

        Args:
            image: 输入图片 (BGR格式)
            watermark: 水印图片 (BGR格式)
            scale: 水印缩放比例

        Returns:
            添加水印后的图片
        """
        h, w = image.shape[:2]

        wm_h, wm_w = watermark.shape[:2]
        new_wm_w = int(w * scale)
        new_wm_h = int(wm_h * new_wm_w / wm_w) if wm_w > 0 else 0

        if new_wm_w <= 0 or new_wm_h <= 0:
            return image

        resized_wm = cv2.resize(watermark, (new_wm_w, new_wm_h))

        x, y = self._calculate_position((w, h), (new_wm_w, new_wm_h))

        if self.position == WatermarkPosition.TILE:
            return self._add_tiled_image_watermark(image, resized_wm)

        roi = image[y:y + new_wm_h, x:x + new_wm_w]

        if watermark.shape[2] == 4:
            alpha = resized_wm[:, :, 3] / 255.0 * self.opacity
            for c in range(3):
                roi[:, :, c] = roi[:, :, c] * (1 - alpha) + resized_wm[:, :, c] * alpha
        else:
            blended = cv2.addWeighted(roi, 1 - self.opacity, resized_wm, self.opacity, 0)
            image[y:y + new_wm_h, x:x + new_wm_w] = blended

        return image

    def _add_tiled_image_watermark(self, image: np.ndarray, watermark: np.ndarray) -> np.ndarray:
        """添加平铺图片水印"""
        h, w = image.shape[:2]
        wm_h, wm_w = watermark.shape[:2]

        result = image.copy()
        spacing_x = wm_w + 50
        spacing_y = wm_h + 50

        for y in range(0, h + spacing_y, spacing_y):
            for x in range(0, w + spacing_x, spacing_x):
                if y + wm_h <= h and x + wm_w <= w:
                    roi = result[y:y + wm_h, x:x + wm_w]
                    blended = cv2.addWeighted(roi, 1 - self.opacity, watermark, self.opacity, 0)
                    result[y:y + wm_h, x:x + wm_w] = blended

        return result

    def _calculate_position(
        self,
        image_size: Tuple[int, int],
        watermark_size: Tuple[int, int]
    ) -> Tuple[int, int]:
        """计算水印位置"""
        img_w, img_h = image_size
        wm_w, wm_h = watermark_size

        if self.position == WatermarkPosition.TOP_LEFT:
            return (self.margin, self.margin)
        elif self.position == WatermarkPosition.TOP_RIGHT:
            return (img_w - wm_w - self.margin, self.margin)
        elif self.position == WatermarkPosition.BOTTOM_LEFT:
            return (self.margin, img_h - wm_h - self.margin)
        elif self.position == WatermarkPosition.BOTTOM_RIGHT:
            return (img_w - wm_w - self.margin, img_h - wm_h - self.margin)
        elif self.position == WatermarkPosition.CENTER:
            return ((img_w - wm_w) // 2, (img_h - wm_h) // 2)
        else:
            return (self.margin, self.margin)


def add_watermark_batch(
    images: List[np.ndarray],
    text: Optional[str] = None,
    watermark_image: Optional[np.ndarray] = None,
    **kwargs
) -> List[np.ndarray]:
    """
    批量添加水印

    Args:
        images: 图片列表
        text: 文字水印
        watermark_image: 图片水印
        **kwargs: WatermarkProcessor参数

    Returns:
        添加水印后的图片列表
    """
    processor = WatermarkProcessor(**kwargs)
    results = []

    for image in images:
        if text:
            result = processor.add_text_watermark(image, text)
        elif watermark_image is not None:
            result = processor.add_image_watermark(image, watermark_image)
        else:
            result = image.copy()
        results.append(result)

    return results
