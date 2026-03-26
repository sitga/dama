"""水印模块 - 批量添加水印."""

from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .exceptions import ProcessingError
from .utils import load_image_safe, save_image_safe


class WatermarkPosition(Enum):
    """水印位置枚举."""

    TOP_LEFT = "top-left"
    TOP_RIGHT = "top-right"
    BOTTOM_LEFT = "bottom-left"
    BOTTOM_RIGHT = "bottom-right"
    CENTER = "center"
    TILE = "tile"  # 平铺


class WatermarkProcessor:
    """水印处理器."""

    def __init__(self):
        """初始化水印处理器."""
        pass

    def add_text_watermark(
        self,
        image: Union[str, Path, np.ndarray],
        text: str,
        position: WatermarkPosition = WatermarkPosition.BOTTOM_RIGHT,
        font_size: int = 30,
        color: Tuple[int, int, int, int] = (255, 255, 255, 128),
        output_path: Optional[Union[str, Path]] = None,
        font_path: Optional[str] = None,
        margin: int = 20,
        rotation: int = 0,
    ) -> np.ndarray:
        """添加文字水印.

        Args:
            image: 输入图片
            text: 水印文字
            position: 水印位置
            font_size: 字体大小
            color: 文字颜色 (RGBA)
            output_path: 输出路径 (可选)
            font_path: 字体文件路径 (可选,默认使用系统字体)
            margin: 边距
            rotation: 旋转角度

        Returns:
            处理后的图片
        """
        # 加载图片
        try:
            img_array = load_image_safe(image)
        except Exception as e:
            raise ProcessingError(f"无法加载图片: {e}")

        # 转换为PIL格式
        if len(img_array.shape) == 3:
            rgb_image = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)

        pil_img = Image.fromarray(rgb_image)

        # 创建透明图层用于绘制水印
        watermark_layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(watermark_layer)

        # 加载字体
        try:
            if font_path and Path(font_path).exists():
                font = ImageFont.truetype(font_path, font_size)
            else:
                # 尝试使用默认字体
                try:
                    font = ImageFont.truetype("arial.ttf", font_size)
                except:
                    try:
                        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
                    except:
                        font = ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()

        # 计算文字尺寸
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        # 计算位置
        img_width, img_height = pil_img.size
        positions = self._calculate_positions(
            img_width, img_height, text_width, text_height, margin, position
        )

        # 绘制水印
        for x, y in positions:
            draw.text((x, y), text, font=font, fill=color)

        # 旋转水印图层
        if rotation != 0:
            watermark_layer = watermark_layer.rotate(
                rotation, expand=False, center=(img_width // 2, img_height // 2)
            )

        # 合并图层
        if pil_img.mode != "RGBA":
            pil_img = pil_img.convert("RGBA")

        result = Image.alpha_composite(pil_img, watermark_layer)
        result = result.convert("RGB")

        # 转换回OpenCV格式
        result_array = np.array(result)
        result_array = cv2.cvtColor(result_array, cv2.COLOR_RGB2BGR)

        # 保存结果
        if output_path is not None:
            save_image_safe(result_array, output_path)

        return result_array

    def add_image_watermark(
        self,
        image: Union[str, Path, np.ndarray],
        watermark_path: Union[str, Path],
        position: WatermarkPosition = WatermarkPosition.BOTTOM_RIGHT,
        scale: float = 0.2,
        alpha: float = 0.5,
        output_path: Optional[Union[str, Path]] = None,
        margin: int = 20,
    ) -> np.ndarray:
        """添加图片水印.

        Args:
            image: 输入图片
            watermark_path: 水印图片路径
            position: 水印位置
            scale: 水印缩放比例 (相对于原图)
            alpha: 透明度 (0-1)
            output_path: 输出路径 (可选)
            margin: 边距

        Returns:
            处理后的图片
        """
        # 加载图片
        try:
            img_array = load_image_safe(image)
        except Exception as e:
            raise ProcessingError(f"无法加载图片: {e}")

        # 加载水印图片
        try:
            watermark = Image.open(watermark_path).convert("RGBA")
        except Exception as e:
            raise ProcessingError(f"无法加载水印图片: {e}")

        # 转换为PIL格式
        if len(img_array.shape) == 3:
            rgb_image = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)

        pil_img = Image.fromarray(rgb_image).convert("RGBA")
        img_width, img_height = pil_img.size

        # 调整水印大小
        watermark_width = int(img_width * scale)
        watermark_height = int(watermark.height * (watermark_width / watermark.width))
        watermark = watermark.resize((watermark_width, watermark_height), Image.Resampling.LANCZOS)

        # 调整透明度
        if alpha < 1.0:
            watermark = self._adjust_alpha(watermark, alpha)

        # 计算位置
        positions = self._calculate_positions(
            img_width, img_height, watermark_width, watermark_height, margin, position
        )

        # 创建透明图层
        watermark_layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))

        # 粘贴水印
        for x, y in positions:
            watermark_layer.paste(watermark, (x, y), watermark)

        # 合并图层
        result = Image.alpha_composite(pil_img, watermark_layer)
        result = result.convert("RGB")

        # 转换回OpenCV格式
        result_array = np.array(result)
        result_array = cv2.cvtColor(result_array, cv2.COLOR_RGB2BGR)

        # 保存结果
        if output_path is not None:
            save_image_safe(result_array, output_path)

        return result_array

    def batch_add_watermark(
        self,
        input_paths: List[Union[str, Path]],
        output_dir: Union[str, Path],
        watermark_type: str = "text",  # "text" or "image"
        **kwargs,
    ) -> List[Path]:
        """批量添加水印.

        Args:
            input_paths: 输入图片路径列表
            output_dir: 输出目录
            watermark_type: 水印类型 ("text" 或 "image")
            **kwargs: 水印参数

        Returns:
            输出路径列表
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
                if watermark_type == "text":
                    self.add_text_watermark(
                        input_path, output_path=output_path, **kwargs
                    )
                elif watermark_type == "image":
                    self.add_image_watermark(
                        input_path, output_path=output_path, **kwargs
                    )
                results.append(output_path)
            except Exception:
                continue

        return results

    def _calculate_positions(
        self,
        img_width: int,
        img_height: int,
        wm_width: int,
        wm_height: int,
        margin: int,
        position: WatermarkPosition,
    ) -> List[Tuple[int, int]]:
        """计算水印位置."""
        positions = []

        if position == WatermarkPosition.TOP_LEFT:
            positions.append((margin, margin))

        elif position == WatermarkPosition.TOP_RIGHT:
            positions.append((img_width - wm_width - margin, margin))

        elif position == WatermarkPosition.BOTTOM_LEFT:
            positions.append((margin, img_height - wm_height - margin))

        elif position == WatermarkPosition.BOTTOM_RIGHT:
            positions.append((img_width - wm_width - margin, img_height - wm_height - margin))

        elif position == WatermarkPosition.CENTER:
            positions.append(((img_width - wm_width) // 2, (img_height - wm_height) // 2))

        elif position == WatermarkPosition.TILE:
            # 平铺模式
            spacing_x = wm_width + margin
            spacing_y = wm_height + margin
            for y in range(0, img_height, spacing_y):
                for x in range(0, img_width, spacing_x):
                    positions.append((x, y))

        return positions

    def _adjust_alpha(self, image: Image.Image, alpha: float) -> Image.Image:
        """调整图片透明度."""
        if image.mode != "RGBA":
            image = image.convert("RGBA")

        data = image.getdata()
        new_data = []
        for item in data:
            r, g, b, a = item
            new_data.append((r, g, b, int(a * alpha)))

        image.putdata(new_data)
        return image
