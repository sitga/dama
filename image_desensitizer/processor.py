import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple, Union
import os


class ImageProcessor:
    """图片处理器，提供各种脱敏处理功能"""
    
    @staticmethod
    def apply_pixelation(image: np.ndarray, regions: List[Tuple[int, int, int, int]], 
                         pixel_size: int = 10) -> np.ndarray:
        """
        对指定区域应用像素化（马赛克）效果
        """
        result = image.copy()
        
        for (x, y, w, h) in regions:
            # 确保区域在图像范围内
            x = max(0, x)
            y = max(0, y)
            w = min(w, result.shape[1] - x)
            h = min(h, result.shape[0] - y)
            
            if w <= 0 or h <= 0:
                continue
                
            roi = result[y:y+h, x:x+w]
            
            # 像素化处理
            roi_h, roi_w = roi.shape[:2]
            small = cv2.resize(roi, (roi_w // pixel_size, roi_h // pixel_size), 
                             interpolation=cv2.INTER_LINEAR)
            pixelated = cv2.resize(small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
            
            result[y:y+h, x:x+w] = pixelated
        
        return result
    
    @staticmethod
    def apply_blur(image: np.ndarray, regions: List[Tuple[int, int, int, int]], 
                   blur_level: int = 25) -> np.ndarray:
        """
        对指定区域应用模糊效果
        """
        result = image.copy()
        
        for (x, y, w, h) in regions:
            x = max(0, x)
            y = max(0, y)
            w = min(w, result.shape[1] - x)
            h = min(h, result.shape[0] - y)
            
            if w <= 0 or h <= 0:
                continue
                
            roi = result[y:y+h, x:x+w]
            blurred = cv2.GaussianBlur(roi, (blur_level, blur_level), 0)
            result[y:y+h, x:x+w] = blurred
        
        return result
    
    @staticmethod
    def apply_cover(image: np.ndarray, regions: List[Tuple[int, int, int, int]], 
                    color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
        """
        对指定区域应用纯色覆盖
        """
        result = image.copy()
        
        for (x, y, w, h) in regions:
            x = max(0, x)
            y = max(0, y)
            w = min(w, result.shape[1] - x)
            h = min(h, result.shape[0] - y)
            
            if w <= 0 or h <= 0:
                continue
                
            cv2.rectangle(result, (x, y), (x+w, y+h), color, -1)
        
        return result
    
    @staticmethod
    def add_watermark(image: np.ndarray, watermark_text: str, 
                     position: str = 'bottom-right', 
                     opacity: float = 0.3,
                     font_size: int = 30) -> np.ndarray:
        """
        添加文字水印
        position: 'top-left', 'top-right', 'bottom-left', 'bottom-right', 'center'
        """
        # 转换为PIL图像
        img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        txt_img = Image.new('RGBA', img_pil.size, (255, 255, 255, 0))
        
        draw = ImageDraw.Draw(txt_img)
        
        # 尝试加载字体
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            font = ImageFont.load_default(size=font_size)
        
        # 计算文本大小
        left, top, right, bottom = draw.textbbox((0, 0), watermark_text, font=font)
        text_width = right - left
        text_height = bottom - top
        
        # 确定位置
        width, height = img_pil.size
        margin = 20
        
        if position == 'top-left':
            x = margin
            y = margin
        elif position == 'top-right':
            x = width - text_width - margin
            y = margin
        elif position == 'bottom-left':
            x = margin
            y = height - text_height - margin
        elif position == 'bottom-right':
            x = width - text_width - margin
            y = height - text_height - margin
        elif position == 'center':
            x = (width - text_width) // 2
            y = (height - text_height) // 2
        else:
            x = width - text_width - margin
            y = height - text_height - margin
        
        # 绘制水印 - 使用深灰色确保在白色背景上可见
        draw.text((x, y), watermark_text, font=font, fill=(64, 64, 64, int(255 * opacity)))
        
        # 合并图像
        combined = Image.alpha_composite(img_pil.convert('RGBA'), txt_img)
        result = cv2.cvtColor(np.array(combined.convert('RGB')), cv2.COLOR_RGB2BGR)
        
        return result
