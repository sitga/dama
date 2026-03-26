import pytest
import os
import numpy as np
from PIL import Image
from image_desensitizer.utils import (
    load_image, save_image, check_image_health, get_image_info,
    convert_to_bgr, ImageLoadError, ImageSaveError
)


class TestImageUtils:
    """测试图片工具函数"""
    
    def test_load_image_nonexistent_file(self):
        """测试加载不存在的文件"""
        with pytest.raises(ImageLoadError):
            load_image("nonexistent_image.jpg")
    
    def test_check_image_health_nonexistent(self):
        """测试检查不存在的文件"""
        healthy, info = check_image_health("nonexistent.jpg")
        assert not healthy
        assert "不存在" in info
    
    def test_get_image_info_nonexistent(self):
        """测试获取不存在文件的信息"""
        info = get_image_info("nonexistent.jpg")
        assert info["path"] == "nonexistent.jpg"
        assert "error" in info
    
    def test_convert_to_bgr_gray(self):
        """测试灰度图转BGR"""
        gray_img = np.ones((100, 100), dtype=np.uint8) * 255
        result = convert_to_bgr(gray_img)
        
        assert len(result.shape) == 3
        assert result.shape[2] == 3
    
    def test_convert_to_bgr_bgra(self):
        """测试BGRA转BGR"""
        bgra_img = np.ones((100, 100, 4), dtype=np.uint8) * 255
        result = convert_to_bgr(bgra_img)
        
        assert result.shape[2] == 3
    
    def test_convert_to_bgr_already_bgr(self, sample_image):
        """测试已经是BGR格式的图像"""
        result = convert_to_bgr(sample_image)
        assert result.shape == sample_image.shape


class TestImageSaveLoad:
    """测试图片保存和加载"""
    
    def test_save_and_load_image(self, temp_output_dir, sample_image):
        """测试保存和加载图片"""
        output_path = os.path.join(temp_output_dir, "test_output.jpg")
        
        # 保存图像
        save_image(sample_image, output_path)
        
        # 检查文件是否存在
        assert os.path.exists(output_path)
        
        # 重新加载
        loaded_image, has_transparency = load_image(output_path)
        
        assert loaded_image is not None
        assert loaded_image.shape[:2] == sample_image.shape[:2]
        assert not has_transparency
    
    def test_save_image_invalid_path(self, sample_image):
        """测试保存到无效路径"""
        # 使用一个无效的文件名来测试错误处理
        with pytest.raises(ImageSaveError):
            # 使用包含非法字符的文件名
            save_image(sample_image, "/invalid/path/test/\\/:*?\"<>|.jpg")
    
    def test_check_image_health_valid(self, temp_output_dir, sample_image):
        """测试检查健康的图片"""
        img_path = os.path.join(temp_output_dir, "healthy.jpg")
        save_image(sample_image, img_path)
        
        healthy, info = check_image_health(img_path)
        assert healthy
        assert "正常" in info
    
    def test_get_image_info(self, temp_output_dir, sample_image):
        """测试获取图片信息"""
        img_path = os.path.join(temp_output_dir, "test_info.jpg")
        save_image(sample_image, img_path)
        
        info = get_image_info(img_path)
        
        assert info["path"] == img_path
        assert info["height"] == 500
        assert info["width"] == 500
        assert info["channels"] == 3
        assert not info["has_transparency"]
        assert info["file_size"] > 0


class TestTransparentImage:
    """测试透明图片处理"""
    
    def test_transparent_image_detection(self, temp_output_dir):
        """测试透明图片检测"""
        # 创建一个带透明通道的图像
        transparent_img = Image.new('RGBA', (100, 100), (255, 0, 0, 128))
        img_path = os.path.join(temp_output_dir, "transparent.png")
        transparent_img.save(img_path)
        
        # 检查图片健康状态
        healthy, info = check_image_health(img_path)
        # 透明图片也是健康的
        assert healthy
        assert "透明" in info
