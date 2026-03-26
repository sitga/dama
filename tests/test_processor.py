import pytest
import cv2
import numpy as np
from image_desensitizer.processor import ImageProcessor


@pytest.fixture
def sample_image_with_content():
    """创建一个有内容的测试图像"""
    img = np.ones((500, 500, 3), dtype=np.uint8) * 255
    # 添加一些内容以便于看到处理效果
    cv2.rectangle(img, (100, 100), (400, 400), (200, 200, 200), -1)
    cv2.circle(img, (250, 250), 100, (150, 150, 150), -1)
    return img


class TestImageProcessor:
    """测试图片处理器"""
    
    def test_apply_pixelation(self, sample_image_with_content):
        """测试像素化"""
        # 使用有内容的区域进行测试
        regions = [(150, 150, 100, 100)]  # 在有内容的区域进行测试
        result = ImageProcessor.apply_pixelation(sample_image_with_content, regions, pixel_size=10)
        
        assert result.shape == sample_image_with_content.shape
        assert not np.array_equal(result, sample_image_with_content)
    
    def test_apply_pixelation_multiple_regions(self, sample_image_with_content):
        """测试多个区域像素化"""
        regions = [(50, 50, 50, 50), (150, 150, 50, 50)]
        result = ImageProcessor.apply_pixelation(sample_image_with_content, regions)
        
        assert result.shape == sample_image_with_content.shape
        assert not np.array_equal(result, sample_image_with_content)
    
    def test_apply_pixelation_empty_regions(self, sample_image_with_content):
        """测试空区域像素化"""
        regions = []
        result = ImageProcessor.apply_pixelation(sample_image_with_content, regions)
        
        # 空区域应该返回原图
        np.testing.assert_array_equal(result, sample_image_with_content)
    
    def test_apply_blur(self, sample_image_with_content):
        """测试模糊"""
        regions = [(50, 50, 100, 100)]
        result = ImageProcessor.apply_blur(sample_image_with_content, regions)
        
        assert result.shape == sample_image_with_content.shape
        assert not np.array_equal(result, sample_image_with_content)
    
    def test_apply_blur_empty_regions(self, sample_image_with_content):
        """测试空区域模糊"""
        regions = []
        result = ImageProcessor.apply_blur(sample_image_with_content, regions)
        
        np.testing.assert_array_equal(result, sample_image_with_content)
    
    def test_apply_cover(self, sample_image_with_content):
        """测试覆盖"""
        regions = [(50, 50, 100, 100)]
        color = (0, 0, 255)  # 红色（BGR格式）
        result = ImageProcessor.apply_cover(sample_image_with_content, regions, color)
        
        assert result.shape == sample_image_with_content.shape
        assert not np.array_equal(result, sample_image_with_content)
        
        # 检查覆盖区域颜色
        x, y, w, h = regions[0]
        # 中心点应该是覆盖颜色
        assert tuple(result[y + h//2, x + w//2]) == color
    
    def test_apply_cover_empty_regions(self, sample_image_with_content):
        """测试空区域覆盖"""
        regions = []
        result = ImageProcessor.apply_cover(sample_image_with_content, regions)
        
        np.testing.assert_array_equal(result, sample_image_with_content)
    
    def test_add_watermark(self, sample_image_with_content):
        """测试添加水印"""
        watermark_text = "Test Watermark"
        result = ImageProcessor.add_watermark(
            sample_image_with_content, watermark_text, position='center', opacity=0.5, font_size=30
        )
        
        assert result.shape == sample_image_with_content.shape
        # 添加水印后图像应该有变化
        assert not np.array_equal(result, sample_image_with_content)
    
    def test_add_watermark_different_positions(self, sample_image_with_content):
        """测试不同位置的水印"""
        watermark_text = "Test"
        positions = ['top-left', 'top-right', 'bottom-left', 'bottom-right', 'center']
        
        for position in positions:
            result = ImageProcessor.add_watermark(
                sample_image_with_content, watermark_text, position=position
            )
            assert result.shape == sample_image_with_content.shape
    
    def test_add_watermark_opacity(self, sample_image_with_content):
        """测试水印透明度"""
        watermark_text = "Test"
        
        result1 = ImageProcessor.add_watermark(sample_image_with_content, watermark_text, opacity=0.1)
        result2 = ImageProcessor.add_watermark(sample_image_with_content, watermark_text, opacity=0.9)
        
        assert result1.shape == sample_image_with_content.shape
        assert result2.shape == sample_image_with_content.shape
        # 不同透明度的结果应该不同
        assert not np.array_equal(result1, result2)
