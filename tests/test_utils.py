"""工具函数测试."""

import numpy as np
import pytest
from PIL import Image

from image_desensitizer.exceptions import CorruptedImageError, PermissionError
from image_desensitizer.utils import (
    create_blur,
    create_cover,
    create_mosaic,
    get_image_info,
    is_valid_image,
    load_image_safe,
    save_image_safe,
)


class TestLoadImageSafe:
    """测试安全加载图片."""

    def test_load_from_path(self, sample_image_path):
        """测试从路径加载."""
        img = load_image_safe(sample_image_path)
        assert isinstance(img, np.ndarray)
        assert img.shape[0] > 0 and img.shape[1] > 0

    def test_load_from_array(self, sample_image_array):
        """测试直接传入数组."""
        img = load_image_safe(sample_image_array)
        assert np.array_equal(img, sample_image_array)

    def test_load_corrupted_image(self, corrupted_image_path):
        """测试加载损坏图片."""
        with pytest.raises(CorruptedImageError):
            load_image_safe(corrupted_image_path)

    def test_load_nonexistent_file(self, temp_dir):
        """测试加载不存在的文件."""
        with pytest.raises(CorruptedImageError):
            load_image_safe(temp_dir / "nonexistent.jpg")

    def test_load_transparent_image(self, transparent_image_path):
        """测试加载透明图片 - 应该能正常处理."""
        img = load_image_safe(transparent_image_path)
        assert isinstance(img, np.ndarray)
        # 应该转换为3通道
        assert len(img.shape) == 3


class TestSaveImageSafe:
    """测试安全保存图片."""

    def test_save_jpeg(self, sample_image_array, temp_dir):
        """测试保存JPEG."""
        output_path = temp_dir / "output.jpg"
        save_image_safe(sample_image_array, output_path)
        assert output_path.exists()

    def test_save_png(self, sample_image_array, temp_dir):
        """测试保存PNG."""
        output_path = temp_dir / "output.png"
        save_image_safe(sample_image_array, output_path)
        assert output_path.exists()

    def test_create_output_directory(self, sample_image_array, temp_dir):
        """测试自动创建输出目录."""
        output_path = temp_dir / "subdir" / "nested" / "output.jpg"
        save_image_safe(sample_image_array, output_path)
        assert output_path.exists()


class TestImageEffects:
    """测试图片效果函数."""

    def test_create_mosaic(self, sample_image_array):
        """测试马赛克效果."""
        result = create_mosaic(sample_image_array, 50, 50, 100, 100, block_size=10)
        assert result.shape == sample_image_array.shape
        # 马赛克区域应该与原图不同
        assert not np.array_equal(
            result[50:150, 50:150], sample_image_array[50:150, 50:150]
        )

    def test_create_mosaic_boundary_check(self, sample_image_array):
        """测试马赛克边界检查."""
        h, w = sample_image_array.shape[:2]
        # 超出边界的坐标应该被处理
        result = create_mosaic(sample_image_array, w - 20, h - 20, 100, 100)
        assert result.shape == sample_image_array.shape

    def test_create_blur(self, sample_image_array):
        """测试高斯模糊效果."""
        result = create_blur(sample_image_array, 50, 50, 100, 100, kernel_size=21)
        assert result.shape == sample_image_array.shape
        # 模糊区域应该与原图不同
        assert not np.array_equal(
            result[50:150, 50:150], sample_image_array[50:150, 50:150]
        )

    def test_create_blur_even_kernel(self, sample_image_array):
        """测试偶数模糊核自动修正."""
        result = create_blur(sample_image_array, 50, 50, 100, 100, kernel_size=20)
        assert result.shape == sample_image_array.shape

    def test_create_cover(self, sample_image_array):
        """测试纯色覆盖效果."""
        result = create_cover(sample_image_array, 50, 50, 100, 100, color=(0, 0, 255))
        assert result.shape == sample_image_array.shape
        # 覆盖区域应该是指定颜色
        covered_area = result[50:150, 50:150]
        assert np.all(covered_area == (0, 0, 255))


class TestImageInfo:
    """测试图片信息获取."""

    def test_get_info_from_path(self, sample_image_path):
        """测试从路径获取信息."""
        info = get_image_info(sample_image_path)
        assert "width" in info
        assert "height" in info
        assert info["width"] > 0
        assert info["height"] > 0

    def test_get_info_from_array(self, sample_image_array):
        """测试从数组获取信息."""
        info = get_image_info(sample_image_array)
        assert info["width"] == 400
        assert info["height"] == 300
        assert info["channels"] == 3

    def test_is_valid_image_true(self, sample_image_path):
        """测试有效图片检测."""
        assert is_valid_image(sample_image_path) is True

    def test_is_valid_image_false(self, corrupted_image_path):
        """测试无效图片检测."""
        assert is_valid_image(corrupted_image_path) is False

    def test_is_valid_image_invalid_extension(self, temp_dir):
        """测试无效扩展名."""
        txt_file = temp_dir / "test.txt"
        txt_file.write_text("not an image")
        assert is_valid_image(txt_file) is False
