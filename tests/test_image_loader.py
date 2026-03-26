"""测试图片加载模块"""

import pytest
import os
import numpy as np
import cv2

from dama.image_loader import ImageLoader
from dama.exceptions import (
    ImageCorruptedError,
    TransparentImageError,
    PermissionDeniedError,
    UnsupportedFormatError
)


class TestImageLoader:
    """测试ImageLoader类"""

    def test_load_valid_image(self, temp_image_file):
        image = ImageLoader.load(temp_image_file)
        assert isinstance(image, np.ndarray)
        assert len(image.shape) == 3

    def test_load_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            ImageLoader.load("/nonexistent/path/image.jpg")

    def test_load_corrupted_image(self, corrupted_image_file):
        with pytest.raises(ImageCorruptedError):
            ImageLoader.load(corrupted_image_file)

    def test_load_transparent_image(self, transparent_image_file):
        image = ImageLoader.load(transparent_image_file, handle_transparent=True)
        assert isinstance(image, np.ndarray)
        assert len(image.shape) == 3

    def test_load_transparent_image_raise_error(self, transparent_image_file):
        with pytest.raises(TransparentImageError):
            ImageLoader.load(transparent_image_file, handle_transparent=False)

    def test_load_with_alpha(self, transparent_image_file):
        image, alpha = ImageLoader.load_with_alpha(transparent_image_file)
        assert isinstance(image, np.ndarray)
        assert alpha is not None

    def test_load_with_alpha_no_transparency(self, temp_image_file):
        image, alpha = ImageLoader.load_with_alpha(temp_image_file)
        assert isinstance(image, np.ndarray)
        assert alpha is None

    def test_save_image(self, sample_image, temp_dir):
        output_path = os.path.join(temp_dir, "output.jpg")
        ImageLoader.save(sample_image, output_path)
        assert os.path.exists(output_path)

    def test_save_png(self, sample_image, temp_dir):
        output_path = os.path.join(temp_dir, "output.png")
        ImageLoader.save(sample_image, output_path)
        assert os.path.exists(output_path)

    def test_save_with_alpha(self, sample_image, temp_dir):
        alpha = np.full((200, 200), 255, dtype=np.uint8)
        output_path = os.path.join(temp_dir, "output_alpha.png")
        ImageLoader.save_with_alpha(sample_image, alpha, output_path)
        assert os.path.exists(output_path)

    def test_validate_valid_image(self, temp_image_file):
        is_valid, error = ImageLoader.validate(temp_image_file)
        assert is_valid is True
        assert error is None

    def test_validate_invalid_image(self, corrupted_image_file):
        is_valid, error = ImageLoader.validate(corrupted_image_file)
        assert is_valid is False
        assert error is not None

    def test_get_info(self, temp_image_file):
        info = ImageLoader.get_info(temp_image_file)

        assert 'path' in info
        assert 'size' in info
        assert 'width' in info
        assert 'height' in info
        assert 'mode' in info

    def test_unsupported_format(self, temp_dir):
        unsupported_file = os.path.join(temp_dir, "test.xyz")
        with open(unsupported_file, 'w') as f:
            f.write("not an image")

        with pytest.raises(UnsupportedFormatError):
            ImageLoader.load(unsupported_file)


class TestImageFormats:
    """测试不同图片格式"""

    def test_load_jpg(self, sample_image, temp_dir):
        path = os.path.join(temp_dir, "test.jpg")
        cv2.imwrite(path, sample_image)
        image = ImageLoader.load(path)
        assert image is not None

    def test_load_png(self, sample_image, temp_dir):
        path = os.path.join(temp_dir, "test.png")
        cv2.imwrite(path, sample_image)
        image = ImageLoader.load(path)
        assert image is not None

    def test_load_bmp(self, sample_image, temp_dir):
        path = os.path.join(temp_dir, "test.bmp")
        cv2.imwrite(path, sample_image)
        image = ImageLoader.load(path)
        assert image is not None
