"""测试打码/模糊/覆盖模块"""

import pytest
import numpy as np
import cv2

from dama.masker import (
    Masker, MaskRegion, MaskType,
    BlurProcessor, OverlayProcessor
)


class TestMaskRegion:
    """测试MaskRegion数据类"""

    def test_rect_property(self):
        region = MaskRegion(x=10, y=20, width=100, height=150)
        assert region.rect == (10, 20, 110, 170)


class TestMasker:
    """测试Masker类"""

    def test_mosaic_mask(self, sample_image):
        varied_image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        masker = Masker(mask_type=MaskType.MOSAIC, strength=10)
        regions = [MaskRegion(x=50, y=50, width=50, height=50)]
        result = masker.apply(varied_image, regions)

        assert result.shape == varied_image.shape
        roi_original = varied_image[50:100, 50:100]
        roi_result = result[50:100, 50:100]
        assert not np.array_equal(roi_original, roi_result)

    def test_blur_mask(self, sample_image):
        masker = Masker(mask_type=MaskType.BLUR, strength=5)
        regions = [MaskRegion(x=50, y=50, width=50, height=50)]
        result = masker.apply(sample_image, regions)

        assert result.shape == sample_image.shape

    def test_solid_mask(self, sample_image):
        masker = Masker(mask_type=MaskType.SOLID, strength=10)
        regions = [MaskRegion(x=50, y=50, width=50, height=50)]
        result = masker.apply(sample_image, regions)

        assert result.shape == sample_image.shape
        roi = result[50:100, 50:100]
        assert np.all(roi == 0)

    def test_pixelate_mask(self, sample_image):
        masker = Masker(mask_type=MaskType.PIXELATE, strength=10)
        regions = [MaskRegion(x=50, y=50, width=50, height=50)]
        result = masker.apply(sample_image, regions)

        assert result.shape == sample_image.shape

    def test_multiple_regions(self, sample_image):
        masker = Masker(mask_type=MaskType.MOSAIC, strength=10)
        regions = [
            MaskRegion(x=10, y=10, width=30, height=30),
            MaskRegion(x=60, y=60, width=30, height=30),
            MaskRegion(x=110, y=110, width=30, height=30)
        ]
        result = masker.apply(sample_image, regions)

        assert result.shape == sample_image.shape

    def test_out_of_bounds_region(self, sample_image):
        masker = Masker(mask_type=MaskType.MOSAIC, strength=10)
        regions = [MaskRegion(x=180, y=180, width=50, height=50)]
        result = masker.apply(sample_image, regions)

        assert result.shape == sample_image.shape

    def test_negative_position_region(self, sample_image):
        masker = Masker(mask_type=MaskType.MOSAIC, strength=10)
        regions = [MaskRegion(x=-10, y=-10, width=50, height=50)]
        result = masker.apply(sample_image, regions)

        assert result.shape == sample_image.shape


class TestBlurProcessor:
    """测试BlurProcessor类"""

    def test_blur_region(self, sample_image):
        processor = BlurProcessor(kernel_size=31)
        region = MaskRegion(x=50, y=50, width=50, height=50)
        result = processor.blur_region(sample_image, region)

        assert result.shape == sample_image.shape

    def test_blur_regions(self, sample_image):
        processor = BlurProcessor(kernel_size=31)
        regions = [
            MaskRegion(x=10, y=10, width=30, height=30),
            MaskRegion(x=60, y=60, width=30, height=30)
        ]
        result = processor.blur_regions(sample_image, regions)

        assert result.shape == sample_image.shape

    def test_blur_full(self, sample_image):
        processor = BlurProcessor(kernel_size=31)
        result = processor.blur_full(sample_image)

        assert result.shape == sample_image.shape

    def test_kernel_size_odd(self):
        processor = BlurProcessor(kernel_size=30)
        assert processor.kernel_size == 31


class TestOverlayProcessor:
    """测试OverlayProcessor类"""

    def test_overlay_region(self, sample_image):
        processor = OverlayProcessor(color=(0, 0, 0), opacity=1.0)
        region = MaskRegion(x=50, y=50, width=50, height=50)
        result = processor.overlay_region(sample_image, region)

        assert result.shape == sample_image.shape
        roi = result[50:100, 50:100]
        assert np.all(roi == 0)

    def test_overlay_with_opacity(self, sample_image):
        processor = OverlayProcessor(color=(255, 0, 0), opacity=0.5)
        region = MaskRegion(x=50, y=50, width=50, height=50)
        result = processor.overlay_region(sample_image, region)

        assert result.shape == sample_image.shape

    def test_overlay_regions(self, sample_image):
        processor = OverlayProcessor(color=(0, 0, 0), opacity=1.0)
        regions = [
            MaskRegion(x=10, y=10, width=30, height=30),
            MaskRegion(x=60, y=60, width=30, height=30)
        ]
        result = processor.overlay_regions(sample_image, regions)

        assert result.shape == sample_image.shape

    def test_overlay_with_image(self, sample_image):
        processor = OverlayProcessor(opacity=1.0)
        region = MaskRegion(x=50, y=50, width=50, height=50)
        overlay_img = np.full((50, 50, 3), (0, 255, 0), dtype=np.uint8)
        result = processor.overlay_with_image(sample_image, region, overlay_img)

        assert result.shape == sample_image.shape
