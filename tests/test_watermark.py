"""测试水印模块"""

import pytest
import numpy as np
import cv2

from dama.watermark import (
    WatermarkProcessor, WatermarkPosition,
    add_watermark_batch
)


class TestWatermarkProcessor:
    """测试WatermarkProcessor类"""

    def test_add_text_watermark_bottom_right(self, sample_image):
        processor = WatermarkProcessor(
            opacity=0.5,
            position=WatermarkPosition.BOTTOM_RIGHT,
            font_size=20
        )
        result = processor.add_text_watermark(sample_image, "Test")

        assert result.shape == sample_image.shape

    def test_add_text_watermark_center(self, sample_image):
        processor = WatermarkProcessor(
            opacity=0.5,
            position=WatermarkPosition.CENTER,
            font_size=20
        )
        result = processor.add_text_watermark(sample_image, "Test")

        assert result.shape == sample_image.shape

    def test_add_text_watermark_top_left(self, sample_image):
        processor = WatermarkProcessor(
            opacity=0.5,
            position=WatermarkPosition.TOP_LEFT,
            font_size=20
        )
        result = processor.add_text_watermark(sample_image, "Test")

        assert result.shape == sample_image.shape

    def test_add_text_watermark_tile(self, sample_image):
        processor = WatermarkProcessor(
            opacity=0.3,
            position=WatermarkPosition.TILE,
            font_size=20
        )
        result = processor.add_text_watermark(sample_image, "Test")

        assert result.shape == sample_image.shape

    def test_add_image_watermark(self, sample_image):
        processor = WatermarkProcessor(
            opacity=0.5,
            position=WatermarkPosition.BOTTOM_RIGHT
        )
        watermark = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        result = processor.add_image_watermark(sample_image, watermark, scale=0.2)

        assert result.shape == sample_image.shape

    def test_add_image_watermark_center(self, sample_image):
        processor = WatermarkProcessor(
            opacity=0.5,
            position=WatermarkPosition.CENTER
        )
        watermark = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        result = processor.add_image_watermark(sample_image, watermark, scale=0.2)

        assert result.shape == sample_image.shape

    def test_calculate_position_bottom_right(self):
        processor = WatermarkProcessor(position=WatermarkPosition.BOTTOM_RIGHT, margin=10)
        x, y = processor._calculate_position((200, 200), (50, 30))

        assert x == 140
        assert y == 160

    def test_calculate_position_top_left(self):
        processor = WatermarkProcessor(position=WatermarkPosition.TOP_LEFT, margin=10)
        x, y = processor._calculate_position((200, 200), (50, 30))

        assert x == 10
        assert y == 10

    def test_calculate_position_center(self):
        processor = WatermarkProcessor(position=WatermarkPosition.CENTER)
        x, y = processor._calculate_position((200, 200), (50, 30))

        assert x == 75
        assert y == 85

    def test_opacity_clamping(self):
        processor = WatermarkProcessor(opacity=1.5)
        assert processor.opacity == 1.0

        processor = WatermarkProcessor(opacity=-0.5)
        assert processor.opacity == 0.0


class TestAddWatermarkBatch:
    """测试批量添加水印"""

    def test_batch_text_watermark(self):
        images = [
            np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            for _ in range(3)
        ]
        results = add_watermark_batch(images, text="Test")

        assert len(results) == 3
        for result in results:
            assert result.shape[:2] == (100, 100)

    def test_batch_image_watermark(self):
        images = [
            np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            for _ in range(3)
        ]
        watermark = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        results = add_watermark_batch(images, watermark_image=watermark)

        assert len(results) == 3

    def test_batch_empty(self):
        results = add_watermark_batch([])
        assert results == []
