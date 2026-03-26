"""水印模块测试."""

import numpy as np
import pytest
from PIL import Image

from image_desensitizer.exceptions import ProcessingError
from image_desensitizer.watermark import WatermarkPosition, WatermarkProcessor


class TestWatermarkPosition:
    """测试水印位置枚举."""

    def test_position_values(self):
        """测试位置枚举值."""
        assert WatermarkPosition.TOP_LEFT.value == "top-left"
        assert WatermarkPosition.TOP_RIGHT.value == "top-right"
        assert WatermarkPosition.BOTTOM_LEFT.value == "bottom-left"
        assert WatermarkPosition.BOTTOM_RIGHT.value == "bottom-right"
        assert WatermarkPosition.CENTER.value == "center"
        assert WatermarkPosition.TILE.value == "tile"


class TestWatermarkProcessor:
    """测试水印处理器."""

    def test_processor_initialization(self):
        """测试处理器初始化."""
        processor = WatermarkProcessor()
        assert processor is not None

    def test_add_text_watermark(self, sample_image_array, temp_dir):
        """测试添加文字水印."""
        processor = WatermarkProcessor()
        output_path = temp_dir / "watermarked.jpg"
        result = processor.add_text_watermark(
            sample_image_array,
            text="TEST",
            position=WatermarkPosition.BOTTOM_RIGHT,
            output_path=output_path,
        )
        assert isinstance(result, np.ndarray)
        assert result.shape == sample_image_array.shape
        assert output_path.exists()

    def test_add_text_watermark_no_output(self, sample_image_array):
        """测试无输出的文字水印."""
        processor = WatermarkProcessor()
        result = processor.add_text_watermark(
            sample_image_array, text="TEST", position=WatermarkPosition.CENTER
        )
        assert isinstance(result, np.ndarray)

    def test_add_text_watermark_all_positions(self, sample_image_array):
        """测试所有位置的文字水印."""
        processor = WatermarkProcessor()
        positions = [
            WatermarkPosition.TOP_LEFT,
            WatermarkPosition.TOP_RIGHT,
            WatermarkPosition.BOTTOM_LEFT,
            WatermarkPosition.BOTTOM_RIGHT,
            WatermarkPosition.CENTER,
            WatermarkPosition.TILE,
        ]
        for position in positions:
            result = processor.add_text_watermark(
                sample_image_array, text="TEST", position=position
            )
            assert isinstance(result, np.ndarray)

    def test_add_text_watermark_with_rotation(self, sample_image_array):
        """测试带旋转的文字水印."""
        processor = WatermarkProcessor()
        result = processor.add_text_watermark(
            sample_image_array, text="TEST", rotation=45
        )
        assert isinstance(result, np.ndarray)

    def test_add_text_watermark_invalid_image(self, temp_dir):
        """测试无效图片的文字水印."""
        processor = WatermarkProcessor()
        with pytest.raises(ProcessingError):
            processor.add_text_watermark(
                temp_dir / "nonexistent.jpg", text="TEST"
            )

    def test_add_image_watermark(
        self, sample_image_array, watermark_image_path, temp_dir
    ):
        """测试添加图片水印."""
        processor = WatermarkProcessor()
        output_path = temp_dir / "watermarked.jpg"
        result = processor.add_image_watermark(
            sample_image_array,
            watermark_path=watermark_image_path,
            position=WatermarkPosition.BOTTOM_RIGHT,
            output_path=output_path,
        )
        assert isinstance(result, np.ndarray)
        assert output_path.exists()

    def test_add_image_watermark_invalid_watermark(self, sample_image_array, temp_dir):
        """测试无效水印图片."""
        processor = WatermarkProcessor()
        with pytest.raises(ProcessingError):
            processor.add_image_watermark(
                sample_image_array, watermark_path=temp_dir / "nonexistent.png"
            )

    def test_add_image_watermark_all_positions(self, sample_image_array, watermark_image_path):
        """测试所有位置的图片水印."""
        processor = WatermarkProcessor()
        positions = [
            WatermarkPosition.TOP_LEFT,
            WatermarkPosition.TOP_RIGHT,
            WatermarkPosition.BOTTOM_LEFT,
            WatermarkPosition.BOTTOM_RIGHT,
            WatermarkPosition.CENTER,
        ]
        for position in positions:
            result = processor.add_image_watermark(
                sample_image_array,
                watermark_path=watermark_image_path,
                position=position,
            )
            assert isinstance(result, np.ndarray)

    def test_batch_add_text_watermark(self, sample_image_array, temp_dir):
        """测试批量添加文字水印."""
        processor = WatermarkProcessor()

        # 创建多个测试图片
        input_paths = []
        for i in range(3):
            path = temp_dir / f"input_{i}.jpg"
            import cv2

            cv2.imwrite(str(path), sample_image_array)
            input_paths.append(path)

        output_dir = temp_dir / "output"
        results = processor.batch_add_watermark(
            input_paths,
            output_dir,
            watermark_type="text",
            text="BATCH TEST",
            position=WatermarkPosition.BOTTOM_RIGHT,
        )

        assert len(results) == 3
        for output_path in results:
            assert output_path.exists()

    def test_batch_add_image_watermark(
        self, sample_image_array, watermark_image_path, temp_dir
    ):
        """测试批量添加图片水印."""
        processor = WatermarkProcessor()

        input_paths = []
        for i in range(3):
            path = temp_dir / f"input_{i}.jpg"
            import cv2

            cv2.imwrite(str(path), sample_image_array)
            input_paths.append(path)

        output_dir = temp_dir / "output"
        results = processor.batch_add_watermark(
            input_paths,
            output_dir,
            watermark_type="image",
            watermark_path=watermark_image_path,
            position=WatermarkPosition.BOTTOM_RIGHT,
        )

        assert len(results) == 3

    def test_calculate_positions_tile(self, sample_image_array):
        """测试平铺位置计算."""
        processor = WatermarkProcessor()
        positions = processor._calculate_positions(
            400, 300, 50, 30, 10, WatermarkPosition.TILE
        )
        # 平铺模式应该有多个位置
        assert len(positions) > 1

    def test_calculate_positions_single(self, sample_image_array):
        """测试单个位置计算."""
        processor = WatermarkProcessor()
        positions = processor._calculate_positions(
            400, 300, 50, 30, 10, WatermarkPosition.TOP_LEFT
        )
        assert len(positions) == 1
        assert positions[0] == (10, 10)

    def test_calculate_positions_bottom_right(self, sample_image_array):
        """测试右下角位置计算."""
        processor = WatermarkProcessor()
        positions = processor._calculate_positions(
            400, 300, 50, 30, 10, WatermarkPosition.BOTTOM_RIGHT
        )
        assert len(positions) == 1
        assert positions[0] == (340, 260)

    def test_adjust_alpha(self):
        """测试透明度调整."""
        processor = WatermarkProcessor()
        img = Image.new("RGBA", (100, 100), (255, 0, 0, 255))
        result = processor._adjust_alpha(img, 0.5)

        # 检查透明度是否被调整
        data = list(result.getdata())
        assert all(pixel[3] == 127 or pixel[3] == 128 for pixel in data)

    def test_batch_skip_invalid_files(self, sample_image_array, temp_dir):
        """测试批量处理跳过无效文件."""
        processor = WatermarkProcessor()

        input_paths = []
        # 有效图片
        valid_path = temp_dir / "valid.jpg"
        import cv2

        cv2.imwrite(str(valid_path), sample_image_array)
        input_paths.append(valid_path)

        # 无效文件
        invalid_path = temp_dir / "invalid.jpg"
        invalid_path.write_text("not an image")
        input_paths.append(invalid_path)

        output_dir = temp_dir / "output"
        results = processor.batch_add_watermark(
            input_paths, output_dir, watermark_type="text", text="TEST"
        )

        # 应该只处理有效文件
        assert len(results) == 1
