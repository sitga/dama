"""图片处理模块测试."""

import numpy as np
import pytest

from image_desensitizer.detector import DetectionResult
from image_desensitizer.exceptions import DetectionError, ProcessingError
from image_desensitizer.processor import BlurMethod, ImageProcessor


class TestBlurMethod:
    """测试模糊方法枚举."""

    def test_blur_method_values(self):
        """测试枚举值."""
        assert BlurMethod.MOSAIC.value == "mosaic"
        assert BlurMethod.GAUSSIAN.value == "gaussian"
        assert BlurMethod.SOLID.value == "solid"


class TestImageProcessor:
    """测试图片处理器."""

    def test_processor_initialization(self):
        """测试处理器初始化."""
        processor = ImageProcessor()
        assert processor.detector is not None

    def test_processor_no_faces(self):
        """测试禁用人脸检测."""
        processor = ImageProcessor(detect_faces=False)
        assert processor.detector is not None

    def test_processor_no_qrcodes(self):
        """测试禁用二维码检测."""
        processor = ImageProcessor(detect_qrcodes=False)
        assert processor.detector is not None

    def test_process_mosaic(self, sample_image_array):
        """测试马赛克处理."""
        processor = ImageProcessor()
        result, detections = processor.process(
            sample_image_array, method=BlurMethod.MOSAIC
        )
        assert isinstance(result, np.ndarray)
        assert isinstance(detections, list)
        assert result.shape == sample_image_array.shape

    def test_process_gaussian(self, sample_image_array):
        """测试高斯模糊处理."""
        processor = ImageProcessor()
        result, detections = processor.process(
            sample_image_array, method=BlurMethod.GAUSSIAN
        )
        assert isinstance(result, np.ndarray)
        assert result.shape == sample_image_array.shape

    def test_process_solid(self, sample_image_array):
        """测试纯色覆盖处理."""
        processor = ImageProcessor()
        result, detections = processor.process(
            sample_image_array, method=BlurMethod.SOLID
        )
        assert isinstance(result, np.ndarray)
        assert result.shape == sample_image_array.shape

    def test_process_with_output(self, sample_image_array, temp_dir):
        """测试带输出的处理."""
        processor = ImageProcessor()
        output_path = temp_dir / "output.jpg"
        result, detections = processor.process(
            sample_image_array,
            method=BlurMethod.MOSAIC,
            output_path=output_path,
        )
        assert output_path.exists()

    def test_process_corrupted_image(self, corrupted_image_path):
        """测试处理损坏图片."""
        processor = ImageProcessor()
        with pytest.raises(ProcessingError):
            processor.process(corrupted_image_path)

    def test_process_min_confidence(self, sample_image_array):
        """测试最小置信度过滤."""
        processor = ImageProcessor()
        result, detections = processor.process(
            sample_image_array, min_confidence=0.99
        )
        # 高置信度阈值应该过滤掉大部分检测结果
        assert isinstance(detections, list)

    def test_process_different_methods_per_type(self, sample_image_array):
        """测试不同类型使用不同方法."""
        processor = ImageProcessor()
        result, detections = processor.process(
            sample_image_array,
            method=BlurMethod.MOSAIC,
            face_method=BlurMethod.GAUSSIAN,
            qrcode_method=BlurMethod.SOLID,
        )
        assert isinstance(result, np.ndarray)

    def test_process_batch(self, sample_image_array, temp_dir):
        """测试批量处理."""
        processor = ImageProcessor()

        # 创建多个测试图片
        input_paths = []
        for i in range(3):
            path = temp_dir / f"input_{i}.jpg"
            import cv2

            cv2.imwrite(str(path), sample_image_array)
            input_paths.append(path)

        output_dir = temp_dir / "output"
        results = processor.process_batch(
            input_paths, output_dir, method=BlurMethod.MOSAIC
        )

        assert len(results) == 3
        for output_path, detections in results:
            assert output_path.exists()
            assert isinstance(detections, list)

    def test_process_batch_with_invalid_files(self, sample_image_array, temp_dir):
        """测试批量处理包含无效文件."""
        processor = ImageProcessor()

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
        results = processor.process_batch(input_paths, output_dir)

        # 应该只处理有效文件
        assert len(results) == 1

    def test_preview_detections(self, sample_image_array, temp_dir):
        """测试检测预览."""
        processor = ImageProcessor()
        output_path = temp_dir / "preview.jpg"
        result = processor.preview_detections(
            sample_image_array, output_path=output_path
        )
        assert isinstance(result, np.ndarray)
        assert output_path.exists()

    def test_preview_detections_no_output(self, sample_image_array):
        """测试无输出的检测预览."""
        processor = ImageProcessor()
        result = processor.preview_detections(sample_image_array)
        assert isinstance(result, np.ndarray)

    def test_apply_blur_with_padding(self, sample_image_array):
        """测试带padding的模糊应用."""
        processor = ImageProcessor()
        detection = DetectionResult(
            bbox=(50, 50, 100, 100), confidence=0.9, label="face"
        )
        result = processor._apply_blur(
            sample_image_array,
            detection,
            BlurMethod.MOSAIC,
            None,
            None,
            10,
            51,
            (0, 0, 0),
            padding=10,
        )
        assert isinstance(result, np.ndarray)

    def test_invalid_image_loading(self, temp_dir):
        """测试无效图片加载错误处理."""
        processor = ImageProcessor()
        with pytest.raises(ProcessingError):
            processor.process(temp_dir / "nonexistent.jpg")
