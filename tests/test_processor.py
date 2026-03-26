"""测试批量处理模块"""

import pytest
import os
import numpy as np
import cv2

from dama.processor import (
    BatchProcessor, ProcessingConfig, ProcessingResult,
    create_processor
)
from dama.masker import MaskType


class TestProcessingConfig:
    """测试ProcessingConfig配置类"""

    def test_default_config(self):
        config = ProcessingConfig()
        assert config.detect_faces is True
        assert config.detect_codes is True
        assert config.mask_type == MaskType.MOSAIC

    def test_custom_config(self):
        config = ProcessingConfig(
            detect_faces=False,
            mask_type=MaskType.BLUR,
            mask_strength=15,
            add_watermark=True,
            watermark_text="Test"
        )
        assert config.detect_faces is False
        assert config.mask_type == MaskType.BLUR
        assert config.mask_strength == 15


class TestProcessingResult:
    """测试ProcessingResult结果类"""

    def test_default_result(self):
        result = ProcessingResult(input_path="test.jpg")
        assert result.input_path == "test.jpg"
        assert result.success is True
        assert result.error is None

    def test_failed_result(self):
        result = ProcessingResult(
            input_path="test.jpg",
            success=False,
            error="Test error"
        )
        assert result.success is False
        assert result.error == "Test error"


class TestBatchProcessor:
    """测试BatchProcessor类"""

    def test_processor_initialization(self):
        config = ProcessingConfig()
        processor = BatchProcessor(config)
        assert processor.config is not None

    def test_process_single_image(self, temp_image_file, temp_dir):
        config = ProcessingConfig(detect_faces=False, detect_codes=False)
        processor = BatchProcessor(config)

        output_path = os.path.join(temp_dir, "output.jpg")
        result = processor.process_single(temp_image_file, output_path)

        assert result.success is True
        assert os.path.exists(output_path)

    def test_process_single_with_faces(self, sample_face_image, temp_dir):
        input_path = os.path.join(temp_dir, "face.jpg")
        cv2.imwrite(input_path, sample_face_image)

        config = ProcessingConfig(detect_faces=True, detect_codes=False)
        processor = BatchProcessor(config)

        result = processor.process_single(input_path)
        assert result.success is True

    def test_process_batch(self, temp_dir):
        from tests.conftest import create_test_images

        input_paths = create_test_images(temp_dir, count=3)
        output_dir = os.path.join(temp_dir, "output")
        os.makedirs(output_dir)

        config = ProcessingConfig(detect_faces=False, detect_codes=False)
        processor = BatchProcessor(config)

        results = processor.process_batch(input_paths, output_dir)

        assert len(results) == 3
        for result in results:
            assert result.success is True

    def test_process_batch_with_progress(self, temp_dir):
        from tests.conftest import create_test_images

        input_paths = create_test_images(temp_dir, count=3)
        progress_calls = []

        def progress_callback(completed, total, result):
            progress_calls.append((completed, total))

        config = ProcessingConfig(detect_faces=False, detect_codes=False)
        processor = BatchProcessor(config)

        results = processor.process_batch(input_paths, progress_callback=progress_callback)

        assert len(progress_calls) == 3

    def test_process_directory(self, temp_dir):
        from tests.conftest import create_test_images

        create_test_images(temp_dir, count=3)
        output_dir = os.path.join(temp_dir, "output")

        config = ProcessingConfig(detect_faces=False, detect_codes=False)
        processor = BatchProcessor(config)

        results = processor.process_directory(temp_dir, output_dir)

        assert len(results) == 3

    def test_process_with_watermark(self, temp_image_file, temp_dir):
        config = ProcessingConfig(
            detect_faces=False,
            detect_codes=False,
            add_watermark=True,
            watermark_text="CONFIDENTIAL"
        )
        processor = BatchProcessor(config)

        output_path = os.path.join(temp_dir, "watermarked.jpg")
        result = processor.process_single(temp_image_file, output_path)

        assert result.success is True
        assert os.path.exists(output_path)


class TestCreateProcessor:
    """测试create_processor便捷函数"""

    def test_create_default_processor(self):
        processor = create_processor()
        assert isinstance(processor, BatchProcessor)

    def test_create_processor_with_options(self):
        processor = create_processor(
            mask_type="blur",
            mask_strength=15,
            detect_faces=False,
            watermark_text="Test"
        )
        assert processor.config.mask_type == MaskType.BLUR
        assert processor.config.mask_strength == 15
        assert processor.config.detect_faces is False
