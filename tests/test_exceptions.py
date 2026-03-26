"""异常处理测试."""

import os
from pathlib import Path

import pytest

from image_desensitizer.exceptions import (
    CorruptedImageError,
    DetectionError,
    ImageDesensitizeError,
    PermissionError,
    ProcessingError,
    TransparentImageError,
)


class TestExceptions:
    """测试自定义异常类."""

    def test_base_exception(self):
        """测试基础异常."""
        with pytest.raises(ImageDesensitizeError):
            raise ImageDesensitizeError("test error")

    def test_corrupted_image_error(self):
        """测试图片损坏异常."""
        path = "/path/to/image.jpg"
        error = CorruptedImageError(path)

        assert error.path == path
        assert path in error.message
        assert str(error) == error.message

    def test_corrupted_image_error_custom_message(self):
        """测试自定义消息的图片损坏异常."""
        path = "/path/to/image.jpg"
        custom_msg = "Custom error message"
        error = CorruptedImageError(path, custom_msg)

        assert error.message == custom_msg

    def test_transparent_image_error(self):
        """测试透明图片异常."""
        path = "/path/to/transparent.png"
        error = TransparentImageError(path)

        assert error.path == path
        assert path in error.message

    def test_permission_error(self):
        """测试权限异常."""
        path = "/path/to/protected.jpg"
        error = PermissionError(path)

        assert error.path == path
        assert path in error.message

    def test_detection_error(self):
        """测试检测异常."""
        msg = "Detection failed"
        error = DetectionError(msg)

        assert error.message == msg
        assert str(error) == msg

    def test_processing_error(self):
        """测试处理异常."""
        msg = "Processing failed"
        error = ProcessingError(msg)

        assert error.message == msg
        assert str(error) == msg

    def test_exception_inheritance(self):
        """测试异常继承关系."""
        assert issubclass(CorruptedImageError, ImageDesensitizeError)
        assert issubclass(TransparentImageError, ImageDesensitizeError)
        assert issubclass(PermissionError, ImageDesensitizeError)
        assert issubclass(DetectionError, ImageDesensitizeError)
        assert issubclass(ProcessingError, ImageDesensitizeError)
