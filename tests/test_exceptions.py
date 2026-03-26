"""测试异常处理模块"""

import pytest

from dama.exceptions import (
    DamaError,
    ImageCorruptedError,
    TransparentImageError,
    PermissionDeniedError,
    UnsupportedFormatError,
    DetectionError,
    ProcessingError
)


class TestExceptions:
    """测试自定义异常"""

    def test_dama_error(self):
        error = DamaError("Test error")
        assert str(error) == "Test error"

    def test_image_corrupted_error(self):
        error = ImageCorruptedError("/path/to/image.jpg")
        assert error.path == "/path/to/image.jpg"
        assert "损坏" in str(error)

    def test_image_corrupted_error_custom_message(self):
        error = ImageCorruptedError("/path/to/image.jpg", "自定义错误")
        assert "自定义错误" in str(error)

    def test_transparent_image_error(self):
        error = TransparentImageError("/path/to/image.png")
        assert error.path == "/path/to/image.png"
        assert "透明" in str(error)

    def test_permission_denied_error(self):
        error = PermissionDeniedError("/path/to/image.jpg")
        assert error.path == "/path/to/image.jpg"
        assert "权限" in str(error)

    def test_unsupported_format_error(self):
        error = UnsupportedFormatError("/path/to/image.xyz", fmt=".xyz")
        assert error.path == "/path/to/image.xyz"
        assert error.fmt == ".xyz"
        assert ".xyz" in str(error)

    def test_unsupported_format_error_no_format(self):
        error = UnsupportedFormatError("/path/to/image.xyz")
        assert error.fmt is None

    def test_detection_error(self):
        error = DetectionError("检测失败")
        assert error.message == "检测失败"
        assert str(error) == "检测失败"

    def test_processing_error(self):
        error = ProcessingError("/path/to/image.jpg", "处理失败")
        assert error.path == "/path/to/image.jpg"
        assert "处理失败" in str(error)

    def test_exception_inheritance(self):
        assert issubclass(ImageCorruptedError, DamaError)
        assert issubclass(TransparentImageError, DamaError)
        assert issubclass(PermissionDeniedError, DamaError)
        assert issubclass(UnsupportedFormatError, DamaError)
        assert issubclass(DetectionError, DamaError)
        assert issubclass(ProcessingError, DamaError)

    def test_exception_can_be_raised(self):
        with pytest.raises(DamaError):
            raise ImageCorruptedError("/test/path")

        with pytest.raises(ImageCorruptedError):
            raise ImageCorruptedError("/test/path")

    def test_exception_can_be_caught_as_base(self):
        try:
            raise ImageCorruptedError("/test/path")
        except DamaError as e:
            assert isinstance(e, ImageCorruptedError)
