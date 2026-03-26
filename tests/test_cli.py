"""CLI测试."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from typer.testing import CliRunner

from image_desensitizer.cli import app

runner = CliRunner()


class TestCLIProcess:
    """测试 process 命令."""

    def test_process_single_file(self, sample_image_array, temp_dir):
        """测试处理单个文件."""
        import cv2

        input_path = temp_dir / "input.jpg"
        cv2.imwrite(str(input_path), sample_image_array)

        result = runner.invoke(app, ["process", str(input_path)])
        assert result.exit_code == 0
        assert "处理完成" in result.output

    def test_process_with_output(self, sample_image_array, temp_dir):
        """测试带输出路径的处理."""
        import cv2

        input_path = temp_dir / "input.jpg"
        output_path = temp_dir / "output.jpg"
        cv2.imwrite(str(input_path), sample_image_array)

        result = runner.invoke(
            app, ["process", str(input_path), "--output", str(output_path)]
        )
        assert result.exit_code == 0
        assert output_path.exists()

    def test_process_directory(self, sample_image_array, temp_dir):
        """测试处理目录."""
        import cv2

        input_dir = temp_dir / "input"
        input_dir.mkdir()
        for i in range(3):
            cv2.imwrite(str(input_dir / f"img_{i}.jpg"), sample_image_array)

        result = runner.invoke(app, ["process", str(input_dir)])
        assert result.exit_code == 0
        assert "处理完成" in result.output

    def test_process_nonexistent_file(self, temp_dir):
        """测试处理不存在的文件."""
        result = runner.invoke(app, ["process", str(temp_dir / "nonexistent.jpg")])
        assert result.exit_code == 1
        assert "不存在" in result.output

    def test_process_with_method(self, sample_image_array, temp_dir):
        """测试指定处理方法."""
        import cv2

        input_path = temp_dir / "input.jpg"
        cv2.imwrite(str(input_path), sample_image_array)

        result = runner.invoke(app, ["process", str(input_path), "--method", "gaussian"])
        assert result.exit_code == 0

    def test_process_preview_mode(self, sample_image_array, temp_dir):
        """测试预览模式."""
        import cv2

        input_path = temp_dir / "input.jpg"
        cv2.imwrite(str(input_path), sample_image_array)

        result = runner.invoke(app, ["process", str(input_path), "--preview"])
        assert result.exit_code == 0

    def test_process_no_detectors(self, sample_image_array, temp_dir):
        """测试禁用所有检测器."""
        import cv2

        input_path = temp_dir / "input.jpg"
        cv2.imwrite(str(input_path), sample_image_array)

        result = runner.invoke(
            app, ["process", str(input_path), "--no-faces", "--no-qrcodes"]
        )
        assert result.exit_code == 0


class TestCLIDetect:
    """测试 detect 命令."""

    def test_detect_single_file(self, sample_image_array, temp_dir):
        """测试检测单个文件."""
        import cv2

        input_path = temp_dir / "input.jpg"
        cv2.imwrite(str(input_path), sample_image_array)

        result = runner.invoke(app, ["detect", str(input_path)])
        assert result.exit_code == 0

    def test_detect_nonexistent_file(self, temp_dir):
        """测试检测不存在的文件."""
        result = runner.invoke(app, ["detect", str(temp_dir / "nonexistent.jpg")])
        assert result.exit_code == 1

    def test_detect_directory_error(self, temp_dir):
        """测试检测目录应该报错."""
        input_dir = temp_dir / "input"
        input_dir.mkdir()

        result = runner.invoke(app, ["detect", str(input_dir)])
        assert result.exit_code == 1
        assert "只支持单个图片文件" in result.output


class TestCLIWatermark:
    """测试 watermark 命令."""

    def test_watermark_text(self, sample_image_array, temp_dir):
        """测试文字水印."""
        import cv2

        input_path = temp_dir / "input.jpg"
        output_dir = temp_dir / "output"
        cv2.imwrite(str(input_path), sample_image_array)

        result = runner.invoke(
            app,
            [
                "watermark",
                str(input_path),
                "--output",
                str(output_dir),
                "--type",
                "text",
                "--text",
                "TEST",
            ],
        )
        assert result.exit_code == 0
        assert "处理完成" in result.output

    def test_watermark_text_missing_text(self, sample_image_array, temp_dir):
        """测试文字水印缺少文字参数."""
        import cv2

        input_path = temp_dir / "input.jpg"
        output_dir = temp_dir / "output"
        cv2.imwrite(str(input_path), sample_image_array)

        result = runner.invoke(
            app,
            [
                "watermark",
                str(input_path),
                "--output",
                str(output_dir),
                "--type",
                "text",
            ],
        )
        assert result.exit_code == 1
        assert "--text" in result.output

    def test_watermark_image(
        self, sample_image_array, watermark_image_path, temp_dir
    ):
        """测试图片水印."""
        import cv2

        input_path = temp_dir / "input.jpg"
        output_dir = temp_dir / "output"
        cv2.imwrite(str(input_path), sample_image_array)

        result = runner.invoke(
            app,
            [
                "watermark",
                str(input_path),
                "--output",
                str(output_dir),
                "--type",
                "image",
                "--watermark-image",
                str(watermark_image_path),
            ],
        )
        assert result.exit_code == 0

    def test_watermark_directory(self, sample_image_array, temp_dir):
        """测试批量水印."""
        import cv2

        input_dir = temp_dir / "input"
        input_dir.mkdir()
        for i in range(3):
            cv2.imwrite(str(input_dir / f"img_{i}.jpg"), sample_image_array)

        output_dir = temp_dir / "output"

        result = runner.invoke(
            app,
            [
                "watermark",
                str(input_dir),
                "--output",
                str(output_dir),
                "--type",
                "text",
                "--text",
                "BATCH",
            ],
        )
        assert result.exit_code == 0

    def test_watermark_nonexistent_input(self, temp_dir):
        """测试水印不存在的输入."""
        result = runner.invoke(
            app,
            [
                "watermark",
                str(temp_dir / "nonexistent"),
                "--output",
                str(temp_dir / "output"),
                "--type",
                "text",
                "--text",
                "TEST",
            ],
        )
        assert result.exit_code == 1


class TestCLIHelpers:
    """测试CLI辅助函数."""

    def test_get_image_files_single_file(self, sample_image_array, temp_dir):
        """测试获取单个图片文件."""
        import cv2

        from image_desensitizer.cli import _get_image_files

        input_path = temp_dir / "input.jpg"
        cv2.imwrite(str(input_path), sample_image_array)

        files = _get_image_files([input_path])
        assert len(files) == 1
        assert files[0] == input_path

    def test_get_image_files_directory(self, sample_image_array, temp_dir):
        """测试从目录获取图片文件."""
        import cv2

        from image_desensitizer.cli import _get_image_files

        input_dir = temp_dir / "input"
        input_dir.mkdir()
        for i in range(3):
            cv2.imwrite(str(input_dir / f"img_{i}.jpg"), sample_image_array)

        files = _get_image_files([input_dir])
        assert len(files) == 3

    def test_get_image_files_recursive(self, sample_image_array, temp_dir):
        """测试递归获取图片文件."""
        import cv2

        from image_desensitizer.cli import _get_image_files

        input_dir = temp_dir / "input"
        subdir = input_dir / "subdir"
        subdir.mkdir(parents=True)

        cv2.imwrite(str(input_dir / "img1.jpg"), sample_image_array)
        cv2.imwrite(str(subdir / "img2.jpg"), sample_image_array)

        files = _get_image_files([input_dir], recursive=True)
        assert len(files) == 2

    def test_get_image_files_invalid_extension(self, temp_dir):
        """测试过滤无效扩展名."""
        from image_desensitizer.cli import _get_image_files

        txt_file = temp_dir / "test.txt"
        txt_file.write_text("not an image")

        files = _get_image_files([txt_file])
        assert len(files) == 0
