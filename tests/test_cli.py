import pytest
import os
import numpy as np
from typer.testing import CliRunner
from PIL import Image

from image_desensitizer.cli import app
from image_desensitizer.utils import save_image

runner = CliRunner()


class TestCliCommands:
    """测试命令行接口"""
    
    def test_help_command(self):
        """测试帮助命令"""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "图片自动化脱敏工具" in result.stdout
    
    def test_detect_help(self):
        """测试detect命令帮助"""
        result = runner.invoke(app, ["detect", "--help"])
        assert result.exit_code == 0
        assert "检测图片中的人脸" in result.stdout
    
    def test_desensitize_help(self):
        """测试desensitize命令帮助"""
        result = runner.invoke(app, ["desensitize", "--help"])
        assert result.exit_code == 0
        assert "对图片进行脱敏处理" in result.stdout
    
    def test_watermark_help(self):
        """测试watermark命令帮助"""
        result = runner.invoke(app, ["watermark", "--help"])
        assert result.exit_code == 0
        assert "批量添加水印" in result.stdout
    
    def test_check_help(self):
        """测试check命令帮助"""
        result = runner.invoke(app, ["check", "--help"])
        assert result.exit_code == 0
        assert "检查图片健康状态" in result.stdout


class TestCliWithImages:
    """使用实际图片测试CLI"""
    
    def test_detect_command_with_image(self, temp_output_dir, sample_image):
        """测试detect命令"""
        img_path = os.path.join(temp_output_dir, "test.jpg")
        save_image(sample_image, img_path)
        
        result = runner.invoke(app, ["detect", img_path])
        
        # 命令应该成功执行（即使没有检测到人脸）
        assert result.exit_code == 0
        assert "检测结果" in result.stdout
        assert "人脸数量: 0" in result.stdout
    
    def test_desensitize_command(self, temp_output_dir, sample_image):
        """测试desensitize命令"""
        img_path = os.path.join(temp_output_dir, "test.jpg")
        save_image(sample_image, img_path)
        
        output_dir = os.path.join(temp_output_dir, "output")
        
        result = runner.invoke(app, [
            "desensitize", img_path,
            "--output-dir", output_dir,
            "--mask-type", "pixelate"
        ])
        
        assert result.exit_code == 0
        
        # 检查输出文件是否存在
        output_file = os.path.join(output_dir, "test.jpg")
        assert os.path.exists(output_file)
    
    def test_desensitize_with_blur(self, temp_output_dir, sample_image):
        """测试使用模糊的脱敏命令"""
        img_path = os.path.join(temp_output_dir, "test.jpg")
        save_image(sample_image, img_path)
        
        output_dir = os.path.join(temp_output_dir, "output_blur")
        
        result = runner.invoke(app, [
            "desensitize", img_path,
            "--output-dir", output_dir,
            "--mask-type", "blur"
        ])
        
        assert result.exit_code == 0
        assert os.path.exists(os.path.join(output_dir, "test.jpg"))
    
    def test_desensitize_with_cover(self, temp_output_dir, sample_image):
        """测试使用覆盖的脱敏命令"""
        img_path = os.path.join(temp_output_dir, "test.jpg")
        save_image(sample_image, img_path)
        
        output_dir = os.path.join(temp_output_dir, "output_cover")
        
        result = runner.invoke(app, [
            "desensitize", img_path,
            "--output-dir", output_dir,
            "--mask-type", "cover",
            "--cover-color", "255,0,0"
        ])
        
        assert result.exit_code == 0
        assert os.path.exists(os.path.join(output_dir, "test.jpg"))
    
    def test_watermark_command(self, temp_output_dir, sample_image):
        """测试水印命令"""
        img_path = os.path.join(temp_output_dir, "test.jpg")
        save_image(sample_image, img_path)
        
        output_dir = os.path.join(temp_output_dir, "output_watermark")
        
        result = runner.invoke(app, [
            "watermark", img_path,
            "--text", "CONFIDENTIAL",
            "--output-dir", output_dir,
            "--position", "center",
            "--opacity", "0.5"
        ])
        
        assert result.exit_code == 0
        assert os.path.exists(os.path.join(output_dir, "test.jpg"))
    
    def test_check_command(self, temp_output_dir, sample_image):
        """测试check命令"""
        img_path = os.path.join(temp_output_dir, "test.jpg")
        save_image(sample_image, img_path)
        
        result = runner.invoke(app, ["check", img_path])
        
        assert result.exit_code == 0
        assert "健康" in result.stdout or "正常" in result.stdout


class TestBatchProcessing:
    """测试批量处理"""
    
    def test_process_directory(self, temp_output_dir, sample_image):
        """测试目录处理"""
        # 创建多个测试图片
        for i in range(3):
            img_path = os.path.join(temp_output_dir, f"test_{i}.jpg")
            save_image(sample_image, img_path)
        
        output_dir = os.path.join(temp_output_dir, "batch_output")
        
        result = runner.invoke(app, [
            "desensitize", temp_output_dir,
            "--output-dir", output_dir
        ])
        
        assert result.exit_code == 0
        
        # 检查输出文件
        for i in range(3):
            assert os.path.exists(os.path.join(output_dir, f"test_{i}.jpg"))
    
    def test_watermark_directory(self, temp_output_dir, sample_image):
        """测试目录水印"""
        # 创建多个测试图片
        for i in range(2):
            img_path = os.path.join(temp_output_dir, f"img_{i}.jpg")
            save_image(sample_image, img_path)
        
        output_dir = os.path.join(temp_output_dir, "watermark_output")
        
        result = runner.invoke(app, [
            "watermark", temp_output_dir,
            "--text", "BATCH_WATERMARK",
            "--output-dir", output_dir
        ])
        
        assert result.exit_code == 0
        
        # 检查输出文件
        for i in range(2):
            assert os.path.exists(os.path.join(output_dir, f"img_{i}.jpg"))
    
    def test_check_directory(self, temp_output_dir, sample_image):
        """测试目录检查"""
        # 创建多个测试图片
        for i in range(2):
            img_path = os.path.join(temp_output_dir, f"check_{i}.jpg")
            save_image(sample_image, img_path)
        
        result = runner.invoke(app, ["check", temp_output_dir])
        
        assert result.exit_code == 0
        assert "检查完成" in result.stdout


class TestErrorHandling:
    """测试错误处理"""
    
    def test_detect_nonexistent_file(self):
        """测试检测不存在的文件"""
        result = runner.invoke(app, ["detect", "nonexistent.jpg"])
        # 错误处理会导致退出码为1
        assert result.exit_code == 1
        # 错误信息可能在stdout或stderr中
        assert "不存在" in (result.stdout + result.stderr) or "exist" in (result.stdout + result.stderr)
    
    def test_desensitize_nonexistent_path(self):
        """测试脱敏不存在的路径"""
        result = runner.invoke(app, [
            "desensitize", "nonexistent_path",
            "--output-dir", "output"
        ])
        assert result.exit_code == 1
    
    def test_watermark_nonexistent_path(self):
        """测试水印不存在的路径"""
        result = runner.invoke(app, [
            "watermark", "nonexistent_path",
            "--text", "TEST",
            "--output-dir", "output"
        ])
        assert result.exit_code == 1
    
    def test_check_nonexistent_path(self):
        """测试检查不存在的路径"""
        result = runner.invoke(app, ["check", "nonexistent_path"])
        assert result.exit_code == 1
    
    def test_invalid_color_format(self, temp_output_dir, sample_image):
        """测试无效的颜色格式"""
        img_path = os.path.join(temp_output_dir, "test.jpg")
        save_image(sample_image, img_path)
        
        output_dir = os.path.join(temp_output_dir, "output")
        
        result = runner.invoke(app, [
            "desensitize", img_path,
            "--output-dir", output_dir,
            "--mask-type", "cover",
            "--cover-color", "invalid_color"
        ])
        
        # 颜色格式错误应该导致退出
        assert result.exit_code == 1
        # 错误信息可能在stdout或stderr中
        assert "颜色格式应为" in (result.stdout + result.stderr) or "Invalid" in (result.stdout + result.stderr)
