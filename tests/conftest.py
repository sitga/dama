"""pytest fixtures."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def temp_dir():
    """创建临时目录."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_image_path(temp_dir):
    """创建测试用图片."""
    # 创建一张彩色测试图片
    img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    path = temp_dir / "test_image.jpg"
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def sample_image_array():
    """创建测试用图片数组."""
    return np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)


@pytest.fixture
def corrupted_image_path(temp_dir):
    """创建损坏的图片文件."""
    path = temp_dir / "corrupted.jpg"
    path.write_text("not a valid image")
    return path


@pytest.fixture
def transparent_image_path(temp_dir):
    """创建带透明通道的图片."""
    # 创建RGBA图片
    img = np.random.randint(0, 255, (100, 100, 4), dtype=np.uint8)
    img[:, :, 3] = 128  # 半透明
    pil_img = Image.fromarray(img, mode="RGBA")
    path = temp_dir / "transparent.png"
    pil_img.save(path)
    return path


@pytest.fixture
def sample_qrcode_path(temp_dir):
    """创建包含二维码的测试图片."""
    import qrcode

    # 生成二维码
    qr = qrcode.QRCode(version=1, box_size=10, border=2)
    qr.add_data("https://example.com")
    qr.make(fit=True)

    # 保存为图片
    img = qr.make_image(fill_color="black", back_color="white")
    path = temp_dir / "qrcode.png"
    img.save(path)
    return path


@pytest.fixture
def sample_face_image_path(temp_dir):
    """创建包含人脸区域的测试图片 (简化版,用椭圆模拟)."""
    # 创建一张图片,用深色椭圆模拟人脸区域
    img = np.ones((400, 400, 3), dtype=np.uint8) * 200  # 浅色背景

    # 画一个椭圆作为"人脸"
    center = (200, 200)
    axes = (80, 100)
    color = (80, 60, 50)  # 肤色
    cv2.ellipse(img, center, axes, 0, 0, 360, color, -1)

    # 添加一些特征 (眼睛)
    cv2.circle(img, (170, 180), 10, (30, 30, 30), -1)
    cv2.circle(img, (230, 180), 10, (30, 30, 30), -1)

    path = temp_dir / "face_image.jpg"
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def watermark_image_path(temp_dir):
    """创建水印图片."""
    from PIL import ImageDraw, ImageFont

    # 创建透明背景的水印
    img = np.zeros((100, 200, 4), dtype=np.uint8)
    img[:, :, :3] = 255  # 白色
    img[:, :, 3] = 200  # 半透明

    # 添加文字
    pil_img = Image.fromarray(img, mode="RGBA")
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except:
        font = ImageFont.load_default()
    draw.text((10, 30), "WATERMARK", fill=(0, 0, 0, 255), font=font)

    path = temp_dir / "watermark.png"
    pil_img.save(path)
    return path
