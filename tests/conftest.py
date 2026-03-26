"""测试配置和工具函数"""

import pytest
import numpy as np
import cv2
import os
import tempfile
from pathlib import Path


@pytest.fixture
def sample_image():
    """创建测试用图片"""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[:] = (100, 150, 200)
    return img


@pytest.fixture
def sample_face_image():
    """创建模拟人脸图片 (白色椭圆区域)"""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.ellipse(img, (100, 100), (40, 50), 0, 0, 360, (255, 255, 255), -1)
    return img


@pytest.fixture
def sample_qr_image():
    """创建包含二维码的测试图片"""
    import qrcode
    from PIL import Image

    qr = qrcode.QRCode(version=1, box_size=10, border=2)
    qr.add_data("https://example.com")
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color="black", back_color="white")

    img_array = np.array(qr_img.convert('RGB'))
    return cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)


@pytest.fixture
def transparent_image():
    """创建透明图片"""
    img = np.zeros((100, 100, 4), dtype=np.uint8)
    img[:, :, :3] = (100, 150, 200)
    img[:, :, 3] = 128
    return img


@pytest.fixture
def temp_dir():
    """创建临时目录"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def temp_image_file(sample_image, temp_dir):
    """创建临时图片文件"""
    path = os.path.join(temp_dir, "test_image.jpg")
    cv2.imwrite(path, sample_image)
    return path


@pytest.fixture
def corrupted_image_file(temp_dir):
    """创建损坏的图片文件"""
    path = os.path.join(temp_dir, "corrupted.jpg")
    with open(path, 'wb') as f:
        f.write(b'not an image')
    return path


@pytest.fixture
def transparent_image_file(transparent_image, temp_dir):
    """创建透明图片文件"""
    path = os.path.join(temp_dir, "transparent.png")
    cv2.imwrite(path, transparent_image)
    return path


def create_test_images(directory: str, count: int = 5):
    """批量创建测试图片"""
    paths = []
    for i in range(count):
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        path = os.path.join(directory, f"test_{i}.jpg")
        cv2.imwrite(path, img)
        paths.append(path)
    return paths
