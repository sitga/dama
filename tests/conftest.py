import pytest
import cv2
import numpy as np
import os
import tempfile


@pytest.fixture(scope="session")
def test_image_dir():
    """测试图片目录"""
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "test_images")


@pytest.fixture(scope="session")
def output_dir():
    """输出目录"""
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")


@pytest.fixture
def temp_output_dir():
    """临时输出目录"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_image():
    """创建一个简单的测试图像"""
    # 创建一个500x500的白色图像
    img = np.ones((500, 500, 3), dtype=np.uint8) * 255
    return img


@pytest.fixture
def test_image_path(test_image_dir):
    """测试图片路径"""
    return os.path.join(test_image_dir, "test.jpg")


@pytest.fixture
def corrupted_image_path(test_image_dir):
    """损坏的测试图片路径"""
    return os.path.join(test_image_dir, "corrupted.jpg")


@pytest.fixture
def transparent_image_path(test_image_dir):
    """透明图片路径"""
    return os.path.join(test_image_dir, "transparent.png")
