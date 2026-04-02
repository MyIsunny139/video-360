"""展开模块单元测试"""

import numpy as np
import pytest

from video360.unwarp import FisheyeUnwarper


@pytest.fixture
def dummy_calibration():
    """生成一组虚拟标定参数用于测试"""
    K = np.array(
        [
            [500.0, 0.0, 320.0],
            [0.0, 500.0, 240.0],
            [0.0, 0.0, 1.0],
        ]
    )
    D = np.array([[0.01], [-0.02], [0.003], [-0.001]])
    return K, D


def test_unwarper_map_shape(dummy_calibration):
    K, D = dummy_calibration
    unwarper = FisheyeUnwarper(
        K=K,
        D=D,
        fov_degrees=220,
        input_size=(640, 480),
        output_width=800,
        output_height=400,
    )
    assert unwarper._map_x.shape == (400, 800)
    assert unwarper._map_y.shape == (400, 800)


def test_unwarper_remap_output(dummy_calibration):
    K, D = dummy_calibration
    unwarper = FisheyeUnwarper(
        K=K,
        D=D,
        fov_degrees=220,
        input_size=(640, 480),
        output_width=200,
        output_height=100,
    )
    fake_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = unwarper.unwarp(fake_img)
    assert result.shape == (100, 200, 3)
    assert result.dtype == np.uint8
