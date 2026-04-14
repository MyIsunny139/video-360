"""展开模块单元测试"""

import numpy as np
import pytest

from video360.unwarp import FisheyeUnwarper, create_unwarper_pair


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


def test_rear_unwarper_is_rear_flag(dummy_calibration):
    """后摄展开器 is_rear=True 的映射表形状与前摄相同"""
    K, D = dummy_calibration
    rear_unwarper = FisheyeUnwarper(
        K=K,
        D=D,
        fov_degrees=220,
        input_size=(640, 480),
        output_width=200,
        output_height=100,
        is_rear=True,
    )
    assert rear_unwarper._map_x.shape == (100, 200)
    assert rear_unwarper._map_y.shape == (100, 200)
    assert rear_unwarper.is_rear is True


def test_front_rear_map_differ(dummy_calibration):
    """前后摄展开器在相同参数下应产生不同的映射表（因为坐标旋转180°）"""
    K, D = dummy_calibration
    front = FisheyeUnwarper(
        K=K,
        D=D,
        fov_degrees=220,
        input_size=(640, 480),
        output_width=200,
        output_height=100,
        is_rear=False,
    )
    rear = FisheyeUnwarper(
        K=K,
        D=D,
        fov_degrees=220,
        input_size=(640, 480),
        output_width=200,
        output_height=100,
        is_rear=True,
    )
    # 前后摄映射表不同（后摄绕Y轴旋转180°）
    assert not np.allclose(front._map_x, rear._map_x, equal_nan=False)


def test_rear_center_maps_to_back(dummy_calibration):
    """后摄展开器在全景图中心列（经度=0，前方）应全为黑（FOV超出范围）。
    而在全景图两端（经度=±180°，后方）应有有效的映射值。"""
    K, D = dummy_calibration
    out_w, out_h = 200, 100
    rear = FisheyeUnwarper(
        K=K,
        D=D,
        fov_degrees=220,
        input_size=(640, 480),
        output_width=out_w,
        output_height=out_h,
        is_rear=True,
    )
    center_col = out_w // 2
    # 全景图中间列（经度≈0°，前方）对后摄来说超出FOV → 全部为-1（黑）
    assert np.all(rear._map_x[:, center_col] < 0)

    # 全景图边缘列（经度≈±180°，后方）应落在后摄鱼眼图像范围内
    left_col = 0
    valid_left = rear._map_x[:, left_col] >= 0
    assert valid_left.any(), "全景图左端（后方）应有有效映射"


def test_create_unwarper_pair(dummy_calibration):
    """create_unwarper_pair 应正确创建前后展开器对"""
    K, D = dummy_calibration
    calib = {"K": K, "D": D, "image_size": (640, 480)}

    front_u, rear_u = create_unwarper_pair(
        front_calib=calib,
        rear_calib=calib,
        front_fov=220.0,
        rear_fov=220.0,
        output_width=200,
        output_height=100,
    )
    assert isinstance(front_u, FisheyeUnwarper)
    assert isinstance(rear_u, FisheyeUnwarper)
    assert front_u.is_rear is False
    assert rear_u.is_rear is True
    assert front_u._map_x.shape == (100, 200)
    assert rear_u._map_x.shape == (100, 200)
