"""标定模块单元测试"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from video360.calibration import FisheyeCalibrator


def test_save_and_load_calibration(tmp_path: Path):
    """验证标定数据的序列化/反序列化一致性"""
    from video360.config import CalibrationConfig

    config = CalibrationConfig(
        checkerboard_size=(9, 6),
        square_size_mm=25.0,
        num_samples=30,
        calibration_file=str(tmp_path / "calib.npz"),
    )
    calibrator = FisheyeCalibrator(config)

    front_data = {
        "K": np.eye(3) * 500,
        "D": np.array([[0.1], [0.2], [0.3], [0.4]]),
        "image_size": (1920, 1080),
    }
    rear_data = {
        "K": np.eye(3) * 600,
        "D": np.array([[0.5], [0.6], [0.7], [0.8]]),
        "image_size": (1920, 1080),
    }

    calibrator.save_calibration(front_data, rear_data, config.calibration_file)
    loaded_front, loaded_rear = FisheyeCalibrator.load_calibration(config.calibration_file)

    np.testing.assert_array_almost_equal(loaded_front["K"], front_data["K"])
    np.testing.assert_array_almost_equal(loaded_front["D"], front_data["D"])
    np.testing.assert_array_almost_equal(loaded_rear["K"], rear_data["K"])
    np.testing.assert_array_almost_equal(loaded_rear["D"], rear_data["D"])


def test_load_calibration_missing_file():
    with pytest.raises(FileNotFoundError):
        FisheyeCalibrator.load_calibration("/nonexistent/calib.npz")


def test_obj_point_shape():
    from video360.config import CalibrationConfig

    config = CalibrationConfig(
        checkerboard_size=(9, 6),
        square_size_mm=25.0,
        num_samples=10,
        calibration_file="dummy.npz",
    )
    calibrator = FisheyeCalibrator(config)
    assert calibrator.obj_point.shape == (54, 1, 3)
