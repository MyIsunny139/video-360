"""配置模块单元测试"""

import json
import tempfile
from pathlib import Path

import pytest

from video360.config import load_config, AppConfig


@pytest.fixture
def sample_config_file(tmp_path: Path) -> str:
    cfg = {
        "cameras": {
            "front": {"device_id": 0, "fov_degrees": 220, "resolution": [1920, 1080]},
            "rear": {"device_id": 1, "fov_degrees": 220, "resolution": [1920, 1080]},
        },
        "calibration": {
            "checkerboard_size": [9, 6],
            "square_size_mm": 25.0,
            "num_samples": 30,
            "calibration_file": "config/calibration_data.npz",
        },
        "stitching": {
            "output_width": 3840,
            "output_height": 1920,
            "blend_width_ratio": 0.05,
            "projection": "equirectangular",
        },
        "output": {
            "display": True,
            "record": False,
            "record_path": "output/panorama.mp4",
            "record_fps": 30,
            "record_codec": "mp4v",
        },
    }
    filepath = tmp_path / "test_config.json"
    filepath.write_text(json.dumps(cfg), encoding="utf-8")
    return str(filepath)


def test_load_config(sample_config_file: str):
    config = load_config(sample_config_file)
    assert isinstance(config, AppConfig)
    assert config.front_camera.device_id == 0
    assert config.rear_camera.fov_degrees == 220
    assert config.stitching.output_width == 3840


def test_load_config_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.json")
