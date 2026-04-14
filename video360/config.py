"""配置管理模块 - 加载和验证项目配置"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CameraConfig:
    device_id: int
    fov_degrees: float
    resolution: tuple[int, int]


@dataclass
class CalibrationConfig:
    checkerboard_size: tuple[int, int]
    square_size_mm: float
    num_samples: int
    calibration_file: str


@dataclass
class StitchingConfig:
    output_width: int
    output_height: int
    blend_width_ratio: float
    projection: str


@dataclass
class OutputConfig:
    display: bool
    record: bool
    record_path: str
    record_fps: int
    record_codec: str


@dataclass
class AppConfig:
    front_camera: CameraConfig
    rear_camera: CameraConfig
    calibration: CalibrationConfig
    stitching: StitchingConfig
    output: OutputConfig


def load_config(config_path: str | None = None) -> AppConfig:
    """加载配置文件，如未指定则使用默认路径"""
    if config_path is None:
        config_path = str(Path(__file__).parent.parent / "config" / "default.json")

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    front = raw["cameras"]["front"]
    rear = raw["cameras"]["rear"]
    cal = raw["calibration"]
    stitch = raw["stitching"]
    out = raw["output"]

    return AppConfig(
        front_camera=CameraConfig(
            device_id=front["device_id"],
            fov_degrees=front["fov_degrees"],
            resolution=tuple(front["resolution"]),
        ),
        rear_camera=CameraConfig(
            device_id=rear["device_id"],
            fov_degrees=rear["fov_degrees"],
            resolution=tuple(rear["resolution"]),
        ),
        calibration=CalibrationConfig(
            checkerboard_size=tuple(cal["checkerboard_size"]),
            square_size_mm=cal["square_size_mm"],
            num_samples=cal["num_samples"],
            calibration_file=cal["calibration_file"],
        ),
        stitching=StitchingConfig(
            output_width=stitch["output_width"],
            output_height=stitch["output_height"],
            blend_width_ratio=stitch["blend_width_ratio"],
            projection=stitch["projection"],
        ),
        output=OutputConfig(
            display=out["display"],
            record=out["record"],
            record_path=out["record_path"],
            record_fps=out["record_fps"],
            record_codec=out["record_codec"],
        ),
    )
