"""采集模块单元测试"""

from video360.capture import Camera, DualCameraCapture
from video360.config import CameraConfig


def test_camera_init():
    cfg = CameraConfig(device_id=0, fov_degrees=220, resolution=(1920, 1080))
    cam = Camera(cfg, name="test")
    assert cam.name == "test"
    assert cam.is_opened() is False


def test_camera_release_when_not_opened():
    cfg = CameraConfig(device_id=0, fov_degrees=220, resolution=(1920, 1080))
    cam = Camera(cfg)
    cam.release()  # 不应抛异常
    assert cam.is_opened() is False


def test_dual_camera_init():
    front = CameraConfig(device_id=0, fov_degrees=220, resolution=(1920, 1080))
    rear = CameraConfig(device_id=1, fov_degrees=220, resolution=(1920, 1080))
    dc = DualCameraCapture(front, rear)
    assert dc.is_opened() is False
