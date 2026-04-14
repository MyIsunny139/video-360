"""相机采集模块 - 管理摄像头的打开、读帧和释放"""

from __future__ import annotations

import cv2
import numpy as np

from .config import CameraConfig


class Camera:
    """单个摄像头封装"""

    def __init__(self, config: CameraConfig, name: str = "camera"):
        self.config = config
        self.name = name
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.config.device_id)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 {self.name} (设备ID: {self.config.device_id})")
        w, h = self.config.resolution
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    def read(self) -> np.ndarray:
        if self._cap is None:
            raise RuntimeError(f"摄像头 {self.name} 尚未打开")
        ret, frame = self._cap.read()
        if not ret:
            raise RuntimeError(f"摄像头 {self.name} 读帧失败")
        return frame

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class DualCameraCapture:
    """双摄像头同步采集"""

    def __init__(self, front_cfg: CameraConfig, rear_cfg: CameraConfig):
        self.front = Camera(front_cfg, "前摄像头")
        self.rear = Camera(rear_cfg, "后摄像头")

    def open(self) -> None:
        self.front.open()
        try:
            self.rear.open()
        except Exception:
            self.front.release()
            raise

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        return self.front.read(), self.rear.read()

    def is_opened(self) -> bool:
        return self.front.is_opened() and self.rear.is_opened()

    def release(self) -> None:
        self.front.release()
        self.rear.release()
