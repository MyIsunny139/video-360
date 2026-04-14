"""鱼眼相机标定模块 - 棋盘格标定与畸变参数计算"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import CalibrationConfig

logger = logging.getLogger(__name__)


class FisheyeCalibrator:
    """鱼眼镜头标定器，使用棋盘格图案"""

    def __init__(self, config: CalibrationConfig):
        self.config = config
        self.board_rows, self.board_cols = config.checkerboard_size
        self.square_size = config.square_size_mm

        # 准备3D世界坐标点
        self.obj_point: np.ndarray = np.zeros(
            (self.board_rows * self.board_cols, 1, 3), dtype=np.float64
        )
        self.obj_point[:, 0, :2] = (
            np.mgrid[0 : self.board_rows, 0 : self.board_cols].T.reshape(-1, 2) * self.square_size
        )

    def calibrate_from_camera(self, cap: cv2.VideoCapture) -> dict:
        """从实时摄像头采集棋盘格图像进行标定

        按 's' 保存当前帧用于标定，按 'q' 结束采集并计算。
        """
        obj_points: list[Any] = []
        img_points: list[Any] = []
        img_shape: tuple[int, int] | None = None

        logger.info(
            f"开始标定采集 (需要 {self.config.num_samples} 张图片)。"
            f"按 's' 保存当前帧，按 'q' 提前结束。"
        )

        while len(obj_points) < self.config.num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if img_shape is None:
                img_shape = (gray.shape[1], gray.shape[0])

            found, corners = cv2.findChessboardCorners(
                gray,
                (self.board_rows, self.board_cols),
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
            )

            display = frame.copy()  # type: ignore[union-attr]
            if found:
                cv2.drawChessboardCorners(
                    display, (self.board_rows, self.board_cols), corners, found
                )

            cv2.putText(
                display,
                f"已采集: {len(obj_points)}/{self.config.num_samples}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Calibration", display)

            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and found:
                corners_refined = cv2.cornerSubPix(
                    gray,
                    corners,
                    (5, 5),
                    (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
                )
                obj_points.append(self.obj_point)
                img_points.append(corners_refined)
                logger.info(f"  采集第 {len(obj_points)} 张")

        cv2.destroyWindow("Calibration")

        if len(obj_points) < 5:
            raise RuntimeError(f"标定图片不足 (仅采集 {len(obj_points)} 张，至少需要5张)")

        return self._compute_calibration(obj_points, img_points, img_shape)  # type: ignore[arg-type]

    def calibrate_from_images(self, image_dir: str) -> dict:
        """从本地图片目录进行离线标定"""
        obj_points: list[Any] = []
        img_points: list[Any] = []
        img_shape: tuple[int, int] | None = None

        image_path = Path(image_dir)
        patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
        files: list[Any] = []
        for pat in patterns:
            files.extend(image_path.glob(pat))
        files.sort()

        for fpath in files:
            img = cv2.imread(str(fpath))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if img_shape is None:
                img_shape = (gray.shape[1], gray.shape[0])

            found, corners = cv2.findChessboardCorners(
                gray,
                (self.board_rows, self.board_cols),
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
            )
            if found:
                corners_refined = cv2.cornerSubPix(
                    gray,
                    corners,
                    (5, 5),
                    (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
                )
                obj_points.append(self.obj_point)
                img_points.append(corners_refined)
                logger.info(f"  标定图片: {fpath.name}")

        if len(obj_points) < 5:
            raise RuntimeError(f"可用标定图片不足 (仅找到 {len(obj_points)} 张)")

        return self._compute_calibration(obj_points, img_points, img_shape)  # type: ignore[arg-type]

    def _compute_calibration(
        self,
        obj_points: list,
        img_points: list,
        img_shape: tuple,
    ) -> dict:
        """使用鱼眼模型计算标定参数"""
        K = np.zeros((3, 3))
        D = np.zeros((4, 1))

        calibration_flags = (
            cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
            + cv2.fisheye.CALIB_CHECK_COND
            + cv2.fisheye.CALIB_FIX_SKEW
        )

        rms, K, D, _rvecs, _tvecs = cv2.fisheye.calibrate(
            obj_points,
            img_points,
            img_shape,
            K,
            D,
            flags=calibration_flags,
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6),
        )

        logger.info(f"标定完成，RMS误差: {rms:.4f}")
        return {
            "K": K,
            "D": D,
            "image_size": img_shape,
            "rms_error": rms,
        }

    def save_calibration(self, front_data: dict, rear_data: dict, filepath: str) -> None:
        """保存双摄像头标定数据"""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(path),
            front_K=front_data["K"],
            front_D=front_data["D"],
            front_size=np.array(front_data["image_size"]),
            rear_K=rear_data["K"],
            rear_D=rear_data["D"],
            rear_size=np.array(rear_data["image_size"]),
        )
        logger.info(f"标定数据已保存到: {filepath}")

    @staticmethod
    def load_calibration(filepath: str) -> tuple[dict, dict]:
        """加载已有的标定数据"""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"标定文件不存在: {filepath}")
        data = np.load(str(path))
        front = {
            "K": data["front_K"],
            "D": data["front_D"],
            "image_size": tuple(data["front_size"]),
        }
        rear = {
            "K": data["rear_K"],
            "D": data["rear_D"],
            "image_size": tuple(data["rear_size"]),
        }
        return front, rear
