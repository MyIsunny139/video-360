"""鱼眼展开模块 - 将鱼眼图像展开为等距柱状投影（Equirectangular）"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FisheyeUnwarper:
    """将鱼眼图像展开为等距柱状投影的半球图像。

    针对220°视场角的鱼眼镜头，将其映射到等距柱状投影空间，
    覆盖略超过半球的范围(220°/2 = 110°)，两个摄像头
    在水平方向各自覆盖 >180°，重叠区域用于后续融合。

    对于后摄像头（is_rear=True），展开器在投影前将世界坐标系绕Y轴旋转180°，
    使后摄内容（朝后方向）正确映射到等距柱状投影的左右两端（经度±180°附近），
    与前摄内容（中间区域）无缝拼接，无需拼接器额外平移。
    """

    def __init__(
        self,
        K: np.ndarray,
        D: np.ndarray,
        fov_degrees: float,
        input_size: tuple[int, int],
        output_width: int,
        output_height: int,
        is_rear: bool = False,
    ):
        """
        Args:
            K: 鱼眼内参矩阵 3x3
            D: 鱼眼畸变系数 4x1
            fov_degrees: 鱼眼视场角（度）
            input_size: 输入图像尺寸 (width, height)
            output_width: 输出等距柱状投影的宽度（对应360°范围）
            output_height: 输出等距柱状投影的高度
            is_rear: 是否为后摄像头。后摄像头面向后方(-Z)，需要将世界坐标
                     绕Y轴旋转180°(即 x→-x, z→-z)后再投影，使后摄内容
                     正确落在全景图边缘（经度≈±180°），消除左右翻转和
                     180°位移问题。
        """
        self.K = K
        self.D = D
        self.fov_degrees = fov_degrees
        self.input_size = input_size
        self.output_width = output_width
        self.output_height = output_height
        self.is_rear = is_rear

        # 预计算映射表
        self._map_x, self._map_y = self._build_map()

    def _build_map(self) -> tuple[np.ndarray, np.ndarray]:
        """构建从等距柱状投影到鱼眼图像的映射表。

        等距柱状投影坐标 (u, v) -> 球面坐标 (theta, phi) -> 鱼眼图像坐标 (x, y)

        对于后摄像头（is_rear=True），在投影前对3D方向向量应用Y轴180°旋转：
          (x, y, z) → (-x, y, -z)
        这样经度=±180°（全景图边缘）对应的方向向量 z<0 → z_local>0，
        恰好落在后摄鱼眼中心（theta≈0°），使后摄视野正确显示于全景图两端。
        """
        out_w = self.output_width
        out_h = self.output_height

        # 等距柱状投影中的经纬度范围
        # 经度: 完整 360° 范围 [-pi, pi]，超出摄像头 FOV 的区域将由掩码过滤为黑色
        # 纬度: [-pi/2, pi/2]

        # 生成网格
        u = np.arange(out_w, dtype=np.float64)
        v = np.arange(out_h, dtype=np.float64)
        u_grid, v_grid = np.meshgrid(u, v)

        # 映射到经纬度（完整 360° 范围，与拼接器坐标系一致）
        longitude = (u_grid / out_w - 0.5) * 2.0 * np.pi  # [-pi, pi]
        latitude = (0.5 - v_grid / out_h) * np.pi  # [pi/2, -pi/2]

        # 球面坐标 -> 3D方向向量（世界坐标系，前摄面向+Z）
        x = np.cos(latitude) * np.sin(longitude)
        y = -np.sin(latitude)
        z = np.cos(latitude) * np.cos(longitude)

        # 球面方向向量归一化
        points_3d = np.stack([x, y, z], axis=-1).reshape(-1, 3)

        # 后摄像头：面向-Z方向，需绕Y轴旋转180°变换到摄像头局部坐标系
        # 旋转矩阵：x_local = -x_world, y_local = y_world, z_local = -z_world
        # 结果：全景图经度=±180°（后方）→ z_local>0 → theta≈0° → 鱼眼图像中心 ✓
        #       全景图经度=0°（前方）→ z_local<0 → theta≈π → 超出FOV → 黑色 ✓
        if self.is_rear:
            points_3d = points_3d.copy()
            points_3d[:, 0] = -points_3d[:, 0]  # x → -x
            points_3d[:, 2] = -points_3d[:, 2]  # z → -z

        # Compute theta for FOV masking (must be done before projecting, using local frame)
        # theta is the angle between the ray and the optical axis (z-axis in local frame)
        r_local = np.sqrt(points_3d[:, 0] ** 2 + points_3d[:, 1] ** 2)
        theta_local = np.arctan2(r_local, points_3d[:, 2])
        half_fov_rad = np.radians(self.fov_degrees / 2.0)
        outside_fov = (theta_local > half_fov_rad).reshape(out_h, out_w)

        # 将3D点投影到鱼眼图像平面
        map_x, map_y = self._project_to_fisheye(points_3d)

        map_x = map_x.reshape(out_h, out_w).astype(np.float32)
        map_y = map_y.reshape(out_h, out_w).astype(np.float32)

        # 对超出输入范围或超出摄像头FOV的点进行掩码（设为-1使remap时产生黑色）
        in_w, in_h = self.input_size
        mask = (
            (map_x < 0)
            | (map_x >= in_w)
            | (map_y < 0)
            | (map_y >= in_h)
            | outside_fov  # 超出摄像头视场角的点直接置黑
        )
        map_x[mask] = -1
        map_y[mask] = -1

        valid_count = int((~mask).sum())
        logger.debug(
            "%s展开器映射表: 有效像素 %d/%d (%.1f%%)",
            "后摄" if self.is_rear else "前摄",
            valid_count,
            out_w * out_h,
            100.0 * valid_count / (out_w * out_h),
        )

        return map_x, map_y

    def _project_to_fisheye(self, points_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """将3D方向向量投影到鱼眼图像坐标"""
        fx = self.K[0, 0]
        fy = self.K[1, 1]
        cx = self.K[0, 2]
        cy = self.K[1, 2]
        k1, k2, k3, k4 = self.D.flatten()

        x = points_3d[:, 0]
        y = points_3d[:, 1]
        z = points_3d[:, 2]

        # equidistant鱼眼模型
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(r, z)

        # 鱼眼畸变模型: theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
        theta2 = theta * theta
        theta4 = theta2 * theta2
        theta6 = theta2 * theta4
        theta8 = theta4 * theta4
        theta_d = theta * (1 + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8)

        # 归一化方向
        scale = np.zeros_like(r)
        valid = r > 1e-8
        scale[valid] = theta_d[valid] / r[valid]
        # 对于 r ≈ 0 的点，直接位于光轴中心
        scale[~valid] = 1.0

        u = fx * scale * x + cx
        v = fy * scale * y + cy

        return u, v

    def unwarp(self, fisheye_img: np.ndarray) -> np.ndarray:
        """将鱼眼图像展开为等距柱状投影"""
        return cv2.remap(
            fisheye_img,
            self._map_x,
            self._map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )


def create_unwarper_pair(
    front_calib: dict,
    rear_calib: dict,
    front_fov: float,
    rear_fov: float,
    output_width: int,
    output_height: int,
) -> tuple[FisheyeUnwarper, FisheyeUnwarper]:
    """创建前后摄像头的展开器对

    前摄像头（is_rear=False）：内容映射到等距柱状图中间区域（经度≈0°）。
    后摄像头（is_rear=True）：内容映射到等距柱状图两端（经度≈±180°），
    通过Y轴180°旋转变换消除左右翻转和180°位移，无需拼接器额外平移。
    """
    front_unwarper = FisheyeUnwarper(
        K=front_calib["K"],
        D=front_calib["D"],
        fov_degrees=front_fov,
        input_size=front_calib["image_size"],
        output_width=output_width,
        output_height=output_height,
        is_rear=False,
    )
    rear_unwarper = FisheyeUnwarper(
        K=rear_calib["K"],
        D=rear_calib["D"],
        fov_degrees=rear_fov,
        input_size=rear_calib["image_size"],
        output_width=output_width,
        output_height=output_height,
        is_rear=True,
    )
    logger.info(
        "展开器创建完成: 输出分辨率 %dx%d, 前摄FOV=%.1f°, 后摄FOV=%.1f° (is_rear=True)",
        output_width,
        output_height,
        front_fov,
        rear_fov,
    )
    return front_unwarper, rear_unwarper
