"""鱼眼展开模块 - 将鱼眼图像展开为等距柱状投影（Equirectangular）"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FisheyeUnwarper:
    """将鱼眼图像展开为等距柱状投影的半球图像。

    针对220°视场角的鱼眼镜头，将其映射到等距柱状投影空间，
    覆盖略超过半球的范围(220°/2 = 110°)，两个摄像头
    在水平方向各自覆盖 >180°，重叠区域用于后续融合。
    """

    def __init__(
        self,
        K: np.ndarray,
        D: np.ndarray,
        fov_degrees: float,
        input_size: tuple[int, int],
        output_width: int,
        output_height: int,
    ):
        """
        Args:
            K: 鱼眼内参矩阵 3x3
            D: 鱼眼畸变系数 4x1
            fov_degrees: 鱼眼视场角（度）
            input_size: 输入图像尺寸 (width, height)
            output_width: 输出等距柱状投影的宽度（对应360°范围的一半）
            output_height: 输出等距柱状投影的高度
        """
        self.K = K
        self.D = D
        self.fov_rad = np.radians(fov_degrees)
        self.input_size = input_size
        self.output_width = output_width
        self.output_height = output_height

        # 预计算映射表
        self._map_x, self._map_y = self._build_map()

    def _build_map(self) -> tuple[np.ndarray, np.ndarray]:
        """构建从等距柱状投影到鱼眼图像的映射表。

        等距柱状投影坐标 (u, v) -> 球面坐标 (theta, phi) -> 鱼眼图像坐标 (x, y)
        """
        out_w = self.output_width
        out_h = self.output_height

        # 等距柱状投影中的经纬度范围
        # 经度: 此半球覆盖 [-fov/2, fov/2]
        # 纬度: [-pi/2, pi/2]
        half_fov = self.fov_rad / 2.0

        # 生成网格
        u = np.arange(out_w, dtype=np.float64)
        v = np.arange(out_h, dtype=np.float64)
        u_grid, v_grid = np.meshgrid(u, v)

        # 映射到经纬度
        longitude = (u_grid / out_w - 0.5) * 2.0 * half_fov  # [-half_fov, half_fov]
        latitude = (0.5 - v_grid / out_h) * np.pi  # [pi/2, -pi/2]

        # 球面坐标 -> 3D方向向量
        x = np.cos(latitude) * np.sin(longitude)
        y = -np.sin(latitude)
        z = np.cos(latitude) * np.cos(longitude)

        # 3D方向 -> 鱼眼图像坐标（使用equidistant投影模型）
        # theta = arccos(z / r), 但这里直接用 atan2
        r_3d = np.sqrt(x**2 + y**2)
        theta = np.arctan2(r_3d, z)  # 与光轴的夹角

        # 鱼眼equidistant模型: r_fish = f * theta
        # 但我们有标定参数，使用 cv2.fisheye 反投影更精确
        # 简化做法: 使用标定参数的 undistortPoints 反向计算

        # 球面方向向量归一化
        points_3d = np.stack([x, y, z], axis=-1).reshape(-1, 3)

        # 将3D点投影到鱼眼图像平面
        map_x, map_y = self._project_to_fisheye(points_3d)

        map_x = map_x.reshape(out_h, out_w).astype(np.float32)
        map_y = map_y.reshape(out_h, out_w).astype(np.float32)

        # 对超出输入范围的点进行掩码（设为-1使remap时产生黑色）
        in_w, in_h = self.input_size
        mask = (map_x < 0) | (map_x >= in_w) | (map_y < 0) | (map_y >= in_h)
        map_x[mask] = -1
        map_y[mask] = -1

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

    每个展开器输出宽度为 output_width（对应各自覆盖的经度范围），
    全景拼接时将两者横向拼接并融合重叠区域。
    """
    front_unwarper = FisheyeUnwarper(
        K=front_calib["K"],
        D=front_calib["D"],
        fov_degrees=front_fov,
        input_size=front_calib["image_size"],
        output_width=output_width,
        output_height=output_height,
    )
    rear_unwarper = FisheyeUnwarper(
        K=rear_calib["K"],
        D=rear_calib["D"],
        fov_degrees=rear_fov,
        input_size=rear_calib["image_size"],
        output_width=output_width,
        output_height=output_height,
    )
    logger.info(f"展开器创建完成: 输出分辨率 {output_width}x{output_height}")
    return front_unwarper, rear_unwarper
