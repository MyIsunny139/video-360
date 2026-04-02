"""全景拼接模块 - 将两个展开的半球图像拼接为360°全景图"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class PanoramaStitcher:
    """将前后两个等距柱状投影半球图拼合为完整的360°全景图。

    两个220°摄像头各覆盖 >180°，在左右两侧各有约40°的重叠区域(220°*2 - 360° = 80°)。
    使用多频带融合(Laplacian blending)消除拼接缝。
    """

    def __init__(
        self,
        output_width: int,
        output_height: int,
        blend_width_ratio: float = 0.05,
        front_fov_degrees: float = 220.0,
    ):
        """
        Args:
            output_width: 最终全景图宽度
            output_height: 最终全景图高度
            blend_width_ratio: 融合带宽度占总宽度的比例
            front_fov_degrees: 前摄像头视场角（度），用于计算融合区域
        """
        self.output_width = output_width
        self.output_height = output_height
        self.blend_width = max(1, int(output_width * blend_width_ratio))
        self.front_fov_degrees = front_fov_degrees

        # 预计算融合权重掩码
        self._blend_mask = self._build_blend_mask()

    def _build_blend_mask(self) -> np.ndarray:
        """构建线性渐变融合掩码。

        前摄像头图像占据全景图中间区域(面向前方)，
        后摄像头图像占据左右两端(面向后方)，
        重叠区域用线性渐变融合。
        """
        w = self.output_width
        h = self.output_height
        bw = self.blend_width

        # 前摄像头权重: 中间为1，向两边渐变到0
        mask = np.zeros((h, w), dtype=np.float32)

        # 前摄像头覆盖范围: 基于实际 FOV 占 360° 的比例
        front_span = int(w * self.front_fov_degrees / 360.0)
        front_start = (w - front_span) // 2
        front_end = front_start + front_span

        # 中心区域权重为1
        mask[:, front_start + bw : front_end - bw] = 1.0

        # 左侧融合带
        if bw > 0:
            ramp = np.linspace(0, 1, bw, dtype=np.float32)
            mask[:, front_start : front_start + bw] = ramp[np.newaxis, :]

            # 右侧融合带
            ramp_r = np.linspace(1, 0, bw, dtype=np.float32)
            mask[:, front_end - bw : front_end] = ramp_r[np.newaxis, :]

        return mask

    def stitch(self, front_equirect: np.ndarray, rear_equirect: np.ndarray) -> np.ndarray:
        """将前后两个半球展开图拼接为完整全景。

        Args:
            front_equirect: 前摄像头展开后的等距柱状投影图
            rear_equirect: 后摄像头展开后的等距柱状投影图

        Returns:
            360° 全景等距柱状投影图
        """
        h, w = self.output_height, self.output_width

        # 缩放到统一尺寸
        front = cv2.resize(front_equirect, (w, h), interpolation=cv2.INTER_LINEAR)
        rear = cv2.resize(rear_equirect, (w, h), interpolation=cv2.INTER_LINEAR)

        # 后摄像头图平移180°（放到全景图的左右两端）
        # 展开器已在投影数学中正确处理坐标变换，无需额外水平翻转
        rear_shifted = np.roll(rear, w // 2, axis=1)

        # 融合
        mask_3ch = self._blend_mask[:, :, np.newaxis]
        panorama = front.astype(np.float32) * mask_3ch + rear_shifted.astype(np.float32) * (
            1.0 - mask_3ch
        )

        return panorama.astype(np.uint8)

    def stitch_multiband(
        self, front_equirect: np.ndarray, rear_equirect: np.ndarray, levels: int = 4
    ) -> np.ndarray:
        """多频带融合（拉普拉斯金字塔融合），效果更好。

        Args:
            front_equirect: 前摄像头展开图
            rear_equirect: 后摄像头展开图
            levels: 金字塔层数

        Returns:
            融合后的360°全景图
        """
        h, w = self.output_height, self.output_width
        front = cv2.resize(front_equirect, (w, h), interpolation=cv2.INTER_LINEAR)
        rear = cv2.resize(rear_equirect, (w, h), interpolation=cv2.INTER_LINEAR)

        rear_shifted = np.roll(rear, w // 2, axis=1)

        mask = self._blend_mask

        # 构建高斯金字塔 - 掩码
        gp_mask = [mask]
        for _ in range(levels):
            gp_mask.append(cv2.pyrDown(gp_mask[-1]))

        # 构建拉普拉斯金字塔 - 前摄像头
        gp_front = [front.astype(np.float32)]
        for _ in range(levels):
            gp_front.append(cv2.pyrDown(gp_front[-1]))
        lp_front = [gp_front[-1]]
        for i in range(levels, 0, -1):
            upsampled = cv2.pyrUp(gp_front[i], dstsize=gp_front[i - 1].shape[1::-1])
            lp_front.append(gp_front[i - 1] - upsampled)

        # 构建拉普拉斯金字塔 - 后摄像头
        gp_rear = [rear_shifted.astype(np.float32)]
        for _ in range(levels):
            gp_rear.append(cv2.pyrDown(gp_rear[-1]))
        lp_rear = [gp_rear[-1]]
        for i in range(levels, 0, -1):
            upsampled = cv2.pyrUp(gp_rear[i], dstsize=gp_rear[i - 1].shape[1::-1])
            lp_rear.append(gp_rear[i - 1] - upsampled)

        # 融合各层
        blended_pyramid = []
        for la, lb, gm in zip(lp_front, lp_rear, reversed(gp_mask)):
            gm_3ch = gm[:, :, np.newaxis] if gm.ndim == 2 else gm
            blended = la * gm_3ch + lb * (1.0 - gm_3ch)
            blended_pyramid.append(blended)

        # 重建
        result = blended_pyramid[0]
        for i in range(1, len(blended_pyramid)):
            result = cv2.pyrUp(result, dstsize=blended_pyramid[i].shape[1::-1])
            result += blended_pyramid[i]

        return np.clip(result, 0, 255).astype(np.uint8)
