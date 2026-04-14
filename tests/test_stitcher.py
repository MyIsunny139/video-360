"""拼接模块单元测试"""

import numpy as np
import pytest

from video360.stitcher import PanoramaStitcher


def test_stitcher_output_shape():
    stitcher = PanoramaStitcher(output_width=800, output_height=400, blend_width_ratio=0.05)
    front = np.zeros((400, 800, 3), dtype=np.uint8)
    rear = np.zeros((400, 800, 3), dtype=np.uint8)

    result = stitcher.stitch(front, rear)
    assert result.shape == (400, 800, 3)
    assert result.dtype == np.uint8


def test_stitcher_multiband_output_shape():
    stitcher = PanoramaStitcher(output_width=256, output_height=128, blend_width_ratio=0.05)
    front = np.random.randint(0, 255, (128, 256, 3), dtype=np.uint8)
    rear = np.random.randint(0, 255, (128, 256, 3), dtype=np.uint8)

    result = stitcher.stitch_multiband(front, rear, levels=3)
    assert result.shape == (128, 256, 3)
    assert result.dtype == np.uint8


def test_blend_mask_range():
    stitcher = PanoramaStitcher(output_width=800, output_height=400, blend_width_ratio=0.05)
    mask = stitcher._blend_mask
    assert mask.min() >= 0.0
    assert mask.max() <= 1.0


def test_blend_mask_covers_full_overlap():
    """融合掩码的融合带宽应覆盖FOV的实际重叠区域（220°×2-360°=80°，每侧40°）"""
    w, h = 3600, 1800  # 10 pixels per degree for easy calculation
    stitcher = PanoramaStitcher(
        output_width=w, output_height=h, blend_width_ratio=0.01, front_fov_degrees=220.0
    )
    mask = stitcher._blend_mask

    # FOV overlap per side = (2*220 - 360) / 2 = 40 degrees = 400 pixels at 10px/deg
    # front_start = (w - 220/360*w) / 2 = (w * 140/360) / 2 = w * 70/360 ≈ 700px
    front_start = int(w * (360.0 - 220.0) / 2.0 / 360.0)

    # Check that there is a blend (non-zero, non-one) region at front_start
    col_at_front_start = mask[:, front_start]
    col_just_inside = mask[:, front_start + 5]
    # At front_start, front weight should start blending (0 → 1)
    assert col_at_front_start.max() == pytest.approx(0.0, abs=1e-3), (
        "在前摄FOV边缘(front_start)掩码应为0"
    )
    # Inside the blend region, mask should be between 0 and 1
    assert 0.0 < col_just_inside.max() <= 1.0, "融合带内掩码值应在(0,1]之间"


def test_stitch_front_dominates_center():
    """拼接器：全景图中心区域应由前摄主导（掩码≈1）"""
    w, h = 800, 400
    stitcher = PanoramaStitcher(output_width=w, output_height=h, front_fov_degrees=220.0)
    # 前摄为纯白，后摄为纯黑
    front = np.full((h, w, 3), 255, dtype=np.uint8)
    rear = np.zeros((h, w, 3), dtype=np.uint8)

    result = stitcher.stitch(front, rear)
    # 中心列应接近白色（前摄主导）
    center_col = result[:, w // 2, :]
    assert center_col.mean() > 200, "全景图中心应接近白色（前摄主导）"


def test_stitch_rear_dominates_edges():
    """拼接器：全景图两端（后方）应由后摄主导（掩码≈0）"""
    w, h = 800, 400
    stitcher = PanoramaStitcher(output_width=w, output_height=h, front_fov_degrees=220.0)
    # 前摄为纯黑，后摄为纯白
    front = np.zeros((h, w, 3), dtype=np.uint8)
    rear = np.full((h, w, 3), 255, dtype=np.uint8)

    result = stitcher.stitch(front, rear)
    # 最左列（经度≈-180°，后方）应接近白色（后摄主导）
    left_col = result[:, 0, :]
    assert left_col.mean() > 200, "全景图左端应接近白色（后摄主导）"
    # 最右列同理
    right_col = result[:, w - 1, :]
    assert right_col.mean() > 200, "全景图右端应接近白色（后摄主导）"


def test_stitch_no_roll_applied():
    """验证拼接器不再对后摄图像做np.roll（去掉了旧的180°平移）。
    前摄纯蓝（B通道=255），后摄纯红（R通道=255）；
    全景图中心应为蓝色（前摄），边缘应为红色（后摄）。
    """
    w, h = 360, 180
    stitcher = PanoramaStitcher(output_width=w, output_height=h, front_fov_degrees=220.0)

    front = np.zeros((h, w, 3), dtype=np.uint8)
    front[:, :, 0] = 255  # Blue channel

    rear = np.zeros((h, w, 3), dtype=np.uint8)
    rear[:, :, 2] = 255  # Red channel

    result = stitcher.stitch(front, rear)

    # Center column: front (blue) should dominate
    center = result[:, w // 2, :]
    assert center[:, 0].mean() > center[:, 2].mean(), "中心列蓝色分量应大于红色（前摄主导）"

    # Edge column (index 0): rear (red) should dominate
    edge = result[:, 0, :]
    assert edge[:, 2].mean() > edge[:, 0].mean(), "左端红色分量应大于蓝色（后摄主导）"
