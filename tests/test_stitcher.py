"""拼接模块单元测试"""

import numpy as np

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
