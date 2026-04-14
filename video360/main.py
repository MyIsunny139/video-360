"""主程序入口 - 全景拼接系统的完整工作流"""

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from .calibration import FisheyeCalibrator
from .capture import DualCameraCapture
from .config import AppConfig, load_config
from .stitcher import PanoramaStitcher
from .unwarp import create_unwarper_pair

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("video360")


def cmd_calibrate(config: AppConfig) -> None:
    """执行标定流程"""
    calibrator = FisheyeCalibrator(config.calibration)
    capture = DualCameraCapture(config.front_camera, config.rear_camera)
    capture.open()

    logger.info("=== 开始前摄像头标定 ===")
    assert capture.front._cap is not None, "前摄像头未打开"
    front_data = calibrator.calibrate_from_camera(capture.front._cap)

    logger.info("=== 开始后摄像头标定 ===")
    assert capture.rear._cap is not None, "后摄像头未打开"
    rear_data = calibrator.calibrate_from_camera(capture.rear._cap)

    capture.release()

    calibrator.save_calibration(front_data, rear_data, config.calibration.calibration_file)
    logger.info("标定完成！")


def cmd_calibrate_from_images(config: AppConfig, front_dir: str, rear_dir: str) -> None:
    """从图片目录进行离线标定"""
    calibrator = FisheyeCalibrator(config.calibration)

    logger.info(f"=== 前摄像头离线标定: {front_dir} ===")
    front_data = calibrator.calibrate_from_images(front_dir)

    logger.info(f"=== 后摄像头离线标定: {rear_dir} ===")
    rear_data = calibrator.calibrate_from_images(rear_dir)

    calibrator.save_calibration(front_data, rear_data, config.calibration.calibration_file)
    logger.info("离线标定完成！")


def cmd_preview(config: AppConfig) -> None:
    """实时预览全景画面"""
    # 加载标定数据
    calib_path = config.calibration.calibration_file
    front_calib, rear_calib = FisheyeCalibrator.load_calibration(calib_path)

    # 创建展开器
    stitch_cfg = config.stitching
    front_unwarper, rear_unwarper = create_unwarper_pair(
        front_calib=front_calib,
        rear_calib=rear_calib,
        front_fov=config.front_camera.fov_degrees,
        rear_fov=config.rear_camera.fov_degrees,
        output_width=stitch_cfg.output_width,
        output_height=stitch_cfg.output_height,
    )

    # 创建拼接器
    stitcher = PanoramaStitcher(
        output_width=stitch_cfg.output_width,
        output_height=stitch_cfg.output_height,
        blend_width_ratio=stitch_cfg.blend_width_ratio,
        front_fov_degrees=config.front_camera.fov_degrees,
    )

    # 打开摄像头
    capture = DualCameraCapture(config.front_camera, config.rear_camera)
    capture.open()

    # 录制器
    writer = None
    if config.output.record:
        out_path = Path(config.output.record_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*config.output.record_codec)  # type: ignore[attr-defined]
        writer = cv2.VideoWriter(
            str(out_path),
            fourcc,
            config.output.record_fps,
            (stitch_cfg.output_width, stitch_cfg.output_height),
        )
        logger.info(f"录制到: {out_path}")

    logger.info("开始全景预览 (按 'q' 退出, 按 's' 截图)")
    frame_count = 0
    fps_timer = time.time()
    fps = 0.0

    try:
        while True:
            front_frame, rear_frame = capture.read()

            # 鱼眼展开
            front_equirect = front_unwarper.unwarp(front_frame)
            rear_equirect = rear_unwarper.unwarp(rear_frame)

            # 全景拼接
            panorama = stitcher.stitch(front_equirect, rear_equirect)

            # FPS计算
            frame_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_timer = time.time()

            if config.output.display:
                # 缩小显示以适合屏幕
                display_w = min(1920, stitch_cfg.output_width)
                scale = display_w / stitch_cfg.output_width
                display_h = int(stitch_cfg.output_height * scale)
                display = cv2.resize(panorama, (display_w, display_h))

                if fps > 0:
                    cv2.putText(
                        display,
                        f"FPS: {fps:.1f}",
                        (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
                cv2.imshow("360 Panorama", display)

            if writer is not None:
                writer.write(panorama)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                screenshot_path = f"output/screenshot_{int(time.time())}.jpg"
                Path(screenshot_path).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(screenshot_path, panorama)
                logger.info(f"截图已保存: {screenshot_path}")

    except KeyboardInterrupt:
        logger.info("用户中断")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        logger.info("全景预览已结束")


def cmd_demo(config: AppConfig) -> None:
    """使用合成测试图像演示拼接流程（无需实际摄像头）"""
    logger.info("=== 演示模式: 使用合成图像 ===")

    stitch_cfg = config.stitching
    w, h = stitch_cfg.output_width, stitch_cfg.output_height

    # 生成两张合成的半球等距柱状投影图
    front_img = np.zeros((h, w, 3), dtype=np.uint8)
    rear_img = np.zeros((h, w, 3), dtype=np.uint8)

    # 前摄像头: 蓝色调 + 网格
    front_img[:, :, 0] = 180  # 蓝色通道
    for y in range(0, h, 40):
        cv2.line(front_img, (0, y), (w, y), (255, 255, 255), 1)
    for x in range(0, w, 40):
        cv2.line(front_img, (x, 0), (x, h), (255, 255, 255), 1)
    cv2.putText(
        front_img, "FRONT", (w // 2 - 100, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 3
    )

    # 后摄像头: 红色调 + 网格
    rear_img[:, :, 2] = 180  # 红色通道
    for y in range(0, h, 40):
        cv2.line(rear_img, (0, y), (w, y), (255, 255, 255), 1)
    for x in range(0, w, 40):
        cv2.line(rear_img, (x, 0), (x, h), (255, 255, 255), 1)
    cv2.putText(
        rear_img, "REAR", (w // 2 - 80, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 3
    )

    # 拼接
    stitcher = PanoramaStitcher(
        output_width=w,
        output_height=h,
        blend_width_ratio=stitch_cfg.blend_width_ratio,
        front_fov_degrees=config.front_camera.fov_degrees,
    )
    panorama = stitcher.stitch(front_img, rear_img)

    # 保存和显示
    Path("output").mkdir(parents=True, exist_ok=True)
    cv2.imwrite("output/demo_panorama.jpg", panorama)
    logger.info("演示全景图已保存到 output/demo_panorama.jpg")

    if config.output.display:
        display_w = min(1920, w)
        scale = display_w / w
        display_h = int(h * scale)
        display = cv2.resize(panorama, (display_w, display_h))
        cv2.imshow("Demo Panorama", display)
        logger.info("按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Video-360: 双鱼眼摄像头全景拼接系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m video360 gui                                      # 图形界面
  python -m video360 calibrate                                # 实时标定
  python -m video360 calibrate-images --front ./f --rear ./r  # 离线标定
  python -m video360 preview                                  # 实时全景预览
  python -m video360 demo                                     # 合成图像演示
        """,
    )
    parser.add_argument(
        "command",
        choices=["calibrate", "calibrate-images", "preview", "demo", "gui"],
        help="要执行的命令",
    )
    parser.add_argument("-c", "--config", default=None, help="配置文件路径")
    parser.add_argument("--front", help="前摄像头标定图片目录 (calibrate-images)")
    parser.add_argument("--rear", help="后摄像头标定图片目录 (calibrate-images)")
    parser.add_argument("--record", action="store_true", help="启用录制")

    args = parser.parse_args()
    config = load_config(args.config)

    if args.record:
        config.output.record = True

    if args.command == "gui":
        from .gui import launch_gui

        launch_gui(args.config)
        return

    if args.command == "calibrate":
        cmd_calibrate(config)
    elif args.command == "calibrate-images":
        if not args.front or not args.rear:
            parser.error("calibrate-images 需要 --front 和 --rear 参数")
        cmd_calibrate_from_images(config, args.front, args.rear)
    elif args.command == "preview":
        cmd_preview(config)
    elif args.command == "demo":
        cmd_demo(config)


if __name__ == "__main__":
    main()
