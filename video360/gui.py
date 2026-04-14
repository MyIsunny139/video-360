"""GUI模块 - 基于 tkinter 的全景拼接系统图形界面"""

from __future__ import annotations

import json
import logging
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .calibration import FisheyeCalibrator
from .capture import DualCameraCapture
from .config import AppConfig, load_config
from .stitcher import PanoramaStitcher
from .unwarp import create_unwarper_pair

logger = logging.getLogger("video360.gui")


# ---------------------------------------------------------------------------
# 日志重定向到 tkinter Text 控件
# ---------------------------------------------------------------------------
class TextHandler(logging.Handler):
    """将日志写入 tk.Text 控件（线程安全）"""

    def __init__(self, text_widget: tk.Text):
        super().__init__()
        self.text_widget = text_widget

    def emit(self, record):
        msg = self.format(record) + "\n"
        # 通过 after 保证在主线程写入
        self.text_widget.after(0, self._append, msg)

    def _append(self, msg: str):
        self.text_widget.configure(state="normal")
        self.text_widget.insert(tk.END, msg)
        self.text_widget.see(tk.END)
        self.text_widget.configure(state="disabled")


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------
class Video360App:
    """Video-360 全景拼接系统 GUI"""

    def __init__(self, root: tk.Tk, config_path: str | None = None):
        self.root = root
        self.root.title("Video-360 全景拼接系统")
        self.root.geometry("1280x800")
        self.root.minsize(960, 640)

        # 状态
        self._config_path = config_path
        self.config: AppConfig | None = None
        self._preview_running = False
        self._preview_thread: threading.Thread | None = None
        self._recording = False
        self._writer: cv2.VideoWriter | None = None
        self._capture: DualCameraCapture | None = None
        self._current_panorama: np.ndarray | None = None
        self._frame_pending = False  # 节流标志，防止显示队列无界增长

        self._build_ui()
        self._setup_logging()
        self._load_default_config()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ===================================================================
    # UI 构建
    # ===================================================================
    def _build_ui(self):
        # 菜单栏
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="加载配置...", command=self._menu_load_config)
        file_menu.add_command(label="保存配置...", command=self._menu_save_config)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self._on_close)
        menubar.add_cascade(label="文件", menu=file_menu)
        self.root.config(menu=menubar)

        # 主区域：左侧控制面板 + 右侧预览
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # ── 左侧控制面板 ──
        left_frame = ttk.Frame(main_pane, width=380)
        main_pane.add(left_frame, weight=0)

        notebook = ttk.Notebook(left_frame)
        notebook.pack(fill=tk.BOTH, expand=True)

        self._build_config_tab(notebook)
        self._build_calibration_tab(notebook)
        self._build_preview_tab(notebook)

        # ── 右侧：预览 + 日志 ──
        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=1)

        right_pane = ttk.PanedWindow(right_frame, orient=tk.VERTICAL)
        right_pane.pack(fill=tk.BOTH, expand=True)

        # 视频预览区
        preview_frame = ttk.LabelFrame(right_pane, text="全景预览")
        right_pane.add(preview_frame, weight=3)

        self.canvas = tk.Canvas(preview_frame, bg="#1e1e1e")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self._canvas_image_id = None

        # 日志区
        log_frame = ttk.LabelFrame(right_pane, text="日志")
        right_pane.add(log_frame, weight=1)

        self.log_text = tk.Text(
            log_frame,
            height=8,
            state="disabled",
            wrap=tk.WORD,
            bg="#1a1a2e",
            fg="#00ff00",
            font=("Consolas", 9),
        )
        log_scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        # 底部状态栏
        self.status_var = tk.StringVar(value="就绪")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    # ── 配置选项卡 ──
    def _build_config_tab(self, notebook: ttk.Notebook):
        frame = ttk.Frame(notebook, padding=8)
        notebook.add(frame, text="配置")

        self._cfg_vars: dict[str, tk.IntVar | tk.StringVar] = {}

        # --- 前摄像头 ---
        grp = ttk.LabelFrame(frame, text="前摄像头", padding=6)
        grp.pack(fill=tk.X, pady=(0, 6))
        self._cfg_vars["front_id"] = self._add_spin(grp, "设备ID", 0, 0, 10)
        self._cfg_vars["front_fov"] = self._add_spin(grp, "FOV(°)", 220, 60, 360)
        self._cfg_vars["front_w"] = self._add_spin(grp, "宽度", 1920, 320, 7680)
        self._cfg_vars["front_h"] = self._add_spin(grp, "高度", 1080, 240, 4320)

        # --- 后摄像头 ---
        grp2 = ttk.LabelFrame(frame, text="后摄像头", padding=6)
        grp2.pack(fill=tk.X, pady=(0, 6))
        self._cfg_vars["rear_id"] = self._add_spin(grp2, "设备ID", 1, 0, 10)
        self._cfg_vars["rear_fov"] = self._add_spin(grp2, "FOV(°)", 220, 60, 360)
        self._cfg_vars["rear_w"] = self._add_spin(grp2, "宽度", 1920, 320, 7680)
        self._cfg_vars["rear_h"] = self._add_spin(grp2, "高度", 1080, 240, 4320)

        # --- 标定参数 ---
        grp3 = ttk.LabelFrame(frame, text="标定参数", padding=6)
        grp3.pack(fill=tk.X, pady=(0, 6))
        self._cfg_vars["board_rows"] = self._add_spin(grp3, "棋盘格行数", 11, 3, 20)
        self._cfg_vars["board_cols"] = self._add_spin(grp3, "棋盘格列数", 8, 3, 20)
        self._cfg_vars["square_mm"] = self._add_entry(grp3, "方格尺寸(mm)", "15.0")
        self._cfg_vars["num_samples"] = self._add_spin(grp3, "采集帧数", 30, 5, 100)

        # --- 拼接输出 ---
        grp4 = ttk.LabelFrame(frame, text="拼接输出", padding=6)
        grp4.pack(fill=tk.X, pady=(0, 6))
        self._cfg_vars["out_w"] = self._add_spin(grp4, "全景宽度", 3840, 640, 7680)
        self._cfg_vars["out_h"] = self._add_spin(grp4, "全景高度", 1920, 320, 3840)
        self._cfg_vars["blend_ratio"] = self._add_entry(grp4, "融合比例", "0.05")
        self._cfg_vars["record_fps"] = self._add_spin(grp4, "录制FPS", 30, 1, 120)

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=6)
        ttk.Button(btn_frame, text="应用配置", command=self._apply_config).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(btn_frame, text="恢复默认", command=self._load_default_config).pack(
            side=tk.LEFT, padx=2
        )

    # ── 标定选项卡 ──
    def _build_calibration_tab(self, notebook: ttk.Notebook):
        frame = ttk.Frame(notebook, padding=8)
        notebook.add(frame, text="标定")

        # 实时标定
        grp = ttk.LabelFrame(frame, text="实时标定（需连接摄像头）", padding=6)
        grp.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(
            grp,
            text="连接摄像头后，使用棋盘格标定板进行标定。\n标定窗口中按 S 采集，按 Q 完成。",
            wraplength=340,
            justify=tk.LEFT,
        ).pack(pady=4)
        ttk.Button(grp, text="开始实时标定", command=self._start_live_calibration).pack(pady=4)

        # 离线标定
        grp2 = ttk.LabelFrame(frame, text="离线标定（从图片文件夹）", padding=6)
        grp2.pack(fill=tk.X, pady=(0, 8))

        row_f = ttk.Frame(grp2)
        row_f.pack(fill=tk.X, pady=2)
        ttk.Label(row_f, text="前摄像头:").pack(side=tk.LEFT)
        self._front_dir_var = tk.StringVar()
        ttk.Entry(row_f, textvariable=self._front_dir_var, width=24).pack(
            side=tk.LEFT, padx=4, expand=True, fill=tk.X
        )
        ttk.Button(
            row_f, text="浏览", width=6, command=lambda: self._browse_dir(self._front_dir_var)
        ).pack(side=tk.RIGHT)

        row_r = ttk.Frame(grp2)
        row_r.pack(fill=tk.X, pady=2)
        ttk.Label(row_r, text="后摄像头:").pack(side=tk.LEFT)
        self._rear_dir_var = tk.StringVar()
        ttk.Entry(row_r, textvariable=self._rear_dir_var, width=24).pack(
            side=tk.LEFT, padx=4, expand=True, fill=tk.X
        )
        ttk.Button(
            row_r, text="浏览", width=6, command=lambda: self._browse_dir(self._rear_dir_var)
        ).pack(side=tk.RIGHT)

        ttk.Button(grp2, text="开始离线标定", command=self._start_offline_calibration).pack(pady=6)

        # 标定状态
        grp3 = ttk.LabelFrame(frame, text="标定状态", padding=6)
        grp3.pack(fill=tk.X, pady=(0, 8))
        self._calib_status_var = tk.StringVar(value="未标定")
        ttk.Label(grp3, textvariable=self._calib_status_var, wraplength=340).pack()
        ttk.Button(grp3, text="检查标定文件", command=self._check_calibration).pack(pady=4)

    # ── 预览/录制选项卡 ──
    def _build_preview_tab(self, notebook: ttk.Notebook):
        frame = ttk.Frame(notebook, padding=8)
        notebook.add(frame, text="预览/录制")

        # 预览控制
        grp = ttk.LabelFrame(frame, text="全景预览", padding=6)
        grp.pack(fill=tk.X, pady=(0, 8))
        self._btn_preview = ttk.Button(grp, text="▶ 开始预览", command=self._toggle_preview)
        self._btn_preview.pack(fill=tk.X, pady=4)

        self._fps_var = tk.StringVar(value="FPS: --")
        ttk.Label(grp, textvariable=self._fps_var, font=("Consolas", 11)).pack(pady=2)

        self._use_multiband_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            grp, text="使用多频带融合（更慢但质量更好）", variable=self._use_multiband_var
        ).pack(anchor=tk.W, pady=2)

        # 录制控制
        grp2 = ttk.LabelFrame(frame, text="录制", padding=6)
        grp2.pack(fill=tk.X, pady=(0, 8))

        row = ttk.Frame(grp2)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text="保存路径:").pack(side=tk.LEFT)
        self._record_path_var = tk.StringVar(value="output/panorama.mp4")
        ttk.Entry(row, textvariable=self._record_path_var, width=24).pack(
            side=tk.LEFT, padx=4, expand=True, fill=tk.X
        )
        ttk.Button(row, text="浏览", width=6, command=self._browse_record_path).pack(side=tk.RIGHT)

        self._btn_record = ttk.Button(grp2, text="⏺ 开始录制", command=self._toggle_recording)
        self._btn_record.pack(fill=tk.X, pady=4)

        # 截图
        grp3 = ttk.LabelFrame(frame, text="截图", padding=6)
        grp3.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(grp3, text="📷 截图保存", command=self._take_screenshot).pack(fill=tk.X, pady=4)

        # 演示
        grp4 = ttk.LabelFrame(frame, text="演示模式", padding=6)
        grp4.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(grp4, text="无需摄像头，使用合成图像测试拼接流程。", wraplength=340).pack(pady=2)
        ttk.Button(grp4, text="🎬 运行演示", command=self._run_demo).pack(fill=tk.X, pady=4)

    # ===================================================================
    # 辅助 UI 创建
    # ===================================================================
    def _add_spin(self, parent, label: str, default: int, from_: int, to: int) -> tk.IntVar:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=1)
        ttk.Label(row, text=label, width=13).pack(side=tk.LEFT)
        var = tk.IntVar(value=default)
        ttk.Spinbox(row, from_=from_, to=to, textvariable=var, width=10).pack(side=tk.RIGHT)
        return var

    def _add_entry(self, parent, label: str, default: str) -> tk.StringVar:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=1)
        ttk.Label(row, text=label, width=13).pack(side=tk.LEFT)
        var = tk.StringVar(value=default)
        ttk.Entry(row, textvariable=var, width=12).pack(side=tk.RIGHT)
        return var

    # ===================================================================
    # 日志设置
    # ===================================================================
    def _setup_logging(self):
        handler = TextHandler(self.log_text)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
        )
        root_logger = logging.getLogger("video360")
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)

    # ===================================================================
    # 配置管理
    # ===================================================================
    def _load_default_config(self):
        try:
            self.config = load_config(self._config_path)
            self._config_to_ui()
            logger.info("已加载配置" if self._config_path else "已加载默认配置")
        except Exception as e:
            logger.error(f"加载默认配置失败: {e}")

    def _menu_load_config(self):
        path = filedialog.askopenfilename(
            title="选择配置文件",
            filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")],
        )
        if path:
            try:
                self.config = load_config(path)
                self._config_to_ui()
                logger.info(f"已加载配置: {path}")
            except Exception as e:
                messagebox.showerror("错误", f"加载配置失败:\n{e}")

    def _menu_save_config(self):
        self._apply_config()
        if self.config is None:
            return
        path = filedialog.asksaveasfilename(
            title="保存配置文件",
            defaultextension=".json",
            filetypes=[("JSON 文件", "*.json")],
        )
        if path:
            data = {
                "cameras": {
                    "front": {
                        "device_id": self.config.front_camera.device_id,
                        "fov_degrees": self.config.front_camera.fov_degrees,
                        "resolution": list(self.config.front_camera.resolution),
                    },
                    "rear": {
                        "device_id": self.config.rear_camera.device_id,
                        "fov_degrees": self.config.rear_camera.fov_degrees,
                        "resolution": list(self.config.rear_camera.resolution),
                    },
                },
                "calibration": {
                    "checkerboard_size": list(self.config.calibration.checkerboard_size),
                    "square_size_mm": self.config.calibration.square_size_mm,
                    "num_samples": self.config.calibration.num_samples,
                    "calibration_file": self.config.calibration.calibration_file,
                },
                "stitching": {
                    "output_width": self.config.stitching.output_width,
                    "output_height": self.config.stitching.output_height,
                    "blend_width_ratio": self.config.stitching.blend_width_ratio,
                    "projection": self.config.stitching.projection,
                },
                "output": {
                    "display": True,
                    "record": False,
                    "record_path": self._record_path_var.get(),
                    "record_fps": self._cfg_vars["record_fps"].get(),
                    "record_codec": "mp4v",
                },
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
            logger.info(f"配置已保存: {path}")

    def _config_to_ui(self):
        """将 AppConfig 同步到 UI 控件"""
        if self.config is None:
            return
        c = self.config
        v = self._cfg_vars
        v["front_id"].set(c.front_camera.device_id)
        v["front_fov"].set(int(c.front_camera.fov_degrees))
        v["front_w"].set(c.front_camera.resolution[0])
        v["front_h"].set(c.front_camera.resolution[1])
        v["rear_id"].set(c.rear_camera.device_id)
        v["rear_fov"].set(int(c.rear_camera.fov_degrees))
        v["rear_w"].set(c.rear_camera.resolution[0])
        v["rear_h"].set(c.rear_camera.resolution[1])
        v["board_rows"].set(c.calibration.checkerboard_size[0])
        v["board_cols"].set(c.calibration.checkerboard_size[1])
        v["square_mm"].set(str(c.calibration.square_size_mm))
        v["num_samples"].set(c.calibration.num_samples)
        v["out_w"].set(c.stitching.output_width)
        v["out_h"].set(c.stitching.output_height)
        v["blend_ratio"].set(str(c.stitching.blend_width_ratio))
        v["record_fps"].set(c.output.record_fps)
        self._record_path_var.set(c.output.record_path)

    def _apply_config(self):
        """从 UI 控件读取值并构建 AppConfig"""
        v = self._cfg_vars
        try:
            from .config import (
                AppConfig,
                CalibrationConfig,
                CameraConfig,
                OutputConfig,
                StitchingConfig,
            )

            self.config = AppConfig(
                front_camera=CameraConfig(
                    device_id=v["front_id"].get(),
                    fov_degrees=float(v["front_fov"].get()),
                    resolution=(v["front_w"].get(), v["front_h"].get()),
                ),
                rear_camera=CameraConfig(
                    device_id=v["rear_id"].get(),
                    fov_degrees=float(v["rear_fov"].get()),
                    resolution=(v["rear_w"].get(), v["rear_h"].get()),
                ),
                calibration=CalibrationConfig(
                    checkerboard_size=(v["board_rows"].get(), v["board_cols"].get()),
                    square_size_mm=float(v["square_mm"].get()),
                    num_samples=v["num_samples"].get(),
                    calibration_file=(
                        self.config.calibration.calibration_file
                        if self.config
                        else "config/calibration_data.npz"
                    ),
                ),
                stitching=StitchingConfig(
                    output_width=v["out_w"].get(),
                    output_height=v["out_h"].get(),
                    blend_width_ratio=float(v["blend_ratio"].get()),
                    projection="equirectangular",
                ),
                output=OutputConfig(
                    display=True,
                    record=False,
                    record_path=self._record_path_var.get(),
                    record_fps=v["record_fps"].get(),
                    record_codec="mp4v",
                ),
            )
            logger.info("配置已应用")
            self.status_var.set("配置已更新")
        except Exception as e:
            messagebox.showerror("配置错误", f"请检查输入值:\n{e}")

    # ===================================================================
    # 标定
    # ===================================================================
    def _start_live_calibration(self):
        self._apply_config()
        if self.config is None:
            return
        self.status_var.set("实时标定中...")

        def _run():
            try:
                from .main import cmd_calibrate

                cmd_calibrate(self.config)
                self.root.after(0, lambda: self.status_var.set("标定完成"))
                self.root.after(0, self._check_calibration)
            except Exception as e:
                logger.error(f"实时标定失败: {e}")
                self.root.after(0, lambda: self.status_var.set("标定失败"))

        threading.Thread(target=_run, daemon=True).start()

    def _start_offline_calibration(self):
        self._apply_config()
        if self.config is None:
            return
        front_dir = self._front_dir_var.get().strip()
        rear_dir = self._rear_dir_var.get().strip()
        if not front_dir or not rear_dir:
            messagebox.showwarning("提示", "请选择前后摄像头的标定图片文件夹")
            return
        self.status_var.set("离线标定中...")

        def _run():
            try:
                from .main import cmd_calibrate_from_images

                cmd_calibrate_from_images(self.config, front_dir, rear_dir)
                self.root.after(0, lambda: self.status_var.set("离线标定完成"))
                self.root.after(0, self._check_calibration)
            except Exception as e:
                logger.error(f"离线标定失败: {e}")
                self.root.after(0, lambda: self.status_var.set("标定失败"))

        threading.Thread(target=_run, daemon=True).start()

    def _check_calibration(self):
        if self.config is None:
            self._apply_config()
        path = Path(self.config.calibration.calibration_file) if self.config else None
        if path and path.exists():
            try:
                front, rear = FisheyeCalibrator.load_calibration(str(path))
                self._calib_status_var.set(
                    f"✅ 标定文件已就绪\n"
                    f"前: K={front['K'][0, 0]:.1f}, 图像{front['image_size']}\n"
                    f"后: K={rear['K'][0, 0]:.1f}, 图像{rear['image_size']}"
                )
            except Exception as e:
                self._calib_status_var.set(f"❌ 标定文件损坏: {e}")
        else:
            self._calib_status_var.set("⚠ 未找到标定文件，请先标定")

    def _browse_dir(self, var: tk.StringVar):
        d = filedialog.askdirectory(title="选择图片文件夹")
        if d:
            var.set(d)

    # ===================================================================
    # 全景预览
    # ===================================================================
    def _toggle_preview(self):
        if self._preview_running:
            self._stop_preview()
        else:
            self._start_preview()

    def _start_preview(self):
        self._apply_config()
        if self.config is None:
            return

        calib_path = self.config.calibration.calibration_file
        if not Path(calib_path).exists():
            messagebox.showwarning("提示", "标定文件不存在，请先执行标定或使用演示模式")
            return

        self._preview_running = True
        self._btn_preview.configure(text="⏹ 停止预览")
        self.status_var.set("全景预览运行中...")

        self._preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self._preview_thread.start()

    def _stop_preview(self):
        self._preview_running = False
        self._btn_preview.configure(text="▶ 开始预览")
        self.status_var.set("预览已停止")
        if self._recording:
            self._toggle_recording()

    def _preview_loop(self):
        """后台线程：采集 → 展开 → 拼接 → 显示"""
        config = self.config
        try:
            front_calib, rear_calib = FisheyeCalibrator.load_calibration(
                config.calibration.calibration_file
            )
            stitch_cfg = config.stitching
            front_unwarper, rear_unwarper = create_unwarper_pair(
                front_calib=front_calib,
                rear_calib=rear_calib,
                front_fov=config.front_camera.fov_degrees,
                rear_fov=config.rear_camera.fov_degrees,
                output_width=stitch_cfg.output_width,
                output_height=stitch_cfg.output_height,
            )
            stitcher = PanoramaStitcher(
                output_width=stitch_cfg.output_width,
                output_height=stitch_cfg.output_height,
                blend_width_ratio=stitch_cfg.blend_width_ratio,
                front_fov_degrees=config.front_camera.fov_degrees,
            )

            capture = DualCameraCapture(config.front_camera, config.rear_camera)
            capture.open()
            self._capture = capture
            logger.info("摄像头已打开，开始全景预览")

            frame_count = 0
            fps_timer = time.time()

            while self._preview_running:
                front_frame, rear_frame = capture.read()
                front_eq = front_unwarper.unwarp(front_frame)
                rear_eq = rear_unwarper.unwarp(rear_frame)

                if self._use_multiband_var.get():
                    panorama = stitcher.stitch_multiband(front_eq, rear_eq)
                else:
                    panorama = stitcher.stitch(front_eq, rear_eq)

                self._current_panorama = panorama

                # 录制
                if self._recording and self._writer is not None:
                    self._writer.write(panorama)

                # FPS
                frame_count += 1
                elapsed = time.time() - fps_timer
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_timer = time.time()
                    self.root.after(0, lambda f=fps: self._fps_var.set(f"FPS: {f:.1f}"))

                # 更新画布（节流：仅在上一帧已渲染完成后才排队新帧）
                if not self._frame_pending:
                    self._frame_pending = True
                    self.root.after(0, self._display_frame, panorama)

        except Exception as e:
            logger.error(f"预览错误: {e}")
            err_msg = str(e)
            self.root.after(0, lambda: self.status_var.set(f"预览错误: {err_msg}"))
        finally:
            if self._capture is not None:
                self._capture.release()
                self._capture = None
            self._preview_running = False
            self.root.after(0, lambda: self._btn_preview.configure(text="▶ 开始预览"))
            self.root.after(0, lambda: self._fps_var.set("FPS: --"))

    def _display_frame(self, frame: np.ndarray):
        """在 Canvas 上显示一帧全景图（主线程调用）"""
        self._frame_pending = False
        if not self._preview_running:
            return
        try:
            canvas_w = self.canvas.winfo_width()
            canvas_h = self.canvas.winfo_height()
            if canvas_w < 10 or canvas_h < 10:
                return

            h, w = frame.shape[:2]
            scale = min(canvas_w / w, canvas_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)

            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            photo = ImageTk.PhotoImage(image=img)

            # 保持引用防止回收
            self._photo = photo
            x = canvas_w // 2
            y = canvas_h // 2
            if self._canvas_image_id is None:
                self._canvas_image_id = self.canvas.create_image(x, y, image=photo)
            else:
                self.canvas.itemconfig(self._canvas_image_id, image=photo)
                self.canvas.coords(self._canvas_image_id, x, y)
        except Exception:
            pass  # 窗口关闭时忽略

    # ===================================================================
    # 录制
    # ===================================================================
    def _toggle_recording(self):
        if self._recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        if not self._preview_running:
            messagebox.showinfo("提示", "请先开始预览，再启动录制")
            return
        self._apply_config()
        if self.config is None:
            return

        record_path = self._record_path_var.get().strip()
        if not record_path:
            record_path = "output/panorama.mp4"

        out_path = Path(record_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stitch_cfg = self.config.stitching
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            str(out_path),
            fourcc,
            self.config.output.record_fps,
            (stitch_cfg.output_width, stitch_cfg.output_height),
        )
        self._recording = True
        self._btn_record.configure(text="⏹ 停止录制")
        logger.info(f"开始录制: {out_path}")
        self.status_var.set(f"录制中: {out_path}")

    def _stop_recording(self):
        self._recording = False
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self._btn_record.configure(text="⏺ 开始录制")
        logger.info("录制已停止")
        self.status_var.set("录制已停止")

    # ===================================================================
    # 截图
    # ===================================================================
    def _take_screenshot(self):
        if self._current_panorama is None:
            messagebox.showinfo("提示", "暂无全景画面可截图（请先预览或运行演示）")
            return
        Path("output").mkdir(parents=True, exist_ok=True)
        filename = f"output/screenshot_{int(time.time())}.jpg"
        cv2.imwrite(filename, self._current_panorama)
        logger.info(f"截图已保存: {filename}")
        self.status_var.set(f"截图已保存: {filename}")

    # ===================================================================
    # 演示模式
    # ===================================================================
    def _run_demo(self):
        self._apply_config()
        if self.config is None:
            return

        stitch_cfg = self.config.stitching
        w, h = stitch_cfg.output_width, stitch_cfg.output_height
        logger.info("演示模式: 生成合成图像...")

        # 生成前后合成图像
        front_img = np.zeros((h, w, 3), dtype=np.uint8)
        rear_img = np.zeros((h, w, 3), dtype=np.uint8)

        front_img[:, :, 0] = 180
        for y_ in range(0, h, 40):
            cv2.line(front_img, (0, y_), (w, y_), (255, 255, 255), 1)
        for x_ in range(0, w, 40):
            cv2.line(front_img, (x_, 0), (x_, h), (255, 255, 255), 1)
        cv2.putText(
            front_img,
            "FRONT",
            (w // 2 - 100, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            (0, 255, 0),
            3,
        )

        rear_img[:, :, 2] = 180
        for y_ in range(0, h, 40):
            cv2.line(rear_img, (0, y_), (w, y_), (255, 255, 255), 1)
        for x_ in range(0, w, 40):
            cv2.line(rear_img, (x_, 0), (x_, h), (255, 255, 255), 1)
        cv2.putText(
            rear_img, "REAR", (w // 2 - 80, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 3
        )

        stitcher = PanoramaStitcher(
            output_width=w,
            output_height=h,
            blend_width_ratio=stitch_cfg.blend_width_ratio,
            front_fov_degrees=self.config.front_camera.fov_degrees,
        )
        panorama = stitcher.stitch(front_img, rear_img)
        self._current_panorama = panorama

        # 保存
        Path("output").mkdir(parents=True, exist_ok=True)
        cv2.imwrite("output/demo_panorama.jpg", panorama)
        logger.info("演示全景图已保存: output/demo_panorama.jpg")

        # 显示到画布
        self._display_demo_frame(panorama)
        self.status_var.set("演示完成 - 全景图已显示")

    def _display_demo_frame(self, frame: np.ndarray):
        """显示静态帧到画布"""
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 10 or canvas_h < 10:
            # 窗口尚未渲染完成，延迟重试
            self.root.after(100, self._display_demo_frame, frame)
            return

        h, w = frame.shape[:2]
        scale = min(canvas_w / w, canvas_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(image=img)
        self._photo = photo

        x = canvas_w // 2
        y = canvas_h // 2
        if self._canvas_image_id is None:
            self._canvas_image_id = self.canvas.create_image(x, y, image=photo)
        else:
            self.canvas.itemconfig(self._canvas_image_id, image=photo)
            self.canvas.coords(self._canvas_image_id, x, y)

    # ===================================================================
    # 浏览文件
    # ===================================================================
    def _browse_record_path(self):
        path = filedialog.asksaveasfilename(
            title="选择录制文件保存位置",
            defaultextension=".mp4",
            filetypes=[("MP4 视频", "*.mp4"), ("AVI 视频", "*.avi")],
        )
        if path:
            self._record_path_var.set(path)

    # ===================================================================
    # 关闭
    # ===================================================================
    def _on_close(self):
        if self._preview_running:
            self._preview_running = False
            # 等待预览线程结束
            if self._preview_thread and self._preview_thread.is_alive():
                self._preview_thread.join(timeout=2.0)
        if self._recording:
            self._stop_recording()
        self.root.destroy()


def launch_gui(config_path: str | None = None):
    """启动 GUI"""
    root = tk.Tk()
    Video360App(root, config_path=config_path)
    root.mainloop()
