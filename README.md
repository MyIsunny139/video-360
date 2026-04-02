# Video-360: 双鱼眼摄像头全景拼接系统

将两个 220° 鱼眼摄像头拼接为 360° 等距柱状投影全景视频。

## 项目结构

```
video-360/
├── .github/workflows/ci.yml  # GitHub Actions CI
├── config/
│   └── default.json           # 默认配置
├── video360/
│   ├── __init__.py
│   ├── __main__.py            # python -m video360 入口
│   ├── main.py                # 主程序 & CLI
│   ├── config.py              # 配置管理
│   ├── capture.py             # 摄像头采集
│   ├── calibration.py         # 鱼眼标定
│   ├── unwarp.py              # 鱼眼展开 → 等距柱状投影
│   └── stitcher.py            # 全景拼接 & 融合
├── tests/                     # 单元测试
├── output/                    # 输出目录（自动创建）
├── .pre-commit-config.yaml    # Pre-commit 钩子
├── Makefile                   # 常用命令入口
├── pyproject.toml             # 项目元数据 & 工具链配置
├── requirements.txt
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 标定摄像头

首次使用需要分别标定前后两个鱼眼摄像头（使用棋盘格标定板）：

```bash
# 实时标定（按 's' 采集，按 'q' 结束）
python -m video360 calibrate

# 离线标定（从已有标定图片）
python -m video360 calibrate-images --front ./calib_front --rear ./calib_rear
```

### 3. 实时全景预览

标定完成后即可启动全景预览：

```bash
python -m video360 preview

# 同时录制
python -m video360 preview --record
```

预览中按 `q` 退出，按 `s` 截图。

### 4. 演示模式

无需摄像头，使用合成图像验证拼接流程：

```bash
python -m video360 demo
```

## 配置说明

编辑 `config/default.json` 调整参数：

| 参数 | 说明 |
|------|------|
| `cameras.front/rear.device_id` | 摄像头设备编号（0, 1, ...） |
| `cameras.*.fov_degrees` | 鱼眼视场角（度） |
| `cameras.*.resolution` | 采集分辨率 [宽, 高] |
| `calibration.checkerboard_size` | 棋盘格内角点数 [行, 列] |
| `calibration.num_samples` | 标定采集帧数 |
| `stitching.output_width/height` | 全景图输出分辨率 |
| `stitching.blend_width_ratio` | 融合带宽度比例 |
| `output.record` | 是否录制 |
| `output.record_path` | 录制输出路径 |

## 工作原理

1. **标定** — 使用 OpenCV 鱼眼模型 (`cv2.fisheye`) 对每个 220° 镜头求解内参矩阵 K 和畸变系数 D
2. **展开** — 构建鱼眼→等距柱状投影的映射表 (remap)，将球面上的经纬度逐像素反投影到鱼眼图像坐标
3. **拼接** — 两个半球展开图横向拼合，重叠区域（约 80°）使用线性渐变或拉普拉斯金字塔多频带融合

## 运行测试

```bash
pytest                              # 运行测试
pytest --cov=video360 --cov-report=term-missing  # 覆盖率
```

## 开发工作流

### 初始化开发环境

```bash
pip install -e ".[dev]"    # 安装项目 + 开发依赖
pre-commit install         # 安装 Git 提交钩子
# 或一步到位:
make dev
```

### 日常命令 (Makefile)

| 命令 | 说明 |
|------|------|
| `make dev` | 安装开发环境 + pre-commit |
| `make lint` | Ruff 代码检查 |
| `make format` | Ruff 自动格式化 |
| `make typecheck` | Mypy 类型检查 |
| `make test` | 运行测试 |
| `make test-cov` | 测试 + HTML 覆盖率报告 |
| `make run-demo` | 运行演示模式 |

### CI/CD

推送到 `main` / `develop` 分支或提 PR 时自动触发:
- **Lint** — Ruff 检查 + 格式验证
- **Test** — Python 3.9 / 3.11 / 3.12 矩阵测试 + 覆盖率
- **Typecheck** — Mypy 类型检查

### Git 分支约定

| 分支 | 用途 |
|------|------|
| `main` | 稳定版本 |
| `develop` | 开发集成 |
| `feature/*` | 新功能分支 |
| `fix/*` | 修复分支 |

### 提交信息规范

使用 [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: 新增XX功能
fix: 修复XX问题
refactor: 重构XX模块
test: 补充XX测试
docs: 更新文档
chore: 构建/工具链变更
```
