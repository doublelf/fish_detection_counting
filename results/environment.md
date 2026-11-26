# 运行环境与依赖

记录时间：2026-11-26（Asia/Shanghai）
项目目录：`D:\Desktop\chat\opencode\project\fish_detection_counting`

## 1. 硬件与操作系统

| 项目 | 值 |
|--|--|
| 操作系统 | Microsoft Windows 11 家庭版 中文版，10.0.26200 |
| CPU | 13th Gen Intel(R) Core(TM) i5-13500H |
| 核心/线程 | 12 物理核 / 16 逻辑处理器 |
| 内存 | 31.7 GB |
| GPU | 无 NVIDIA GPU（`nvidia-smi` 不存在） |
| PyTorch 设备 | CPU |
| 推理线程数 | 12（PyTorch 默认） |

说明：本机没有可用的 CUDA，因此安装的是 PyTorch CPU 轮子；未尝试 GPU 优化，也未使用 `--optimize_for_inference`。

## 2. Python 与隔离环境

| 项目 | 值 |
|--|--|
| 基础解释器 | `C:\Users\seeed\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe` |
| Python | 3.12.14 |
| 虚拟环境 | 项目内 `.venv` |
| 虚拟环境解释器 | `.venv\Scripts\python.exe` |
| pip | 25.0.1 |
| 安装日期 | 2026-11-26 |

## 3. 关键依赖版本

| 包 | 版本 | 说明 |
|--|--|--|
| `torch` | 2.9.1+cpu | 从 PyTorch 官方 CPU 索引下载的 Windows 轮子 |
| `torchvision` | 0.24.1+cpu | 与 torch 配套 |
| `rfdetr` | 1.12.1 | 官方要求的 `rfdetr>=1.8.3` |
| `megadetector-utils` | **10.0.26（锁定）** | 10.0.27+ 移除了官方脚本使用的 `error_on_empty_video` 参数 |
| `supervision` | 0.32.2 | 检测结果容器 |
| `transformers` | 5.24.1 | rfdetr 依赖 |
| `opencv-python` | 5.1.0.95 | 视频解码/写视频/画框 |
| `numpy` | 2.5.5 | 数值计算 |
| `pillow` | 13.0.0 | 图像读取 |
| `pandas` | 3.1.1 | megadetector 依赖 |
| `scikit-learn` | 1.9.1 | megadetector 依赖 |

完整冻结清单见 [`results/requirements-freeze.txt`](requirements-freeze.txt)。

## 4. 安装命令（实际使用）

```powershell
# 1) 创建独立环境
C:\Users\seeed\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe -m venv .venv

# 2) 安装 CPU 版 torch / torchvision
.\.venv\Scripts\python.exe -m pip install `
  torch==2.9.1+cpu torchvision==0.24.1+cpu `
  --index-url https://download.pytorch.org/whl/cpu

# 3) 安装官方推理依赖（锁定 rfdetr / megadetector-utils 版本）
.\.venv\Scripts\python.exe -m pip install --no-cache-dir `
  rfdetr==1.12.1 megadetector-utils==10.0.26
```

## 5. 版本兼容性问题与处理

官方 `repo/rf_detr_batch_inference.py` 调用：

```python
run_callback_on_frames_for_folder(..., error_on_empty_video=False)
```

但 `megadetector-utils` 10.0.27 / 10.0.28 已移除该参数，改用 `video_complete_callback`，运行官方视频推理会报：

```text
TypeError: run_callback_on_frames_for_folder() got an unexpected keyword argument 'error_on_empty_video'
```

处理方式：**不修改官方脚本**，把依赖锁定到仍支持该参数的 `megadetector-utils==10.0.26`。安装后官方 `run_detector_batch()` 对同一视频运行成功，采样帧号与逐帧计数均与本项目封装一致。

> 这是依赖侧兼容性修复，不是对官方推理逻辑的修改。`rf_detr_batch_inference.py` 的 SHA-256 仍为
> `F1CB6C2B47AE72880FF2B2C2A7BFB1E9361EAA74FB0EB2A445DF063A1BB15B75`。

## 6. 推理后端信息

- 模型：`RFDETRNano`
- checkpoint：`cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth`
- 训练分辨率记录：640
- 推理分辨率：640（未覆盖）
- 类别：`['fish']`，单类别
- 推理优化：未启用（CPU 不支持官方 float16/compile 优化路径）
- 单图推理：约 0.6–3.7 s/张（受同机其他 Python 批处理影响，见运行报告）

## 7. 网络与训练审计

### 7.1 实际网络动作

| 动作 | 目标 | 用途 | 是否允许 |
|--|--|--|--|
| `git clone` | `https://github.com/filippovarini/community-fish-detector.git` | 获取官方代码与 `test-images/` | 允许 |
| `pip download/install` | PyPI、`download.pytorch.org/whl/cpu` | 安装依赖 | 允许 |
| 用户手动下载 | GitHub Releases 的 Nano 权重 | 权重 | 用户本人完成 |

### 7.2 明确未执行

- 未运行 `repo/test_community_fish_detector.py`（该脚本会自动下载 nano/small/medium 三个权重）。
- 未运行 `wget`、`curl`、`urllib.request.urlretrieve`、`requests.get` 等权重下载命令。
- 未下载 LILA / FathomNet 数据集。
- 未下载 Small / Medium / Large 权重。
- 未执行任何训练、微调、导出或数据标注命令。
- 未使用 YOLOv12x / Ultralytics。

### 7.3 代码级防下载

`cfd_common.py` 中的 `no_weight_download()` 在模型加载期间把 `rfdetr.assets.model_weights._download_file` 替换为直接抛异常的桩函数。即使依赖内部尝试下载，也会立即失败，而不是静默联网。本项目自己的脚本不含任何下载权重的代码。

### 7.4 权重来源证明

- 权重文件由用户手动放置，本地 SHA-256：
  `E3EAC301B778E251C3826EAE247CC783E1F2DAB3FD71A18DE92BF3E8999C6F10`
- 本项目只读取该本地文件，`resolve_weights()` 在文件缺失时直接报错并停止。
- 官方脚本 `load_model()` 的 `assert os.path.isfile(detector_file)` 也会在缺失时失败。

## 8. 已知警告（不影响结果）

- `torch.distributed.elastic` 在 Windows 上提示不支持 redirects；这是导入期提示，与推理无关。
- rfdetr 提示模型未调用 `inference()` 优化；本项目在 CPU 上刻意不启用，以保持官方默认数值行为。
- `pkg_resources` / `tqdm` 的编码提示不影响检测结果。
