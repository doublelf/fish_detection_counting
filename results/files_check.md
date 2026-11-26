# 文件与权重校验

校验时间：2026-11-26
校验环境：Windows 11，项目内 `.venv`（Python 3.12.14）
**本步骤没有下载任何权重或数据集。**

## 1. 权重文件

| 检查项 | 结果 |
|--|--|
| 路径 | `models/cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth` |
| 存在 | 是 |
| 精确字节数 | `122,056,633` bytes |
| 换算大小 | `116.4 MiB`（约 116 MB） |
| SHA-256 | `E3EAC301B778E251C3826EAE247CC783E1F2DAB3FD71A18DE92BF3E8999C6F10` |
| 文件类型 | PyTorch checkpoint（zip 容器） |
| 顶层键 | `args`, `model`, `model_config`, `model_name`, `rfdetr_version` |
| checkpoint 记录版本 | `rfdetr_version = 1.8.3` |
| `model_name` | `RFDETRNano` |
| `model_config.resolution` | `640` |
| `args.class_names` | `['fish']` |
| `class_embed.weight` 形状 | `torch.Size([1, 256])` |
| 本地加载 | `torch.load(..., map_location='cpu')` 成功，0.08 s |
| 官方加载器 | `rfdetr.from_checkpoint()` 成功，解析为 `RFDETRNano` |
| 设备 | CPU（本机无 NVIDIA GPU） |
| 类别数 | 1，类别名 `fish` |

结论：文件完整、大小符合预期、可被官方加载器加载。**没有运行任何权重下载命令。**

## 2. 测试照片（14 张）

目录：`repo/test-images/`

| # | 文件名 | 尺寸 | 字节数 |
|--:|--|--|--:|
| 1 | `val_00004064JPEGImages_#_fathomnet_bccd035c-46a4-47f8-9ec7-8f7abec6db96.jpg.jpg` | 1600×1200 | 223,187 |
| 2 | `val_00017078JPEGImages_#_CDFW-LakeCam-Misc-SpiderBlocks3_00_03_00.200000.jpg.jpg` | 1600×900 | 126,809 |
| 3 | `val_00025628JPEGImages_#_kakadu_141.jpg.jpg` | 1600×900 | 125,576 |
| 4 | `val_00027681JPEGImages_#_kakadu_9942.jpg.jpg` | 1600×900 | 245,561 |
| 5 | `val_00029364JPEGImages_#_kakadu_17954.jpg.jpg` | 1600×900 | 101,005 |
| 6 | `val_00030018JPEGImages_#_kakadu_21116.jpg.jpg` | 1600×900 | 183,475 |
| 7 | `val_00087980yolov6_salmon_#_valid_#_09-25-2019_00-09-52_m_right_bank_underwater_frame_000058.jpg.jpg` | 1600×900 | 93,555 |
| 8 | `val_00088011yolov6_salmon_#_valid_#_09-26-2019_00-52-11_m_right_bank_underwater_frame_014695.jpg.jpg` | 1600×900 | 93,873 |
| 9 | `val_00089325yolov6_salmon_#_valid_#_09-26-2019_01-58-43_m_right_bank_underwater_frame_000733.jpg.jpg` | 1600×900 | 86,708 |
| 10 | `val_00090814yolov6_salmon_#_valid_#_2019-08-10_12-12-23_right_bank_frame_000137.jpg.jpg` | 1600×900 | 119,142 |
| 11 | `val_00091682yolov6_salmon_#_valid_#_09-26-2019_00-52-11_m_right_bank_underwater_frame_001594.jpg.jpg` | 1600×900 | 87,462 |
| 12 | `val_00092188yolov6_salmon_#_valid_#_09-13-2020_00-21-07_m_salmon_camera_frame_000074.jpg.jpg` | 1600×900 | 156,728 |
| 13 | `val_00095980yolov6_salmon_#_valid_#_2019-10-08_00-52-38_right_bank_frame_000057.jpg.jpg` | 1600×900 | 74,262 |
| 14 | `val_00101054yolov6_salmon_#_valid_#_09-26-2019_02-30-04_m_right_bank_underwater_frame_000030.jpg.jpg` | 1600×900 | 83,564 |

统计：**14 张 `.jpg`**，合计 1,800,907 字节（约 1.72 MiB）。

> 说明：部分文件名含 `salmon`、`kakadu`、`yolov6` 等词，这些是官方数据源的文件命名，**不是模型分类结果，也不代表本项目使用 YOLO**。模型只有 `fish` 一个类别，本项目不做物种识别。

## 3. 测试视频（1 段）

| 检查项 | 结果 |
|--|--|
| 路径 | `repo/test-images/3883897-hd_1920_1080_30fps.mp4` |
| 字节数 | 4,425,689 bytes（约 4.22 MiB） |
| 容器/编码 | MP4 / H.264（OpenCV 可解码） |
| 分辨率 | 1920×1080 |
| FPS | 29.97002997002997 |
| 总帧数 | 206 |
| 时长 | 6.874 s |
| 官方 1 s 采样换算 | `int(1.0 × 29.97002997) = 29` 帧 |
| 采样帧号 | `0, 29, 58, 87, 116, 145, 174, 203` |
| 采样帧数 | 8 |

注意：官方“每秒 1 帧”的实现是 **按帧间隔取整**，因此本视频实际为每 29 帧取 1 帧（间隔 0.9677 s），而不是按时间戳精确取 1.000 s。这是官方 `MegaDetector` 的既有口径，本项目未改。

## 4. 未使用的文件

- `repo/test_community_fish_detector.py`：包含自动下载三个权重的逻辑，**未执行**。
- `repo/README-yolo.md`：YOLOv12x 已弃用，**未使用**。
- `repo/assets/`：官方 README 示例图，与推理无关，**未用于实验**。
- LILA / FathomNet 大型数据集：**未下载**。

## 5. 校验命令（可复现）

```powershell
Get-Item models\cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth |
  Select-Object FullName,Length
Get-FileHash models\cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth -Algorithm SHA256
.\.venv\Scripts\python.exe -c "import torch; p=r'models\cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth'; c=torch.load(p,weights_only=False,map_location='cpu'); print(sorted(c.keys()))"
```
