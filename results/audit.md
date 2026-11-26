# 执行审计日志

日期：2026-11-26
目的：证明本项目只做推理，未训练、未下载权重/大型数据集、未运行自动下载入口。

## 1. 网络动作清单

| 时间（约） | 动作 | 目标 | 备注 |
|--|--|--|--|
| 14:38–14:50 | `git clone` | `github.com/filippovarini/community-fish-detector` | 官方仓库 + `test-images/`，允许 |
| 15:56 | `pip download/install` | `download.pytorch.org/whl/cpu` | torch 2.9.1+cpu / torchvision 0.24.1+cpu |
| 15:57 | `pip install` | PyPI | rfdetr 1.12.1、megadetector-utils、依赖 |
| 16:04 | `pip install` | PyPI | 降级锁定 megadetector-utils 10.0.26 |
| — | 手动下载 | GitHub Releases | **由用户本人完成**，本项目未执行 |

没有执行的网络动作：

- 没有 `wget`
- 没有 `curl`
- 没有 `urllib.request.urlretrieve`
- 没有 `requests.get` 下载权重
- 没有 Hugging Face 模型下载（加载时设置 `HF_HUB_OFFLINE=1`）
- 没有 LILA / FathomNet 数据集下载

代码级搜索（项目自己的 `.py`）：

```powershell
Select-String -Path predict.py,video_predict.py,cfd_common.py `
  -Pattern 'urlretrieve|requests\.get|wget|curl|http://|https://'
```

结果：**无匹配**。

## 2. 权重来源

| 项目 | 值 |
|--|--|
| 文件 | `models/cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth` |
| 字节数 | 122,056,633 |
| SHA-256 | `E3EAC301B778E251C3826EAE247CC783E1F2DAB3FD71A18DE92BF3E8999C6F10` |
| 放置者 | 用户本人手动下载并放置 |
| 本项目是否下载 | **否** |

`cfd_common.resolve_weights()` 只接受已存在的本地文件；文件不存在立即报错。
`cfd_common.no_weight_download()` 在加载期间把 `rfdetr` 的 `_download_file` 替换为抛异常的桩函数。

## 3. 未训练证明

本项目只调用：

- `rfdetr.from_checkpoint()`：加载权重；
- `model.predict()`：前向推理；
- 官方 `convert_detections_to_md_format()`：坐标格式转换；
- OpenCV：解码、画框、写视频。

没有调用：

- `model.train()`
- `optimizer.step()`
- `loss.backward()`
- 任何训练/微调脚本
- 任何数据加载器/标注流程

项目代码中不存在 `train`、`fit`、`optimizer`、`backward` 等训练逻辑。

## 4. 未运行自动下载入口

`repo/test_community_fish_detector.py` 未执行。该脚本会：

- 下载 nano / small / medium 三个权重；
- 把视频采样改为 `time_sample=0.25`。

本项目只使用 `repo/rf_detr_batch_inference.py` 的函数，并通过本地权重路径调用。

## 5. 官方一致性证据

对同一测试视频，使用官方 `run_detector_batch()` 和本项目 `video_predict.py` 分别运行：

| 项目 | 结果 |
|--|--|
| 官方采样帧号 | `0,29,58,87,116,145,174,203` |
| 本项目采样帧号 | 同左 |
| 官方 0.005 计数 | `299,284,297,290,296,294,284,297` |
| 本项目 0.005 计数 | 同左 |
| 帧号一致 | 是 |
| 计数一致 | 是 |

官方对照输出：`outputs/official_video_reference.json`。

### 5.1 两种视频模式

`video_predict.py` 现在支持：

- `--mode sampled`（默认）：官方 1 秒采样；
- `--mode all`：逐帧全检，`every_n_frames=1`。

两种模式都调用 MegaDetector 的 `run_callback_on_frames()`，只是传入的帧间隔不同；
输出文件按模式分开，避免覆盖。`all` 模式不是官方默认，报告单列。

`all` 模式实测：

- 处理 206/206 帧，0.005 计数 279–300，0.25 可读计数 2–14；
- 总墙钟时间 630.62 s，平均 2.866 s/帧；
- 在 8 个原采样帧上，0.25 计数与 `sampled` 完全一致（10,5,10,7,5,5,3,2）；
- 输出 `outputs/3883897-hd_1920_1080_30fps_annotated_allframes.mp4`（9,935,897 字节，206 帧，29.97 fps）。

## 6. 依赖兼容性处理记录

- 首次安装 `megadetector-utils==10.0.28`；
- 运行官方视频脚本报：
  `TypeError: run_callback_on_frames_for_folder() got an unexpected keyword argument 'error_on_empty_video'`
- 回溯 wheel 签名：10.0.24–10.0.26 支持该参数，10.0.27+ 不支持；
- 锁定 `megadetector-utils==10.0.26`；
- 未修改官方脚本，脚本 SHA-256 保持不变。

## 7. 产物核对

| 产物 | 存在 | 说明 |
|--|--|--|
| `outputs/val_..._annotated.jpg` | 是 | 单图带框 |
| `outputs/val_..._detections.json` | 是 | 300 个 0.005 候选框 + 0.25 可读计数 |
| `outputs/3883897..._annotated.mp4` | 是 | 8 帧，1 fps，1920×1080（sampled） |
| `outputs/3883897..._annotated_allframes.mp4` | 是 | 206 帧，29.97 fps，1920×1080（all） |
| `results/video_counts.csv` | 是 | 8 个采样帧（sampled） |
| `results/video_summary.json` | 是 | 双阈值汇总与耗时（sampled） |
| `results/video_counts_allframes.csv` | 是 | 206 帧（all） |
| `results/video_summary_allframes.json` | 是 | 206 帧汇总（all） |
| `results/frames/*.png` | 是 | 5 个抽查帧（sampled） |
| `results/frames_allframes/*.png` | 是 | 5 个抽查帧（all） |
| `results/run_report.md` | 是 | 目测记录与口径 |

## 8. 说明

- 本机同时运行了其他项目的 Python 批处理，导致部分复跑耗时明显高于空载首跑；报告中同时记录了两组观测值。
- 没有真值标注，因此没有 mAP/准确率/召回率；所有目测结论均为人工观察。
- 本审计只证明当前工作目录内的操作；不覆盖用户手动下载过程。
