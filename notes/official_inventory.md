# 官方仓库与推理口径清单

记录时间：2026-11-26（Asia/Shanghai）
状态：已完成官方仓库阅读；**尚未安装依赖、尚未运行推理、尚未下载任何权重**。

## 1. 官方来源与版本

- 仓库：<https://github.com/filippovarini/community-fish-detector>
- 本地克隆目录：`repo/`
- 克隆方式：`git clone --depth 1 --single-branch --branch main`
- 当前提交：`e08726919271406f88a19ade59e24afeb5bb9910`
- 提交时间：2026-10-04 17:45:45 -0700
- 提交标题：`more careful handling of optimize_for_inference`
- `repo/rf_detr_batch_inference.py` SHA-256：
  `F1CB6C2B47AE72880FF2B2C2A7BFB1E9361EAA74FB0EB2A445DF063A1BB15B75`
- 该文件保持官方原样，未做任何修改。

## 2. 目标模型（唯一使用的模型）

README 模型表第 3 行：

| 项目 | 值 |
|--|--|
| 模型 | `cfd-2026.02.02-rf-detr-nano-640` |
| 架构 | RF-DETR Nano |
| 输入分辨率 | 640 |
| 类别数 | 1（`fish`） |
| 验证集 AP（官方自报） | .596 |
| 权重文件名 | `cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth` |
| 官方下载地址 | `https://github.com/filippovarini/community-fish-detector/releases/download/2026.07.06-release/cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth` |
| 本地目标路径 | `models/cfd-rf-detr-nano-640-2026.02.02.cp-011.20260706-release.pth` |

说明：官方 AP 是作者在私有验证划分上的自报值，本项目的抽查**不会**复现或伪造 mAP/准确率。

## 3. 权重加载方式（关键结论）

官方 `rf_detr_batch_inference.py` **没有自动下载逻辑**，也未写死权重路径：

1. 命令行第 1 个位置参数是 `detector_file`（第 800 行附近），类型为 `.pth` 路径；
2. `run_detector_batch()` 先执行 `assert os.path.isfile(detector_file)`；
3. `load_model()` 用 `torch.load(..., map_location='cpu')` 只读取 checkpoint 元数据，要求存在顶层 `model_config`；
4. 随后调用 `rfdetr.from_checkpoint(detector_file)`，由 checkpoint 元数据解析 Nano 架构与 640 分辨率；
5. 类别名从 `model.class_names` 读取，构造 `detection_categories`。

因此：**不需要改动官方脚本**，只要把本地权重完整路径作为 `detector_file` 传入即可。

## 4. 明确绕开的自动下载脚本

`repo/test_community_fish_detector.py` 会自动下载 **nano / small / medium 三个模型**：

- 第 24–31 行：拼接 GitHub Releases URL；
- 第 62–73 行：若本地不存在则 `urllib.request.urlretrieve()` 下载；
- 第 36 行与第 46 行：默认遍历三个模型；
- 第 89 行：视频采样被改成 `time_sample=0.25`（4 fps），**不符合本项目要求的官方默认 1 fps**。

处理决定：

- **不运行该脚本**；
- 不使用其中的 `time_sample=0.25` 口径；
- 只调用 `rf_detr_batch_inference.py` 的 `run_detector_batch()`，显式传入本地权重路径；
- 本项目自己的封装中不包含任何 `urlretrieve`、`wget`、`curl` 或权重下载代码。

## 5. 官方默认口径

| 口径 | 官方默认值 | 出处 |
|--|--|--|
| 置信度阈值 | `0.005` | `DEFAULT_CONFIDENCE_THRESHOLD`（第 52 行） |
| 视频采样 | 每 **1.0 秒** 一帧 | `DEFAULT_SECONDS_PER_VIDEO_FRAME = 1.0`（第 63 行）；未指定 `--frame_sample` / `--time_sample` 时生效（第 676–677 行） |
| 采样实现 | 将 `time_sample` 转为 `every_n_frames = -1.0`，交给 MegaDetector 的 `run_callback_on_frames_for_folder()` | 第 479–480 行、第 499 行附近 |
| 图片输入 | 单文件或文件夹递归搜索 | `find_images()` / `is_video_file()` |
| 视频输入 | 单文件或文件夹递归搜索；逐采样帧调用 `model.predict()` | `_run_detector_on_videos()` |
| 推理批次 | 图片默认 `batch_size=1`；视频逐帧 | 第 887 行、第 499 行附近 |
| 输出格式 | MegaDetector JSON（`format_version` 1.5） | 第 760–780 行附近 |

## 6. 输出 JSON 结构（官方）

顶层：

```json
{
  "info": {
    "format_version": "1.5",
    "detector": "<权重文件名>",
    "detection_completion_time": "...",
    "detector_metadata": {
      "model_type": "RFDETRNano",
      "image_size": 640,
      "optimized_for_inference": false,
      "confidence_threshold": 0.005
    }
  },
  "detection_categories": {"0": "fish"},
  "images": []
}
```

图片条目：

```json
{
  "file": "相对输入根目录的路径",
  "detections": [
    {"category": "0", "conf": 0.93, "bbox": [x_min, y_min, width, height]}
  ]
}
```

- `bbox` 为**归一化** `[x_min, y_min, width, height]`，不是像素坐标；
- `category` 为字符串 `"0"`，对应唯一类别 `fish`；
- 视频条目额外含 `frame_rate`、`frames_processed`（采样帧号列表），每条检测额外含 `frame_number`；
- 官方视频条目**不直接给出逐帧计数**，逐帧计数需由本项目按 `frame_number` 聚合，并对“零检测”的采样帧补 0。

## 7. 范围与禁止项（写入实现约束）

- 只做推理，不训练、不微调；
- 只有 `fish` 一个类别，报告中不得写具体鱼种；
- 不做个体跟踪、不做跨帧 ID；
- 无 Web 界面；
- 不使用已弃用的 YOLOv12x 变体，不运行 `README-yolo.md` 相关流程；
- `test-images/` 自带：14 张 `.jpg` + 1 段 `.mp4`（`3883897-hd_1920_1080_30fps.mp4`，4,425,689 字节）；
- 不下载 LILA / FathomNet 大型数据集；
- 视频计数是**采样帧上的检测数**，不能表述为视频中鱼的唯一总数。

## 8. 许可口径（待写入 README）

- 官方 README 模型表把 RF-DETR 推理许可标为 `Apache`；
- 但仓库根目录**没有 `LICENSE` 文件**（已检查，无 `LICENSE*`）；
- 因此许可链条未完全闭合：作者主页/README 声明 Apache 2.0，但仓库缺少正式许可文本；
- 本项目只做研发验证；商用前需向作者确认；
- 不使用 AGPL 的 YOLOv12x 权重/代码。

## 9. 权重到位后的实测确认（2026-11-26）

- [x] 权重精确字节数：`122,056,633` bytes（116.4 MiB）
- [x] SHA-256：`E3EAC301B778E251C3826EAE247CC783E1F2DAB3FD71A18DE92BF3E8999C6F10`
- [x] `torch.load` 能读出 `model_config`
- [x] `rfdetr.from_checkpoint` 在 CPU 上加载成功
- [x] `model.class_names == ['fish']`
- [x] 解析结果：`RFDETRNano`、`image_size=640`、`device=cpu`
- [x] `model_config.num_classes = 0`（head 只有 1 个 logit：`class_embed.weight` 形状 `[1,256]`），`args.class_names=['fish']`
- [x] 视频采样不依赖系统 ffmpeg：MegaDetector 用 OpenCV `VideoCapture` + `grab()` 解码
- [x] 官方脚本 `run_detector_batch()` 成功处理测试视频，采样帧号与逐帧 0.005 计数均与本项目封装一致
- [x] 依赖兼容性：`megadetector-utils` 必须锁 `10.0.26`；10.0.27+ 移除了官方脚本传入的 `error_on_empty_video`
- [x] 官方脚本未修改，SHA-256 仍为 `F1CB6C2B47AE72880FF2B2C2A7BFB1E9361EAA74FB0EB2A445DF063A1BB15B75`

实测阈值行为：

| 阈值 | 单图检测数 | 视频单帧检测数 |
|--:|--:|--:|
| 0.005（官方默认） | 300 | 284–299 |
| 0.25（官方可视化脚本） | 2 | 2–10 |
| 0.50 | 1 | 1–7 |

0.005 在 300 查询上限处饱和，因此项目同时保留官方 0.005 原始计数和 0.25 可读计数，详见 `results/run_report.md`。

## 10. 两种视频模式（本项目新增的可选封装）

官方 `rf_detr_batch_inference.py` 只提供 1 秒采样（`time_sample=1.0`），没有逐帧全检开关。
本项目在 `video_predict.py` 中增加两种互斥模式，默认仍是官方口径：

| 模式 | 参数 | 行为 | 是否官方默认 |
|--|--|--|--|
| `sampled` | `--mode sampled`（默认） | `int(1.0 × fps)` 帧间隔；29.97 fps 测试视频为每 29 帧 1 帧，共 8 帧 | 是 |
| `all` | `--mode all` | `every_n_frames=1`，解码并检测每一帧；测试视频 206 帧 | 否 |

实现方式：

- `sampled`：向 MegaDetector 的 `run_callback_on_frames()` 传 `every_n_frames=-1.0`，由官方逻辑换算；
- `all`：传 `every_n_frames=1`，同一官方解码/回调函数，不另写采样器；
- 两种模式都流式读取，不把整段视频放进内存；
- 输出文件按模式分开命名，互不覆盖；
- 两种模式都只输出逐帧检测计数，不做跟踪，不能相加成视频总鱼数。

这样既保留官方可复现口径，也允许用户在明确知情的情况下选择逐帧全检。

