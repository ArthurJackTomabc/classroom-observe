# 课堂观察 · 复刻版（加画面识别）

复刻 codex 版课堂分析报告（lg.zhongruangroup.com/video/report），在其"纯语音管道"基础上**新增画面识别**（YOLO11n-pose 姿态规则）。

## 模型与体积

| 组件 | 模型 | 体积 |
|---|---|---|
| 语音转写 1 | faster-whisper small int8 (GPU) | 461 MB |
| 语音转写 2（交叉验证） | sherpa-onnx Paraformer-zh small int8 (CPU) | 75 MB |
| 说话人区分 | log-mel 声纹聚类 + 教师口吻文本回捞 | ~0（numpy 手写） |
| 画面识别 | YOLO11n-pose (onnx, DML/CUDA) | 6 MB |
| 合计 | | ~540 MB |

## 双引擎交叉验证 + 中英双语

- 每段音频由 faster-whisper 与 Paraformer 独立转写：关键词/提问/活动判定取两引擎**并集**，
  展示文本保留 whisper（带标点）；payload 记录 `asr_agree` 一致率（中文课实测 0.66）。
- 语言自动检测（中文字符占比）：中文课 / 英语课词表自动切换（提问、教学用语、
  讨论指令、上台指令、教师口吻回捞均双语）。英语课实测：探究式英文提问（Why / Can anyone
  explain）、教学用语命中正常，双引擎一致率 0.92。
- 已知限制：TTS 合成音上声纹聚类分不开师生；whisper 偶发漏段（由双引擎一致性暴露）。

## 模型下载（首次运行前）

```bash
mkdir -p models/weights && cd models

# 1. faster-whisper small（~461MB）
curl -L https://huggingface.co/Systran/faster-whisper-small/resolve/main/model.bin -o faster-whisper-small/model.bin   # 及同仓库其余文件

# 2. Paraformer-zh small（~75MB）
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2
tar xjf sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2

# 3. YOLO11n-pose（~6MB）
curl -L https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt -o weights/yolo11n-pose.pt
# 导出 onnx：pip install ultralytics && yolo export model=weights/yolo11n-pose.pt format=onnx
```

## 一键生成报告

命令行：

```bash
D:/Python/Python312/python.exe run_all.py data/media/44526666785-1.mp4
```

产物：`data/reports/<id>.html`（单文件报告页，视频在同目录 media/，双击即可回放）。

## 上传即解析（推荐）

```bash
python server.py   # http://127.0.0.1:8080/video
```

打开 `/video` 点击"上传并分析"→ 未选文件时自动弹出文件选择框，选完自动开始上传；
页面实时显示阶段与进度（抽帧 → 语音转写 → 声纹聚类 → 画面识别 → 融合报告）→ 完成后点"打开报告"。
任务串行排队，多视频依次解析不争 GPU；同名视频重传命中缓存秒出。

- `POST /video/api/uploads?filename=` 上传视频（octet-stream），同名命中缓存直接返回报告
- `GET  /video/api/jobs` 任务状态（filename/status/percent/report_id）
- `POST /video/api/jobs/{id}/retry` 失败重试
- `GET  /video/api/reports` 报告列表（title/duration/has_video）`

- `GET  /video/api/reports`        报告列表
- `PUT  /video/api/reports/{id}`   保存修订（页面"保存修订"按钮调用）
- `GET  /video/report/{id}`        报告页（媒体走 /video/media/）
- `GET  /video/media/{name}`       视频流（支持 Range）

## 流水线

视频 → ffmpeg 抽轨(16k)+抽帧(1fps) → faster-whisper(GPU int8, 70s/43min)
→ log-mel+KMeans 声纹聚类（教师/学生）→ YOLO11n-pose 逐秒姿态（举手/伏案/人数/髋部偏移/场景切换）
→ 规则融合（14 类标签 + 活动段 + 判断依据）→ 单文件 HTML 报告。

中间产物缓存在 `data/cache/`（asr.json / rows.json / vision.json），可断点续跑。

## 实测（本课 43.6 分钟，RTX 3060）

| 阶段 | 耗时 |
|---|---|
| 抽轨+抽帧(2617帧) | 27 s |
| ASR (GPU int8) | 70 s |
| 声纹聚类 | 2 s |
| 画面识别 (DML) | 99 s |
| 融合+报告 | <5 s |
| **合计** | **约 4 分钟** |

报告为单文件 HTML（551KB），雷达图/时间轴/图表/复核表格/CSV 导出/打印全部可用，双击离线打开或 `python server.py` 在线访问。
