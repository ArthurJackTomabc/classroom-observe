# 课堂观察分析

本地视频分析：抽取音频和画面，语音转写、说话人聚类、姿态检测与规则融合，生成可复核的 HTML 报告。**结果是辅助初判，不是课堂质量或教师考核结论**；请人工核对。上传课堂视频前应取得学校及师生的授权，保护未成年人隐私。

## 安装与运行

安装 Python 依赖：`pip install -r requirements.txt`。按设备安装兼容的 ONNX Runtime / CUDA；CPU 可运行但速度较慢。准备模型后：

```bash
python run_all.py path/to/lesson.mp4
# 或启动上传页面
python server.py
```

打开服务输出的地址 `/video`；报告与中间结果在 `data/` 下。模型在 `models/`，均不提交到 Git。服务目前没有登录、鉴权或传输加密，**不要直接暴露到公网或校园网**；真实课堂数据仅应在受控环境使用，并由部署方配置访问控制、加密和数据保留策略。

## 模型准备

- **主转写**：faster-whisper 默认 `medium`；如已有 `models/faster-whisper-small/model.bin` 且未指定模型，会沿用本地 small。也可设置 `CLASSROOM_WHISPER_MODEL` 为本地完整 CTranslate2 模型目录或 faster-whisper 支持的模型名。联网下载依赖相应模型源；离线部署请提前准备完整模型文件，而非仅 model.bin。
- **中文辅助转写**：下载并解压 [sherpa-onnx Paraformer-zh small](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2) 到 `models/sherpa-onnx-paraformer-zh-small-2024-03-09/`，包含 `model.int8.onnx` 和 `tokens.txt`。英文课不使用这个中文引擎。
- **姿态**：将 YOLO11n-pose ONNX 放在 `models/weights/yolo11n-pose.onnx`。如需从 [YOLO11n-pose 权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt) 导出，安装 `ultralytics`，运行 `yolo export model=models/weights/yolo11n-pose.pt format=onnx imgsz=960`。权重和导出尺寸应与配置一致。
- **声纹**：未配置声纹模型时使用简易 log-mel 聚类，效果有限。代码提供实验性的 CAM++ ONNX 接口，通过 `CLASSROOM_CAMPP_MODEL` 指定路径；模型输入格式和预处理必须与实现匹配，目前尚未使用真实模型验证，不能保证有效；加载或推理失败会回退。

## 参数

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `CLASSROOM_WHISPER_MODEL` | medium（本地已有 small 时优先 small） | 转写模型 |
| `CLASSROOM_WHISPER_DEVICE` / `CLASSROOM_WHISPER_COMPUTE` | cuda / int8_float16 | 推理设备与精度；加载失败可回退 CPU int8 |
| `CLASSROOM_WHISPER_BEAM` | 5 | 解码 beam size |
| `CLASSROOM_YOLO_MODEL` / `CLASSROOM_YOLO_IMGSZ` / `CLASSROOM_YOLO_CONF` | yolo11n-pose / 960 / 0.25 | 姿态模型、输入尺寸与阈值 |
| `CLASSROOM_FRAME_FPS` | 1 | 抽帧率（正整数） |
| `CLASSROOM_ENHANCE` | 0 | 设为 1 开启音频高通与降噪，可能损伤人声，需对比验证 |
| `CLASSROOM_CACHE_VERSION` | 3 | 手动变更以强制刷新中间缓存 |
| `CLASSROOM_CAMPP_MODEL` | `models/3dspeaker_speech_campplus_sv_zh_en_16k_common.onnx` | 实验性声纹模型路径 |

缓存按视频内容和配置校验；替换同路径模型文件后，请更改缓存版本。重名上传会保存为新文件。旧报告可保留。

## 举手与站立候选

使用现有 YOLO11-pose 关键点：腕部相对肩部的位置给出疑似举手；髋、膝、踝可见且腿部近似伸直向下时给出疑似站立。报告的“画面行为候选”列出可点击回放的区间；腿部被桌椅遮挡时不作站立判断，并显示可观察窗口数。候选包含教师，不能当作学生人数或行为次数，也不能证明发生了从坐到站的动作。

默认 1fps、每 2 秒一个候选窗口，短暂动作可能漏掉；可尝试 `CLASSROOM_FRAME_FPS=2` 提高采样，但处理时间与存储占用会增加。更清晰的全身机位或合适的更大 pose 模型可能有所帮助，远景和遮挡仍需人工复核。更新后需重新分析视频，旧报告不会自动新增候选列表。

## 局限与改进建议

- “发言最长的簇是教师”只是启发式；小组讨论、多人重叠、教师少说话时可能出错。无可靠说话人特征的段在现有报告中也可能被计为非教师，须核对；不要把时长统计当作真值。
- 能量 VAD 会将背景噪声当语音，中文补段可能产生幻觉或重复。课堂视频中英混讲、多人同时说话及术语会影响识别；英文不使用中文第二引擎。双引擎文本一致率不是准确率。
- 姿态只基于稀疏画面，遮挡、远景和机位会影响举手/伏案判断；不能据此判断学生注意力或真实学习成效。活动类型由规则推测，须复核。
- 建议先选取本校经授权的不同学科和机位视频，人工标注转写、师生发言、提问和活动边界，按课统计字错率、师生判定及活动边界误差；再依据错误分布测试专业说话人分离、语音 VAD、教学领域词表和更高分辨率模型。重点保留低置信度片段供教师复核。

## 基础测试

```bash
python tests/test_fuse.py
python tests/test_speaker_vad.py
python tests/test_asr.py
python tests/test_pipeline.py
python tests/test_vision.py
# API 测试还需 pip install httpx
python tests/test_server.py
```

这些仅是合成音频、模拟模型和规则测试，不能代替真实课堂、模型加载、浏览器及端到端验证。
