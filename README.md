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

上传页的"分析任务"和"历史报告"列表均提供**删除**按钮（二次确认）：删除任务会清理记录，已完成任务连带其报告与缓存；删除报告会清理报告、分析缓存与上传原片，不可恢复。运行中的任务不可删除。对应接口 `DELETE /video/api/jobs/{id}`、`DELETE /video/api/reports/{id}`（后者加 `?delete_media=false` 可保留原片）。

## 模型准备

- **中文主转写**：阿里 SenseVoiceSmall（sherpa-onnx int8，模型约 228MB，中文 CER 远低于 Whisper、CPU 约 17 倍实时）。首次分析中文课时自动下载到 `models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/`（约 163MB）；离线部署请预先下载解压并设 `CLASSROOM_SENSEVOICE_DOWNLOAD=0`。模型不可用时自动回退 Whisper；`CLASSROOM_ZH_ASR=whisper` 可切回旧行为。
- **英文主转写/回退**：faster-whisper。自动挑选本地模型，优先 `models/faster-whisper-turbo-int8/`（large-v3-turbo 的 int8 CTranslate2 量化，约 820MB，≤1GB，中文数学术语识别显著优于 small），其次 `models/faster-whisper-small/`；都没有时按 `CLASSROOM_WHISPER_MODEL`（默认 medium）联网下载。也可设置 `CLASSROOM_WHISPER_MODEL` 为本地完整 CTranslate2 模型目录或 faster-whisper 支持的模型名。离线部署请提前准备完整模型文件，而非仅 model.bin。
- **中文辅助转写**：下载并解压 [sherpa-onnx Paraformer-zh small](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2) 到 `models/sherpa-onnx-paraformer-zh-small-2024-03-09/`，包含 `model.int8.onnx` 和 `tokens.txt`。英文课不使用这个中文引擎。
- **姿态**：默认 YOLO11s-pose（约 20MB，检出与关键点精度优于 n 档）。首次分析时若 `models/weights/yolo11s-pose.onnx` 缺失，会尝试从 Ultralytics 官方发布下载 pt 并导出（导出需 `pip install ultralytics`）；仍不可用且已有 `yolo11n-pose.onnx` 时自动回退 n 档，报告 meta 如实记录实际模型。也可手动导出：`yolo export model=models/weights/yolo11s-pose.pt format=onnx imgsz=960`。权重和导出尺寸应与配置一致；纯 CPU 机器觉得慢可设 `CLASSROOM_YOLO_MODEL=yolo11n-pose`。
- **小模型组合（1G 内，默认开，免 Ollama）**：bge-small-zh 量化 ONNX（约 24MB）首次分析时自动下载到 `models/bge-small-zh-v1.5/`，经已有依赖 onnxruntime 直跑；第三票是字符分类器（无模型文件）。加上姿态 s 模型总新增约 44MB。下载失败自动回退纯规则，不影响分析；离线部署请预置模型文件并设 `CLASSROOM_SMALL_DOWNLOAD=0`。已装 Ollama 的机器可设 `CLASSROOM_SMALL_BACKEND=ollama` 改走 Ollama 的 bge+Qwen3-0.6B。见下方“小模型三路投票”。
- **声纹**：下载 [CAM++ 声纹模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx)（约 28MB）到 `models/3dspeaker_speech_campplus_sv_zh_en_16k_common.onnx`，或经 `CLASSROOM_CAMPP_MODEL` 指定路径。优先走 sherpa-onnx 官方 `SpeakerEmbeddingExtractor`（内置匹配的 fbank+CMN 预处理）；缺失/失败回退裸 ONNX，再回退 log-mel（效果有限）。

## 参数

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `CLASSROOM_WHISPER_MODEL` | 自动挑本地 turbo-int8 / small，否则 medium | 转写模型 |
| `CLASSROOM_WHISPER_DEVICE` / `CLASSROOM_WHISPER_COMPUTE` | cuda / int8_float16 | 推理设备与精度；加载失败可回退 CPU int8 |
| `CLASSROOM_WHISPER_BEAM` | 5 | 解码 beam size |
| `CLASSROOM_YOLO_MODEL` / `CLASSROOM_YOLO_IMGSZ` / `CLASSROOM_YOLO_CONF` | yolo11s-pose / 960 / 0.25 | 姿态模型、输入尺寸与阈值；s 文件缺失且有 n 时回退 n |
| `CLASSROOM_SMALL_MODELS` | 1 | 1G 内小模型组合三路投票；0 关闭 |
| `CLASSROOM_SMALL_BACKEND` | local | local=免 Ollama（bge ONNX+字符分类器）；ollama=走本地 Ollama |
| `CLASSROOM_OLLAMA_URL` / `CLASSROOM_SMALL_EMBED_MODEL` / `CLASSROOM_SMALL_CHAT_MODEL` | `http://127.0.0.1:11434` / `znbang/bge:small-zh-v1.5-q8_0` / `qwen3:0.6b` | 仅 ollama 后端 |
| `CLASSROOM_FRAME_FPS` | 1 | 抽帧率（正整数） |
| `CLASSROOM_TEACHER_ZONE` | -1（自动） | 讲台区 y 边界（画面高度比例）；行为计数只统计该线以下的学生区 |
| `CLASSROOM_ENHANCE` | 0 | 设为 1 开启音频高通与降噪，可能损伤人声，需对比验证 |
| `CLASSROOM_CACHE_VERSION` | 4 | 手动变更以强制刷新中间缓存 |
| `CLASSROOM_CAMPP_MODEL` | `models/3dspeaker_speech_campplus_sv_zh_en_16k_common.onnx` | CAM++ 声纹模型路径 |
| 本机 Ollama（自动探测） | 装有 `gemma4:e4b` 时自动启用 | 语义抽取活动指令事件：按 10 分钟分块调用 `/api/chat`（关思考、JSON Schema 约束输出、温度 0），与规则事件取并集，证据原话逐字核对。`CLASSROOM_OLLAMA=0` 关闭，`CLASSROOM_OLLAMA_MODEL` 换模型，`CLASSROOM_OLLAMA_URL` 指向局域网其他机器；探测不到自动回退规则 |
| `CLASSROOM_LLM_BASE_URL` / `CLASSROOM_LLM_MODEL` / `CLASSROOM_LLM_API_KEY` | 未设置 | 可选：OpenAI 兼容接口语义抽取（优先级高于 Ollama 自动探测）。设置后转写文本会发送到该接口，云端 API 需先确认授权与合规；失败自动回退规则 |

缓存按视频内容和配置校验；替换同路径模型文件后，请更改缓存版本。重名上传会保存为新文件。旧报告可保留。

## 举手与站立候选

使用现有 YOLO11-pose 关键点：腕部相对肩部的位置给出疑似举手；髋、膝、踝可见且腿部近似伸直向下时给出疑似站立。报告的“画面行为候选”列出可点击回放的区间；腿部被桌椅遮挡时不作站立判断，并显示可观察窗口数。候选包含教师，不能当作学生人数或行为次数，也不能证明发生了从坐到站的动作。

默认 1fps、每 2 秒一个候选窗口，短暂动作可能漏掉；可尝试 `CLASSROOM_FRAME_FPS=2` 提高采样，但处理时间与存储占用会增加。更清晰的全身机位或合适的更大 pose 模型可能有所帮助，远景和遮挡仍需人工复核。更新后需重新分析视频，旧报告不会自动新增候选列表。

画面层另做跨帧人物追踪（贪心匹配，无新模型）：轨迹出生在学生区、随后中心明显上移并进入讲台区停留，记为“疑似学生上台”事件并作为上台分享的画面证据；出生在讲台区的轨迹视为教师，巡视后返回不误报；前排学生起立擦过讲台区边界但中心未上移不计数。机位看不到讲台或检出太稀疏时该信号为零、活动判定保持中性，不会反向误导。

## 英语课支持

英语课与中文课走同一管线，自动适配，无需手动切换：

- **语言自动检测**：转写前对全片音频预检语言（不再只看前 30s），检出英语后自动注入英文课堂热词（quadratic function、parabola、vertex 等）并锁定英语解码；也可在代码调用 `asr.transcribe(..., language='en')` 强制。
- **分段方式**：按 VAD 语音区间逐段转写（一段=一次连续发声），师生切换处自然切开，时间戳不重叠、不丢字；该逻辑中英文通用，避免 whisper 把多人发言并成跨说话人大段导致声纹误归。
- **漏段补回**：中文课 SenseVoice 主引擎时用 SenseVoice 补段（失败回退 Paraformer），Paraformer 做逐段交叉验证；英语课改由 whisper 主引擎对 VAD 缺口逐段补转写（`asr.recover_gaps_whisper`），不再直接跳过。
- **师生判定**：CAM++ 声纹为中英双语模型（zh_en），英语课同样适用；二分类与时间平滑逻辑语言无关。
- **提问与用语**：英文词表按词边界匹配，疑问词覆盖 what/why/how/can you/do you 等（丢问号也能判提问），探究式含 explain/compare/justify/what if 等；活动判定（小组讨论/上台分享/随堂测试）使用英文指令词表。
- **报告**：页面元信息自动显示"英语课"；英语课无双引擎一致率（无第二引擎），显示为空属正常。

合成英语课端到端验证：`python make_en_test.py` 生成师生双声线测试片（需联网调 edge-tts），`python run_all.py data/media/en_test.mp4` 跑通后核对师生标注与活动段。真实英语课仍建议人工复核转写与活动边界。

## 活动识别（v4 转写驱动）

活动段（教师授课/上台分享/自主学习/小组讨论/随堂测试）由 `pipeline/activity.py` 判定：先从教师转写抽取指令事件（活动类型、预计时长、结束指令，带否定/将来时/回顾语境防护），再以 5 秒窗口融合多类证据打分，最后用带转移惩罚的状态机解码。证据包括教师/学生语音与学生碎语密度、伏案比例、讲台区人数与站立人数，以及两类新增信号：声学特征（`pipeline/acoustic.py`，持续中低能量嗡嗡声与“有声但转不出来”的部分指向多人低声讨论，区分讨论与静默类活动）和不同学生说话人数（CAM++ 学生段子聚类，区分一名学生上台讲与多名学生轮替讨论；log-mel 回退时无此信号、保持中性）。活动状态持续到结束指令或新指令，教师巡视指导、提醒时间等插话不会切碎活动段；“独立完成练习”判自主学习而非随堂测试，“请看黑板”不判上台分享。报告 payload 的 `meta.instruction_events` 与 `meta.activity_confidence` 记录指令证据与每段置信度，低置信段在原因中标注需复核；`meta.activity_windows` / `meta.acoustic_windows` 落盘窗口级特征，供后续训练与评估。

本机装有 Ollama 且有 `gemma4:e4b` 模型时，自动用它分块语义抽取指令事件（见参数表）；没有则纯本地规则运行，也可配置 `CLASSROOM_LLM_*` 走其他 OpenAI 兼容接口。开启后与规则事件取并集（重复事件互证加成，语义模型独有事件强度封顶），且每条事件的证据原话会与转写核对，对不上的丢弃，防止幻觉指令进入判定。

## 小模型三路投票（1G 内）

在 1G 模型预算内不用通用大模型，改用小模型组合补规则短板（`pipeline/small_models.py`，默认免 Ollama）：bge-small-zh 量化 ONNX 语义向量把每句教师话与各活动原型说法做相似度匹配（原型含授课负类，挡“请看黑板”这类易混句），补规则词表漏掉的变体说法；第三票是字符 n-gram 逻辑回归分类器（内置课堂指令说法训练，无模型文件），对单句做六选一分类。判定三路投票：语义与规则同活动命中则规则事件互证加成；语义与分类器一致且规则未命中才新增指令事件（强度低于规则强指令）；单路命中只记入 `meta.small_model_candidates` 供复核，不进状态机。将来时/讲规则/否定/回顾语境与规则同口径防护。英语课无中文语义模型，改以宽松触发词圈候选、分类器确认。模型下载/推理失败自动回退纯规则；`meta.small_models` 记录每节课的投票统计。已装 Ollama 时可设 `CLASSROOM_SMALL_BACKEND=ollama`，语义与第三票改走 Ollama 的 bge+Qwen3-0.6B。视觉大模型裁决低置信段不在 1G 预算内做（该档位视觉模型中文与远景细节不足），画面侧预算花在姿态模型升 s 档。

教学用语标签（引导/感受/鼓励/评价/一般提问/问候语）同理：带权模式规则严谨打标、证据不足弃权，bge 嵌入多标签分类器（带上下句上下文）补规则弃权的变体说法，一段可同时命中多类（如评价+鼓励），报告按多标签统计；学生齐声“老师好”标问候语。`meta.tag_model` 记录分类器补标数。

## 标注闭环与评估

报告 payload 里 `acts_original` 是系统原始预测，`acts` 是报告页修订后的当前版本；服务端保存修订时原始预测以库中版本为准留存（客户端改不动），并把修订差异（改动秒数、混淆方向）写入 `revision.diff`。在报告页把活动段改对保存后，运行：

```bash
python evaluate.py            # 评估 data/reports/ 下全部已修订报告
python evaluate.py --json eval.json
```

输出每类活动的时长加权精确率/召回率/F1、边界误差与主要混淆方向。未修订的报告默认不计入（没改过不等于预测全对）；旧报告没有原始预测留存，重新分析后生成的报告才可评估。攒够 10–20 节修订过的课后，这些标注可用于训练窗口分类器替代手调权重。

## 局限与改进建议

- 师生判定以 CAM++ 声纹聚类为主（教师簇由发言时长+教师口吻线索密度共同判定，时长接近时不只看最长簇），辅以时间平滑与文本兜底；声纹可信时关闭激进的文本回捞，避免把学生齐读误标教师。低置信段标“待核”，不计入师生统计，须人工复核。
- 画面行为（举手/站立/伏案）只统计学生区：自动估计讲台区排除教师手势；近景大目标（上台呈现者）不计举手；站立需 ≥2 人同时、举手/站立需连续多窗口才成候选，大幅抑制教师手势与单帧毛刺误报。多机位切换、远景遮挡仍可能漏检/误检，候选须回放确认。
- 能量 VAD 会将背景噪声当语音，中文补段可能产生幻觉或重复。课堂视频中英混讲、多人同时说话及术语会影响识别；英文不使用中文第二引擎。双引擎文本一致率不是准确率。
- 姿态只基于稀疏画面，不能据此判断学生注意力或真实学习成效。活动类型由规则推测，须复核。
- 建议先选取本校经授权的不同学科和机位视频，人工标注转写、师生发言、提问和活动边界，按课统计字错率、师生判定及活动边界误差；再依据错误分布测试专业说话人分离、语音 VAD、教学领域词表和更高分辨率模型。重点保留低置信度片段供教师复核。

## 基础测试

```bash
python tests/test_activity.py
python tests/test_fuse.py
python tests/test_speaker_vad.py
python tests/test_asr.py
python tests/test_pipeline.py
python tests/test_vision.py
# API 测试还需 pip install httpx
python tests/test_server.py
python tests/test_sense_asr.py
python tests/test_io_utils.py
python tests/test_audit_fixes.py
python tests/test_evaluate.py
```

这些仅是合成音频、模拟模型和规则测试，不能代替真实课堂、模型加载、浏览器及端到端验证。
