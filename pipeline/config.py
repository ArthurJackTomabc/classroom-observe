# -*- coding: utf-8 -*-
"""集中配置：全部可用环境变量覆盖（方便按学校机型/课型调参）。

环境变量（默认值）：
  CLASSROOM_ZH_ASR          中文主引擎 sensevoice / whisper（默认 sensevoice，失败自动回退 whisper）
  CLASSROOM_SENSEVOICE_DIR  SenseVoiceSmall 模型目录（默认 models/sherpa-onnx-sense-voice-...-int8-2024-07-17）
  CLASSROOM_SENSEVOICE_DOWNLOAD 1=模型缺失时自动下载约163MB（默认 1，离线部署设 0 并预置模型）
  CLASSROOM_WHISPER_MODEL   faster-whisper 模型名或本地目录（默认 medium）
  CLASSROOM_WHISPER_DEVICE  cuda / cpu（默认 cuda，失败自动回退 cpu）
  CLASSROOM_WHISPER_COMPUTE int8_float16 / float16 / int8（默认 int8_float16）
  CLASSROOM_YOLO_MODEL      yolo11s-pose / yolo11n-pose（默认 yolo11s-pose，约20MB；文件缺失且有 n 模型时自动回退 n）
  CLASSROOM_YOLO_IMGSZ      画面推理边长（默认 960，远景课堂建议 1280）
  CLASSROOM_YOLO_CONF       检测置信度（默认 0.25，远景课堂漏检多时可再降）
  CLASSROOM_FRAME_FPS       抽帧帧率（默认 1）
  CLASSROOM_ENHANCE         1=抽轨时开轻量降噪+高通（默认 0）
  CLASSROOM_CACHE_VERSION   缓存版本号，改模型/参数后自动失效（默认 4）
  CLASSROOM_TEACHER_ZONE    讲台/教师区 y 边界（画面高度比例，默认自动估计）
  CLASSROOM_LLM_BASE_URL/MODEL/API_KEY  可选语义模型（OpenAI 兼容）抽取活动指令，默认关闭
  CLASSROOM_SMALL_MODELS    1G 内小模型组合默认 1（免 Ollama：bge ONNX 语义匹配+字符分类器三路投票），模型不可用自动回退纯规则
  CLASSROOM_SMALL_BACKEND   local（默认）/ ollama（语义与分类走本地 Ollama bge+Qwen3-0.6B）
  CLASSROOM_SMALL_DOWNLOAD  1=bge 模型缺失时自动下载约24MB（默认 1）
  CLASSROOM_OLLAMA_URL      Ollama 地址（默认 http://127.0.0.1:11434，仅 ollama 后端）
  CLASSROOM_SMALL_EMBED_MODEL / CLASSROOM_SMALL_CHAT_MODEL  Ollama 后端模型名覆盖
"""
import os

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = os.path.join(_ROOT, "models")


def _env(name, default):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def _env_int(name, default):
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name, default):
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


# ---- ASR ----
# 中文主引擎：sensevoice（阿里 SenseVoiceSmall，中文 CER 远低于 Whisper）；
# 英文课与回退仍用 faster-whisper。设 CLASSROOM_ZH_ASR=whisper 可切回旧行为。
ZH_ASR = _env("CLASSROOM_ZH_ASR", "sensevoice").lower()
SENSEVOICE_DIR = _env(
    "CLASSROOM_SENSEVOICE_DIR",
    os.path.join(MODELS, "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"),
)
SENSEVOICE_DOWNLOAD = _env("CLASSROOM_SENSEVOICE_DOWNLOAD", "1") == "1"
SENSEVOICE_THREADS = _env_int("CLASSROOM_SENSEVOICE_THREADS", 4)
WHISPER_MODEL = _env("CLASSROOM_WHISPER_MODEL", "medium")
WHISPER_DEVICE = _env("CLASSROOM_WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE = _env("CLASSROOM_WHISPER_COMPUTE", "int8_float16")
WHISPER_BEAM = _env_int("CLASSROOM_WHISPER_BEAM", 5)

# ---- 画面 ----
YOLO_MODEL = _env("CLASSROOM_YOLO_MODEL", "yolo11s-pose")
YOLO_IMGSZ = _env_int("CLASSROOM_YOLO_IMGSZ", 960)
YOLO_CONF = _env_float("CLASSROOM_YOLO_CONF", 0.25)
FRAME_FPS = _env_int("CLASSROOM_FRAME_FPS", 1)
# 讲台区 y 边界（画面高度比例）；<0 表示由 vision 按帧自动估计，0.3 表示上 30% 为讲台区
TEACHER_ZONE_Y = _env_float("CLASSROOM_TEACHER_ZONE", -1.0)

# ---- 音频增强 / 缓存 ----
ENHANCE = _env("CLASSROOM_ENHANCE", "0") == "1"
CACHE_VERSION = _env("CLASSROOM_CACHE_VERSION", "4")

# ---- 说话人 ----
# CAM++ 声纹模型文件名（放在 models/ 下，见 README 下载命令）；缺失则自动回退 log-mel
CAMPP_MODEL = _env(
    "CLASSROOM_CAMPP_MODEL",
    os.path.join(MODELS, "3dspeaker_speech_campplus_sv_zh_en_16k_common.onnx"),
)


def whisper_model_path():
    """解析 whisper 模型：显式路径/模型名 > 本地同名目录 > 本地 turbo-int8 > 本地 small > 默认名。

    自动挑选时优先转写能力更强的本地 turbo-int8（≤1GB），再退回 small，
    避免“默认 medium 触发大模型联网下载”。显式指定（环境变量）永远优先。
    """
    explicit = os.environ.get("CLASSROOM_WHISPER_MODEL") not in (None, "")
    if explicit:
        if os.path.isfile(os.path.join(WHISPER_MODEL, "model.bin")):
            return WHISPER_MODEL
        local = os.path.join(MODELS, f"faster-whisper-{WHISPER_MODEL}")
        if os.path.isfile(os.path.join(local, "model.bin")):
            return local
        return WHISPER_MODEL
    local = os.path.join(MODELS, f"faster-whisper-{WHISPER_MODEL}")
    if os.path.isfile(os.path.join(local, "model.bin")):
        return local
    for cand in ("faster-whisper-turbo-int8", "faster-whisper-small"):
        p = os.path.join(MODELS, cand)
        if os.path.isfile(os.path.join(p, "model.bin")):
            return p
    return WHISPER_MODEL


def yolo_onnx_path():
    """返回 YOLO pose onnx 路径（n/s 均可，缺失时由 vision.ensure_onnx 导出/报错）。"""
    return os.path.join(MODELS, "weights", f"{YOLO_MODEL}.onnx")


def yolo_pt_path():
    return os.path.join(MODELS, "weights", f"{YOLO_MODEL}.pt")

# ---- 配置校验：非法值在此 clamp 并警告，不在深处以难懂方式爆炸 ----
def _clamp(name, value, lo, hi):
    clamped = max(lo, min(hi, value))
    if clamped != value:
        print(f"[config] {name}={value} 超出 [{lo},{hi}]，已调整为 {clamped}")
    return clamped


FRAME_FPS = _clamp("CLASSROOM_FRAME_FPS", FRAME_FPS, 1, 10)
YOLO_IMGSZ = _clamp("CLASSROOM_YOLO_IMGSZ", YOLO_IMGSZ, 320, 1920)
YOLO_CONF = _clamp("CLASSROOM_YOLO_CONF", YOLO_CONF, 0.05, 0.95)
WHISPER_BEAM = _clamp("CLASSROOM_WHISPER_BEAM", WHISPER_BEAM, 1, 10)
SENSEVOICE_THREADS = _clamp("CLASSROOM_SENSEVOICE_THREADS", SENSEVOICE_THREADS, 1, 16)
if TEACHER_ZONE_Y > 1:
    print(f"[config] CLASSROOM_TEACHER_ZONE={TEACHER_ZONE_Y} >1，已调整为 1")
    TEACHER_ZONE_Y = 1.0
if ZH_ASR not in ("sensevoice", "whisper"):
    print(f"[config] CLASSROOM_ZH_ASR={ZH_ASR!r} 不认识（应为 sensevoice/whisper），"
          "按 sensevoice 处理")
    ZH_ASR = "sensevoice"
