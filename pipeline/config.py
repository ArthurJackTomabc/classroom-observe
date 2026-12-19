# -*- coding: utf-8 -*-
"""集中配置：全部可用环境变量覆盖（方便按学校机型/课型调参）。

环境变量（默认值）：
  CLASSROOM_WHISPER_MODEL   faster-whisper 模型名或本地目录（默认 medium）
  CLASSROOM_WHISPER_DEVICE  cuda / cpu（默认 cuda，失败自动回退 cpu）
  CLASSROOM_WHISPER_COMPUTE int8_float16 / float16 / int8（默认 int8_float16）
  CLASSROOM_YOLO_MODEL      yolo11n-pose / yolo11s-pose（默认 yolo11n-pose）
  CLASSROOM_YOLO_IMGSZ      画面推理边长（默认 960，远景课堂建议 1280）
  CLASSROOM_YOLO_CONF       检测置信度（默认 0.25）
  CLASSROOM_FRAME_FPS       抽帧帧率（默认 1）
  CLASSROOM_ENHANCE         1=抽轨时开轻量降噪+高通（默认 0）
  CLASSROOM_CACHE_VERSION   缓存版本号，改模型/参数后自动失效（默认 2）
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
WHISPER_MODEL = _env("CLASSROOM_WHISPER_MODEL", "medium")
WHISPER_DEVICE = _env("CLASSROOM_WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE = _env("CLASSROOM_WHISPER_COMPUTE", "int8_float16")
WHISPER_BEAM = _env_int("CLASSROOM_WHISPER_BEAM", 5)

# ---- 画面 ----
YOLO_MODEL = _env("CLASSROOM_YOLO_MODEL", "yolo11n-pose")
YOLO_IMGSZ = _env_int("CLASSROOM_YOLO_IMGSZ", 960)
YOLO_CONF = _env_float("CLASSROOM_YOLO_CONF", 0.25)
FRAME_FPS = _env_int("CLASSROOM_FRAME_FPS", 1)

# ---- 音频增强 / 缓存 ----
ENHANCE = _env("CLASSROOM_ENHANCE", "0") == "1"
CACHE_VERSION = _env("CLASSROOM_CACHE_VERSION", "2")

# ---- 说话人 ----
# CAM++ 声纹模型文件名（放在 models/ 下，见 README 下载命令）；缺失则自动回退 log-mel
CAMPP_MODEL = _env(
    "CLASSROOM_CAMPP_MODEL",
    os.path.join(MODELS, "3dspeaker_speech_campplus_sv_zh_en_16k_common.onnx"),
)


def whisper_model_path():
    """解析 whisper 模型：本地目录优先，否则返回模型名（faster-whisper 自动从 HF 下载）。

    兼容老部署：models/faster-whisper-small 存在时直接用它（避免重复下载）。
    """
    local = os.path.join(MODELS, f"faster-whisper-{WHISPER_MODEL}")
    if os.path.isfile(os.path.join(local, "model.bin")):
        return local
    # Only use an existing small model as the default, never override an explicit choice.
    local_small = os.path.join(MODELS, "faster-whisper-small")
    if "CLASSROOM_WHISPER_MODEL" not in os.environ and os.path.isfile(os.path.join(local_small, "model.bin")):
        return local_small
    return WHISPER_MODEL


def yolo_onnx_path():
    """返回 YOLO pose onnx 路径（n/s 均可，缺失时由 vision.ensure_onnx 导出/报错）。"""
    return os.path.join(MODELS, "weights", f"{YOLO_MODEL}.onnx")


def yolo_pt_path():
    return os.path.join(MODELS, "weights", f"{YOLO_MODEL}.pt")
