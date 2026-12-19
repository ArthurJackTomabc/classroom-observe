# -*- coding: utf-8 -*-
"""语音转写：faster-whisper（默认 medium，可换 large-v3-turbo）。

相对 v1 的改进：
- 语言自动检测（language=None），不再写死中文；返回 (rows, lang)。
  旧调用方只取 rows 仍兼容（transcribe 返回 rows 时附带 lang 属性见下）。
- 课堂热词 initial_prompt（中英双语），显著改善数学术语/专有名词识别。
- 模型/设备/精度全部走 pipeline.config（环境变量可调），缺模型时给清晰报错。
- VAD 参数放宽（min_silence 400ms），减少短停顿切断句子。
"""
import os
import time

from pipeline.cuda_setup import setup as _cuda_setup
from pipeline import config as C

# 课堂热词：initial_prompt 会引导解码偏向这些词（whisper 原生机制）
ZH_PROMPT = (
    "这是一节数学课堂。关键词：幂函数，单调性，奇偶性，定义域，值域，"
    "解析式，函数图象，指数，对数，三角函数，导数，数列，概率，"
    "请同学们，举手，讨论一下，练习题，作业本。"
)
EN_PROMPT = (
    "This is an English-taught math class. Key terms: quadratic function, "
    "parabola, vertex, axis of symmetry, coefficient, exponent, logarithm, "
    "please look at the graph, discuss with your partner, well done."
)


def _load_model():
    _cuda_setup()
    from faster_whisper import WhisperModel
    path = C.whisper_model_path()
    device, compute = C.WHISPER_DEVICE, C.WHISPER_COMPUTE
    t0 = time.time()
    try:
        model = WhisperModel(path, device=device, compute_type=compute)
    except Exception as e:
        if device == "cuda":
            print(f"[asr] GPU 加载失败（{e}），回退 CPU int8")
            model = WhisperModel(path, device="cpu", compute_type="int8")
            device = "cpu"
        else:
            raise
    print(f"[asr] 模型 {path} 加载 {time.time()-t0:.1f}s ({device})")
    return model


class Transcript(list):
    """List-compatible transcript carrying detected language."""
    pass


def transcribe(video_path, out_json=None, progress=None, language=None):
    """→ rows [[start, end, text], ...]；rows.lang 为检测到的语言（zh/en）。

    language: None=自动检测（推荐）；显式传 'zh'/'en' 可强制。
    """
    t0 = time.time()
    model = _load_model()
    prompt = EN_PROMPT if language == "en" else ZH_PROMPT if language == "zh" else None
    kwargs = dict(
        beam_size=C.WHISPER_BEAM,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=400),
        condition_on_previous_text=False,
        initial_prompt=prompt,
    )
    if language in ("zh", "en"):
        kwargs["language"] = language
    segments, info = model.transcribe(video_path, **kwargs)
    detected = getattr(info, "language", None) or "zh"
    lang = "en" if detected.startswith("en") else "zh"
    total = max(info.duration, 1e-6)
    rows = Transcript()
    for seg in segments:
        text = seg.text.strip()
        if text:
            rows.append([round(seg.start, 2), round(seg.end, 2), text])
        if progress:
            progress(min(seg.end / total, 1.0))
    # 兼容旧接口：list 子类携带 lang，旧代码按 list 用不受影响
    rows.lang = lang  # type: ignore[attr-defined]
    print(f"[asr] 完成 {len(rows)} 段, 语言 {lang}, 耗时 {time.time()-t0:.1f}s")
    return rows


if __name__ == "__main__":
    import sys, json
    sys.stdout.reconfigure(encoding="utf-8")
    video, out = sys.argv[1], sys.argv[2]
    segs = transcribe(video)
    json.dump(segs, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"segments: {len(segs)}, lang={getattr(segs, 'lang', '?')}")
