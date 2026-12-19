# -*- coding: utf-8 -*-
"""语音转写：faster-whisper small int8（GPU），内置 silero-vad。"""
import json
import os
import time

from pipeline.cuda_setup import setup as _cuda_setup

_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "models", "faster-whisper-small")


def transcribe(video_path, out_json=None, progress=None):
    """progress: 可选回调 progress(pct 0~1)，基于音频时间打点。"""
    _cuda_setup()
    from faster_whisper import WhisperModel

    t0 = time.time()
    model = WhisperModel(_MODEL_DIR, device="cuda", compute_type="int8_float16")
    print(f"[asr] 模型加载 {time.time()-t0:.1f}s (GPU int8)")

    segments, info = model.transcribe(
        video_path, language="zh", beam_size=5,
        vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=False,
    )
    total = max(info.duration, 1e-6)
    rows = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            rows.append([round(seg.start, 2), round(seg.end, 2), text])
        if progress:
            progress(min(seg.end / total, 1.0))
    print(f"[asr] 完成 {len(rows)} 段, 耗时 {time.time()-t0:.1f}s")
    return rows


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    video, out = sys.argv[1], sys.argv[2]
    segs = transcribe(video)
    import json
    json.dump(segs, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"segments: {len(segs)}")
