# -*- coding: utf-8 -*-
"""第二转写引擎：sherpa-onnx Paraformer-zh small（int8，CPU，~75MB）。

对 whisper 每段时间窗独立转写 → 逐段交叉验证（双重验证）。
"""
import json
import os
import time

_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "models", "sherpa-onnx-paraformer-zh-small-2024-03-09")


def _recognizer():
    import sherpa_onnx
    return sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=os.path.join(_MODEL_DIR, "model.int8.onnx"),
        tokens=os.path.join(_MODEL_DIR, "tokens.txt"),
        num_threads=4,
        sample_rate=16000,
        feature_dim=80,
    )


def _read_wav(path):
    import wave
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1, "需 16k mono wav"
        import numpy as np
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_segments(wav_path, segs, out_json, progress=None):
    """对 whisper 每段 [a,b) 独立转写 → [{a,b,text}]，带缓存。"""
    if os.path.exists(out_json):
        with open(out_json, encoding="utf-8") as f:
            return json.load(f)
    rec = _recognizer()
    y = _read_wav(wav_path)
    out = []
    t0 = time.time()
    streams = []
    for i, (a, b, _t) in enumerate(segs):
        i0, i1 = max(int((a - 0.25) * 16000), 0), min(int((b + 0.25) * 16000), len(y))
        if i1 - i0 < 1600:                      # <0.1s 跳过
            out.append({"a": a, "b": b, "text": ""})
            continue
        s = rec.create_stream()
        s.accept_waveform(16000, y[i0:i1])
        streams.append((i, a, b, s))
        if progress and i % 20 == 0:
            progress(i / len(segs))
    for s in streams:
        rec.decode_streams([s[3]])
    for i, a, b, s in streams:
        out.append({"a": a, "b": b, "text": s.result.text.strip()})
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"[dual-asr] Paraformer 完成 {len(out)} 段, 耗时 {time.time() - t0:.0f}s")
    return out
