# -*- coding: utf-8 -*-
"""第二转写引擎：sherpa-onnx Paraformer-zh small（int8，CPU，~75MB）。

两件事：
1. transcribe_segments：对 whisper 每段独立转写 → 逐段交叉验证（双重验证）。
2. recover_gaps（新增）：用能量 VAD 找 whisper 漏掉的有声段并补转写，
   真正解决“whisper 偶发漏段”问题（v1 的 dual 只复述 whisper 切段，补不了漏）。

注意：Paraformer-zh 只适合中文；英语课补段会返回空/乱码，调用方按 lang 跳过。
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
        if w.getframerate() != 16000 or w.getnchannels() != 1:
            raise ValueError(
                f"需 16k mono wav，实际 {w.getframerate()}Hz/{w.getnchannels()}声道")
        import numpy as np
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def _decode_ranges(rec, y, ranges):
    """ranges: [(a, b), ...] → [{a, b, text}]（批量 decode）。"""
    streams = []
    for i, (a, b) in enumerate(ranges):
        i0, i1 = max(int((a - 0.12) * 16000), 0), min(int((b + 0.12) * 16000), len(y))
        if i1 - i0 < 1600:
            continue
        s = rec.create_stream()
        s.accept_waveform(16000, y[i0:i1])
        streams.append((a, b, s))
    for _, _, s in streams:
        rec.decode_streams([s])
    return [{"a": a, "b": b, "text": s.result.text.strip()} for a, b, s in streams]


def transcribe_segments(wav_path, segs, out_json, progress=None):
    """对 whisper 每段 [a,b) 独立转写 → [{a,b,text}]，带缓存。"""
    if os.path.exists(out_json):
        try:
            with open(out_json, encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, list):
                return cached
            print("[dual-asr] 缓存格式异常，重新计算")
        except Exception as e:
            print(f"[dual-asr] 缓存损坏（{e}），重新计算")
    rec = _recognizer()
    y = _read_wav(wav_path)
    out = []
    t0 = time.time()
    streams = []
    for i, (a, b, _t) in enumerate(segs):
        i0, i1 = max(int((a - 0.12) * 16000), 0), min(int((b + 0.12) * 16000), len(y))
        if i1 - i0 < 1600:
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
    out.sort(key=lambda d: d["a"])
    from pipeline.io_utils import atomic_write_json
    atomic_write_json(out_json, out)
    print(f"[dual-asr] Paraformer 完成 {len(out)} 段, 耗时 {time.time() - t0:.0f}s")
    return out


def recover_gaps(wav_path, segs, lang="zh", min_gap=1.2):
    """VAD 找漏段 → Paraformer 补转写 → 返回新增 [[a, b, text], ...]（已按时间排序）。

    英语课直接返回 []（Paraformer-zh 不适用；英语漏段靠 whisper 自身 VAD）。
    """
    if lang != "zh":
        return []
    try:
        from pipeline.vad import uncovered_speech
        gaps = uncovered_speech(wav_path, segs, min_gap=min_gap)
    except Exception as e:
        print(f"[dual-asr] VAD 补段跳过: {e}")
        return []
    if not gaps:
        return []
    print(f"[dual-asr] VAD 发现 {len(gaps)} 段漏转写，开始补转写")
    try:
        rec = _recognizer()
        y = _read_wav(wav_path)
        got = _decode_ranges(rec, y, gaps)
    except Exception as e:
        print(f"[dual-asr] 补段转写失败: {e}")
        return []
    rows = [[d["a"], d["b"], d["text"]] for d in got if d["text"]]
    print(f"[dual-asr] 补回 {len(rows)} 段")
    return rows
