# -*- coding: utf-8 -*-
"""轻量能量 VAD（无额外模型依赖）：找“有声但 whisper 没覆盖”的时间段。

用途：补回 whisper 漏段（dual_asr.recover_gaps 调用）。纯 numpy 实现，
对 16k mono wav 做 20ms 窗 + 10ms 步进的短时能量 + 自适应阈值，
合并短静音、过滤短噪声段，返回 [(start, end), ...] 有声区间。
"""
import numpy as np

SR = 16000


def read_wav(path):
    import wave
    with wave.open(path, "rb") as w:
        if w.getframerate() != SR:
            raise ValueError(f"需要 16kHz, 实际 {w.getframerate()}")
        n_ch = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width == 2:
        y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 1:
        y = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    elif width == 4:
        y = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"不支持的 wav 采样位宽: {width * 8}bit")
    if n_ch > 1:
        y = y[:len(y) // n_ch * n_ch].reshape(-1, n_ch).mean(axis=1)
    return y.astype(np.float32)


def vad_regions(y, win_ms=20, hop_ms=10, thresh_ratio=0.25,
                min_speech=0.5, merge_gap=0.4, max_silence=0.6):
    """y: 16k float32 音频 → 有声区间列表 [(a, b), ...]（秒）。

    thresh_ratio: 相对全段 90 分位能量的阈值系数（课堂噪声大时可调高）。
    """
    if y.size < SR // 2:
        return []
    win = max(1, int(win_ms * SR / 1000))
    hop = max(1, int(hop_ms * SR / 1000))
    n_frames = max(1, (y.size - win) // hop + 1)
    # 短时能量（RMS），用滑动窗口避免大数组
    energy = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = y[i * hop: i * hop + win]
        energy[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    # 自适应阈值：90 分位能量 * 系数，且不低于绝对下限（防全静音误检）
    ref = float(np.percentile(energy, 90)) if energy.size else 0.0
    thr = max(ref * thresh_ratio, 1e-4)
    active = energy > thr
    # 逐帧 → 区间
    regions = []
    start = None
    for i, a in enumerate(active):
        t = i * hop / SR
        if a and start is None:
            start = t
        elif not a and start is not None:
            regions.append([start, t])
            start = None
    if start is not None:
        regions.append([start, y.size / SR])
    # 合并短静音间隔
    merged = []
    for r in regions:
        if merged and r[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    # 过滤短段 + 过长静音切分（max_silence 内的静音已合并，这里只过滤短段）
    out = [(round(a, 2), round(b, 2)) for a, b in merged if b - a >= min_speech]
    return out


def uncovered_speech(wav_path, segs, min_gap=1.2, pad=0.15):
    """返回 VAD 有声但未被 segs 覆盖的区间（供补转写）。

    segs: [(a, b, text), ...] whisper 段。min_gap: 覆盖缺口至少这么长才补。
    """
    y = read_wav(wav_path)
    regions = vad_regions(y)
    if not regions:
        return []
    # Exact interval subtraction avoids losing short gaps at integer-second boundaries.
    dur = y.size / SR
    covered = sorted((max(0.0, float(a)), min(dur, float(b)))
                     for a, b, *_ in segs if b > a)
    gaps = []
    for start, end in regions:
        cursor = start
        for a, b in covered:
            if b <= cursor:
                continue
            if a >= end:
                break
            if a - cursor >= min_gap:
                gaps.append((max(start, cursor - pad), min(end, a + pad)))
            cursor = max(cursor, b)
            if cursor >= end:
                break
        if end - cursor >= min_gap:
            gaps.append((max(start, cursor - pad), min(end, dur, end + pad)))
    return [(round(a, 2), round(b, 2)) for a, b in gaps]



if __name__ == "__main__":
    import sys
    print(vad_regions(read_wav(sys.argv[1]))[:20])
