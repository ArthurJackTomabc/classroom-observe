# -*- coding: utf-8 -*-
"""说话人判定：ASR 段 → 统计声纹特征 → 聚类，找教师主讲簇。

v1 用 numpy 手写 log-mel 统计特征 + KMeans（零额外模型依赖，约几十 KB）；
后续可换 sherpa-onnx CAM++ 提升精度（本模块接口保持不变）。
"""
import numpy as np

SR = 16000


def _hz2mel(f):
    return 2595 * np.log10(1 + f / 700)


def _mel2hz(m):
    return 700 * (10 ** (m / 2595) - 1)


def _read_wav(path):
    import wave
    with wave.open(path, "rb") as w:
        assert w.getframerate() == SR, f"需要 16kHz, 实际 {w.getframerate()}"
        n_ch = w.getnchannels()
        y = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if n_ch > 1:
        y = y.reshape(-1, n_ch).mean(axis=1)
    return y.astype(np.float32) / 32768.0


def _logmel_feature(seg, n_mels=40, frame_len=400, hop=160, max_frames=50):
    """段级 log-mel 统计特征：各 mel 带能量的均值+方差拼接（80 维）。

    段内均匀采样至多 max_frames 帧计算，避免大数组的重叠视图问题。
    """
    if seg.size < frame_len * 3:
        return None
    total = (seg.size - frame_len) // hop
    if total <= 0:
        return None
    if total > max_frames:
        starts = np.linspace(0, total - 1, max_frames).astype(np.int64)
    else:
        starts = np.arange(total)
    win = np.hanning(frame_len).astype(np.float32)
    frames = np.stack([
        seg[int(i) * hop: int(i) * hop + frame_len] for i in starts
    ]) * win[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2          # (m, 201)
    freqs = np.fft.rfftfreq(frame_len, 1.0 / SR)             # 0..8000 Hz
    mel_c = _mel2hz(np.linspace(_hz2mel(80), _hz2mel(7900), n_mels + 2))
    fb = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = mel_c[i], mel_c[i + 1], mel_c[i + 2]
        up = (freqs - lo) / max(c - lo, 1e-6)
        down = (hi - freqs) / max(hi - c, 1e-6)
        fb[i] = np.clip(np.minimum(up, down), 0, 1)
    logmel = np.log10(fb @ spec.T + 1e-10)                   # (n_mels, m)
    return np.concatenate([logmel.mean(1), logmel.std(1)])


def assign_speakers(wav_path, segs, n_clusters=2):
    """对每段 ASR 结果判定说话人簇。

    返回与 segs 对齐的簇号列表（-1 表示过短无法判定）。
    教师簇 = 总发言时长最长的簇（课堂里通常 70%+）。
    """
    import time
    t0 = time.time()
    y = _read_wav(wav_path)
    feats, valid = [], []
    for i, (a, b, _) in enumerate(segs):
        f = _logmel_feature(y[int(a * SR):int(b * SR)])
        if f is not None:
            feats.append(f)
            valid.append(i)
    if len(feats) < 6:
        return [-1] * len(segs)

    X = np.stack(feats)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit(X)

    dur = {}
    for j, i in enumerate(valid):
        dur.setdefault(int(km.labels_[j]), 0.0)
        dur[int(km.labels_[j])] += segs[i][1] - segs[i][0]
    teacher = max(dur, key=dur.get)
    clusters = [-1] * len(segs)
    for j, i in enumerate(valid):
        clusters[i] = int(km.labels_[j])
    print(f"[speaker] {len(valid)}/{len(segs)} 段有效, 簇时长 {dur}, 教师簇={teacher}, "
          f"耗时 {time.time() - t0:.1f}s")
    return clusters


if __name__ == "__main__":
    pass
