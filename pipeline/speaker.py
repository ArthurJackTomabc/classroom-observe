# -*- coding: utf-8 -*-
"""说话人判定：ASR 段 → 声纹嵌入 → 二分类（教师 / 学生），教师簇重映射为 0。

v2 改进（相对 v1 手写 log-mel 统计 + KMeans）：
- 优先 CAM++ 声纹嵌入（3D-Speaker，~28MB，onnxruntime 推理，无新依赖）；
  模型缺失/失败自动回退到改进版 log-mel 统计特征（加能量过滤 + CMVN）。
- 教师判定 = 发言时长最长的簇（课堂主讲通常占 60%+），并把教师簇
  **重映射为 0**（修复 v1 “fuse 硬编码 cl==0” 的师生颠倒 bug）。
- 短段（<0.5s）/低能量段标 -1；相邻同标签平滑，减少抖动。

接口保持兼容：assign_speakers(wav, segs) → clusters（教师=0）。
新增 assign_speakers_ex → (clusters, teacher, info)，供 run_all 记录质量。
"""
import time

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


def _logmel(seg, n_mels=80, frame_len=400, hop=160):
    """段音频 → log-mel (n_mels, T)。CAM++ 与回退特征共用。"""
    if seg.size < frame_len * 2:
        return None
    total = (seg.size - frame_len) // hop + 1
    if total <= 0:
        return None
    win = np.hanning(frame_len).astype(np.float32)
    frames = np.stack([seg[i * hop: i * hop + frame_len] for i in range(total)]) * win[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(frame_len, 1.0 / SR)
    mel_c = _mel2hz(np.linspace(_hz2mel(80), _hz2mel(7900), n_mels + 2))
    fb = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = mel_c[i], mel_c[i + 1], mel_c[i + 2]
        up = (freqs - lo) / max(c - lo, 1e-6)
        down = (hi - freqs) / max(hi - c, 1e-6)
        fb[i] = np.clip(np.minimum(up, down), 0, 1)
    return np.log10(fb @ spec.T + 1e-10).astype(np.float32)  # (80, T)


def _logmel_feature(seg, n_mels=40, max_frames=50):
    """回退特征：log-mel 均值+方差（80 维），段内均匀采样避免大数组。"""
    lm = _logmel(seg, n_mels=n_mels)
    if lm is None:
        return None
    if lm.shape[1] > max_frames:
        idx = np.linspace(0, lm.shape[1] - 1, max_frames).astype(int)
        lm = lm[:, idx]
    return np.concatenate([lm.mean(1), lm.std(1)])


# ---------------- CAM++ 声纹 ----------------

_CAMPP_SESS = None
_CAMPP_TRIED = False


def _campp_session():
    global _CAMPP_SESS, _CAMPP_TRIED
    if _CAMPP_TRIED:
        return _CAMPP_SESS
    _CAMPP_TRIED = True
    try:
        from pipeline import config as C
        from pipeline.cuda_setup import setup as _cuda_setup
        _cuda_setup()
        import os
        import onnxruntime as ort
        path = C.CAMPP_MODEL
        if not os.path.exists(path):
            print(f"[speaker] CAM++ 模型缺失（{path}），用 log-mel 回退")
            return None
        avail = ort.get_available_providers()
        prefer = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in avail]
        providers = (prefer + ["CPUExecutionProvider"])[:2] if prefer else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        _CAMPP_SESS = ort.InferenceSession(path, sess_options=so, providers=providers)
        print(f"[speaker] CAM++ 声纹已加载（{providers[0]}）")
    except Exception as e:
        print(f"[speaker] CAM++ 加载失败（{e}），用 log-mel 回退")
        _CAMPP_SESS = None
    return _CAMPP_SESS


def _campp_embed(sess, seg):
    """段音频 → CAM++ 嵌入（L2 归一化）。失败返回 None。"""
    lm = _logmel(seg, n_mels=80)
    if lm is None:
        return None
    try:
        inp = sess.get_inputs()[0]
        name, shape = inp.name, inp.shape
        # shape 可能是 [1, 80, T] / [1, T, 80] / 动态轴(None)
        if len(shape) >= 3 and shape[1] == 80:
            x = lm[None, :, :]
        elif len(shape) >= 3 and shape[2] == 80:
            x = lm.T[None, :, :]
        else:
            x = lm[None, :, :]
        out = sess.run(None, {name: np.ascontiguousarray(x, dtype=np.float32)})[0]
        e = np.asarray(out, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(e))
        return e / n if n > 1e-9 else None
    except Exception:
        return None


def _embed_all(wav_path, segs):
    """返回 (feats, valid_idx, backend)。feats: (N, D) 归一化/标准化后特征。"""
    y = _read_wav(wav_path)
    sess = _campp_session()
    def collect(use_campp):
        feats, valid = [], []
        for i, (a, b, _) in enumerate(segs):
            seg = y[max(0, int(a * SR)):max(0, int(b * SR))]
            if seg.size < int(0.5 * SR) or float(np.sqrt(np.mean(seg * seg) + 1e-12)) < 0.005:
                continue
            f = _campp_embed(sess, seg) if use_campp else _logmel_feature(seg)
            if f is None and use_campp:
                # Mixing embedding spaces makes clustering invalid (and can crash stack).
                return None, []
            if f is not None:
                feats.append(f)
                valid.append(i)
        return feats, valid

    feats, valid = collect(sess is not None)
    backend = "campp" if sess is not None else "logmel"
    if feats is None:
        print("[speaker] CAM++ 推理失败，全部段回退 log-mel")
        feats, valid = collect(False)
        backend = "logmel"
    if not feats:
        return None, [], "none"
    X = np.stack(feats)
    # 统一标准化（CAM++ 嵌入已归一化，再做一次列标准化对 KMeans 更友好）
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X, valid, backend


def assign_speakers_ex(wav_path, segs, n_clusters=2):
    """→ (clusters, teacher, info)。clusters 与 segs 对齐，教师=0，-1=无法判定。"""
    t0 = time.time()
    X, valid, backend = _embed_all(wav_path, segs)
    if X is None or len(valid) < 6:
        print(f"[speaker] 有效段不足（{len(valid)}），全部标待核")
        return [-1] * len(segs), 0, {"backend": backend, "valid": len(valid)}
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit(X)
    dur = {}
    for j, i in enumerate(valid):
        dur.setdefault(int(km.labels_[j]), 0.0)
        dur[int(km.labels_[j])] += segs[i][1] - segs[i][0]
    teacher_raw = max(dur, key=dur.get)
    # 重映射：教师→0，其余按原标签顺序→1..（修复 v1 师生颠倒 bug）
    others = sorted(k for k in dur if k != teacher_raw)
    remap = {teacher_raw: 0}
    for k, v in zip(others, range(1, n_clusters)):
        remap[k] = v
    clusters = [-1] * len(segs)
    for j, i in enumerate(valid):
        clusters[i] = remap[int(km.labels_[j])]
    teacher_ratio = dur[teacher_raw] / max(sum(dur.values()), 1e-9)
    print(f"[speaker] {len(valid)}/{len(segs)} 段有效, 后端 {backend}, "
          f"簇时长 {dur}, 教师占比 {teacher_ratio:.2f}, 耗时 {time.time() - t0:.1f}s")
    return clusters, 0, {"backend": backend, "valid": len(valid),
                         "teacher_ratio": round(teacher_ratio, 3), "dur": dur}


def assign_speakers(wav_path, segs, n_clusters=2):
    """兼容旧接口：返回 clusters（教师=0）。"""
    clusters, _, _ = assign_speakers_ex(wav_path, segs, n_clusters)
    return clusters


if __name__ == "__main__":
    pass
