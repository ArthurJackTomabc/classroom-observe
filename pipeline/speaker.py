# -*- coding: utf-8 -*-
"""说话人判定：ASR 段 → 声纹嵌入 → 二分类（教师 / 学生），教师簇重映射为 0。

v3 改进（师生判定准确性，修复“教师独白被标成学生”的主因）：
- CAM++ 优先走 sherpa-onnx 官方 SpeakerEmbeddingExtractor（内置正确的
  kaldi fbank + CMN 预处理）；旧版手写 log-mel 直接喂 ONNX 与模型训练
  预处理不一致，嵌入质量差。官方接口缺失时回退裸 ONNX，再回退 log-mel。
- 聚类在 L2 归一化嵌入上直接 KMeans（近似余弦），不再做列标准化
  （列标准化会破坏声纹的余弦几何）。
- 置信度感知：到两簇中心距离差过小的段标 -1（待核），不硬塞进某一簇。
- 教师判定 = 发言时长最长的簇，教师簇重映射为 0；info 里带 backend /
  teacher_ratio / margin，供报告与融合层决定是否信任。

接口保持兼容：assign_speakers(wav, segs) → clusters（教师=0）。
assign_speakers_ex → (clusters, teacher, info)。info 另带
student_speakers：学生段的子聚类编号（与 segs 对齐，-1=未知/教师），
供活动识别区分“一名学生上台讲”与“多名学生讨论”；仅 CAM++ 后端
产出，log-mel 嵌入没有说话人区分度时全为 -1（中性，不误导打分）。
"""
import time

import numpy as np

SR = 16000


def _hz2mel(f):
    return 2595 * np.log10(1 + f / 700)


def _mel2hz(m):
    return 700 * (10 ** (m / 2595) - 1)


def _read_wav(path):
    from pipeline.vad import read_wav
    return read_wav(path)


def _logmel(seg, n_mels=80, frame_len=400, hop=160):
    """段音频 → log-mel (n_mels, T)。裸 ONNX 与回退特征共用。"""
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

_CAMPP_EX = None      # sherpa-onnx 官方 extractor（首选）
_CAMPP_SESS = None    # 裸 ONNX 会话（次选）
_CAMPP_TRIED = False
_CAMPP_LAST_FAIL = 0.0  # 初始化失败时刻；60 秒后允许重试（模型后补齐/瞬时故障）


def _campp_backend():
    """→ (extractor, session)：至少一个非 None；都失败返回 (None, None)。"""
    global _CAMPP_EX, _CAMPP_SESS, _CAMPP_TRIED, _CAMPP_LAST_FAIL
    if _CAMPP_EX is not None or _CAMPP_SESS is not None:
        return _CAMPP_EX, _CAMPP_SESS
    import os
    from pipeline import config as C
    path = C.CAMPP_MODEL
    if not os.path.exists(path):
        # 文件缺失不负缓存：模型后补齐时下个任务即可用上（stat 成本可忽略）
        if not _CAMPP_TRIED:
            print(f"[speaker] CAM++ 模型缺失（{path}），用 log-mel 回退")
        _CAMPP_TRIED = True
        return None, None
    if _CAMPP_TRIED and time.time() - _CAMPP_LAST_FAIL < 60:
        return None, None  # 初始化刚失败过，60 秒内不重复尝试
    _CAMPP_TRIED = True
    # 1) sherpa-onnx 官方接口：预处理与模型匹配，质量最好
    try:
        import sherpa_onnx
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=path, num_threads=4, provider="cpu")
        if cfg.validate():
            _CAMPP_EX = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            print(f"[speaker] CAM++ 声纹已加载（sherpa-onnx 官方接口, dim={_CAMPP_EX.dim}）")
            return _CAMPP_EX, None
    except Exception as e:
        print(f"[speaker] sherpa-onnx 声纹接口不可用（{e}），尝试裸 ONNX")
    # 2) 裸 ONNX（预处理不保证匹配，仅作兜底）
    try:
        from pipeline.cuda_setup import setup as _cuda_setup
        _cuda_setup()
        import onnxruntime as ort
        avail = ort.get_available_providers()
        prefer = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in avail]
        providers = (prefer + ["CPUExecutionProvider"])[:2] if prefer else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        _CAMPP_SESS = ort.InferenceSession(path, sess_options=so, providers=providers)
        print(f"[speaker] CAM++ 声纹已加载（裸 ONNX {providers[0]}，预处理未对齐，质量有限）")
    except Exception as e:
        print(f"[speaker] CAM++ 加载失败（{e}），用 log-mel 回退")
        _CAMPP_SESS = None
    if _CAMPP_EX is None and _CAMPP_SESS is None:
        _CAMPP_LAST_FAIL = time.time()
    return _CAMPP_EX, _CAMPP_SESS


def _campp_embed(backend, seg):
    """段音频 → CAM++ 嵌入（L2 归一化）。失败返回 None。"""
    ex, sess = backend
    try:
        if ex is not None:
            s = ex.create_stream()
            s.accept_waveform(SR, seg)
            s.input_finished()
            if not ex.is_ready(s):
                return None
            e = np.asarray(ex.compute(s), dtype=np.float32).reshape(-1)
        else:
            lm = _logmel(seg, n_mels=80)
            if lm is None:
                return None
            inp = sess.get_inputs()[0]
            name, shape = inp.name, inp.shape
            if len(shape) >= 3 and shape[2] == 80:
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
    ex, sess = _campp_backend()
    use_campp = ex is not None or sess is not None

    def collect(campp):
        feats, valid = [], []
        failed = 0
        for i, (a, b, _) in enumerate(segs):
            seg = y[max(0, int(a * SR)):max(0, int(b * SR))]
            if seg.size < int(0.5 * SR) or float(np.sqrt(np.mean(seg * seg) + 1e-12)) < 0.005:
                continue
            if campp and seg.size > 12 * SR:
                # 长段单嵌入易被段内轮替/噪声污染：两半分别嵌入取平均
                half = seg.size // 2
                e1 = _campp_embed((ex, sess), seg[:half])
                e2 = _campp_embed((ex, sess), seg[half:])
                if e1 is not None and e2 is not None:
                    f = e1 + e2
                    n = float(np.linalg.norm(f))
                    f = f / n if n > 1e-9 else None
                else:
                    f = e1 if e1 is not None else e2
            else:
                f = _campp_embed((ex, sess), seg) if campp else _logmel_feature(seg)
            if f is None and campp:
                # 单段嵌入失败只跳过该段（标待核）；失败过多才整批回退
                # log-mel（混用两种嵌入空间会让聚类无效）
                failed += 1
                continue
            if f is not None:
                feats.append(f)
                valid.append(i)
        return feats, valid, failed

    feats, valid, failed = collect(use_campp)
    backend = "campp" if use_campp else "logmel"
    if use_campp and failed > max(2, 0.1 * (len(valid) + failed)):
        print(f"[speaker] CAM++ 嵌入失败 {failed} 段（过多），全部段回退 log-mel")
        feats, valid, _ = collect(False)
        backend = "logmel"
    elif failed:
        print(f"[speaker] CAM++ 嵌入失败 {failed} 段，已跳过标待核")
    if not feats:
        return None, [], "none"
    X = np.stack(feats)
    if backend == "campp":
        # 声纹嵌入已 L2 归一化：保持余弦几何，不做列标准化
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    else:
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X, valid, backend


def _smooth_labels(segs, valid, labels, window=20.0):
    """时间平滑：教师在讲台上连续讲解，孤立的簇标签翻转多为嵌入噪声。

    对每个有效段，看前后 window 秒内相邻有效段的多数标签；
    若多数占比 ≥0.7 且与自身不同、且自身两侧近邻都是多数派，则翻转。
    """
    labels = list(labels)
    original = list(labels)
    pos = {i: j for j, i in enumerate(valid)}
    for j, i in enumerate(valid):
        a, b = segs[i][0], segs[i][1]
        left, right = [], []
        for k in range(j - 1, -1, -1):
            if a - segs[valid[k]][1] > window:
                break
            left.append(original[k])
        for k in range(j + 1, len(valid)):
            if segs[valid[k]][0] - b > window:
                break
            right.append(original[k])
        neigh = left + right
        if len(neigh) < 5 or not left or not right:
            continue
        from collections import Counter
        cnt = Counter(neigh)
        top, n_top = cnt.most_common(1)[0]
        # 两侧近邻都须以多数派为主：教师讲解中学生一句真实短回答
        # （一侧学生一侧教师）不被翻掉
        if (top != original[j] and n_top >= 5 and n_top / len(neigh) >= 0.8
                and left.count(top) > len(left) / 2
                and right.count(top) > len(right) / 2):
            labels[j] = top
    return labels


# 教师口吻线索（中英）：教师簇判定不能只看发言时长——讨论/汇报占比高的课
# 学生簇总时长可能反超教师，只看时长会把师生整体标反。
_TEACHER_CUES = ('同学们', '请大家', '请同学们', '我们来', '看黑板', '注意',
                 '讨论一下', '举手', '请坐', '接下来我们', '大家看',
                 'everyone', 'everybody', 'please look', "let's", 'sit down',
                 'pay attention', 'open your', 'raise your hand')


def _pick_teacher(segs, valid, labels, unsure, dur):
    """教师簇 = 发言时长最长者；时长接近（<1.5倍）时用教师口吻密度裁决。"""
    ranked = sorted(dur, key=dur.get, reverse=True)
    if len(ranked) < 2 or dur[ranked[0]] >= dur[ranked[1]] * 1.5:
        return ranked[0]
    cues = {k: 0 for k in ranked}
    for j, i in enumerate(valid):
        if unsure[j]:
            continue
        text = (segs[i][2] or '').lower()
        cues[int(labels[j])] = cues.get(int(labels[j]), 0) + sum(
            1 for c in _TEACHER_CUES if c in text)
    density = {k: cues.get(k, 0) / max(dur[k] / 60.0, 0.1) for k in ranked}
    best = max(ranked, key=lambda k: density[k])
    if cues.get(best, 0) >= 3 and density[best] >= density[ranked[0]] * 2:
        print(f"[speaker] 时长接近 {dur}，口吻线索 {cues} → 教师簇 {best}")
        return best
    return ranked[0]


def _student_subclusters(X, valid, labels, unsure, teacher_raw, segs, backend):
    """学生段声纹子聚类 → 与 segs 对齐的编号列表（-1=未知/教师/噪声）。

    阈值取保守侧（宁可把两名学生并成一个，也不要把同一名学生的
    不同段拆成多人——后者会把上台分享误报成小组讨论）。总时长太短
    的簇视为嵌入噪声，不计数。仅 CAM++ 嵌入有说话人区分度。
    """
    out = [-1] * len(segs)
    if backend != 'campp':
        return out
    pts = [j for j, i in enumerate(valid)
           if not unsure[j] and int(labels[j]) != teacher_raw
           and segs[i][1] - segs[i][0] >= 1.2]
    if len(pts) < 6:
        return out
    try:
        from sklearn.cluster import AgglomerativeClustering
        sub = AgglomerativeClustering(
            n_clusters=None, distance_threshold=0.8,
            metric='cosine', linkage='average').fit_predict(X[pts])
    except Exception as e:
        print(f"[speaker] 学生子聚类失败，跳过: {e}")
        return out
    dur = {}
    for j, k in zip(pts, sub):
        i = valid[j]
        dur[int(k)] = dur.get(int(k), 0.0) + (segs[i][1] - segs[i][0])
    keep = [k for k, d in sorted(dur.items(), key=lambda p: -p[1])
            if d >= 3.0][:12]
    remap = {k: n for n, k in enumerate(keep)}
    for j, k in zip(pts, sub):
        if int(k) in remap:
            out[valid[j]] = remap[int(k)]
    return out


def assign_speakers_ex(wav_path, segs, n_clusters=2):
    """→ (clusters, teacher, info)。clusters 与 segs 对齐，教师=0，-1=无法判定。"""
    t0 = time.time()
    X, valid, backend = _embed_all(wav_path, segs)
    if X is None or len(valid) < 6:
        print(f"[speaker] 有效段不足（{len(valid)}），全部标待核")
        return [-1] * len(segs), 0, {"backend": backend, "valid": len(valid)}
    n_clusters = max(2, min(n_clusters, len(valid)))
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit(X)
    labels = km.labels_
    # 置信度：到两簇中心的距离差相对“簇间距”的比例；
    # 边界附近（<12% 簇间距）的段标 -1 待核，远离边界的段保留判定。
    dists = km.transform(X)  # (N, k)
    own = dists[np.arange(len(valid)), labels]
    other = np.min(np.where(np.arange(n_clusters)[None, :] == labels[:, None],
                            np.inf, dists), axis=1)
    margin = other - own
    centers = km.cluster_centers_
    sep = float(np.linalg.norm(centers[0] - centers[1])) + 1e-9
    rel = margin / sep
    # 簇分离度弱（sep 小，近独白课被硬拆两簇）时提高待核门槛，
    # 宁可标待核也不把教师独白一半标成学生
    unsure_thr = 0.12 if sep >= 0.6 else 0.25
    unsure = rel < unsure_thr
    # 时间平滑（只对确定段）：孤立翻转回归邻域多数派
    labels = _smooth_labels(segs, valid, labels)
    dur = {}
    for j, i in enumerate(valid):
        if unsure[j]:
            continue
        dur.setdefault(int(labels[j]), 0.0)
        dur[int(labels[j])] += segs[i][1] - segs[i][0]
    if not dur:
        print("[speaker] 全部段置信度不足，标待核")
        return [-1] * len(segs), 0, {"backend": backend, "valid": len(valid)}
    teacher_raw = _pick_teacher(segs, valid, labels, unsure, dur)
    # 重映射：教师→0，其余按原标签顺序→1..
    others = sorted(k for k in range(n_clusters) if k != teacher_raw)
    remap = {teacher_raw: 0}
    for k, v in zip(others, range(1, n_clusters)):
        remap[k] = v
    clusters = [-1] * len(segs)
    for j, i in enumerate(valid):
        if not unsure[j]:
            clusters[i] = remap[int(labels[j])]
    # 超短段（<1.2s，如 "Excellent."/"好"）嵌入不可靠：
    # 跟随时间上更近的可靠邻段（间隔<1.5s）标签，减少孤立误判。
    # 注意 labels 与 valid 位置对齐（j/k），segs 用原始索引 i。
    for j, i in enumerate(valid):
        if unsure[j] or segs[i][1] - segs[i][0] >= 1.2:
            continue
        a, b = segs[i][0], segs[i][1]
        best = None
        for k in (j - 1, j + 1):
            if not (0 <= k < len(valid)) or unsure[k]:
                continue
            na, nb = segs[valid[k]][0], segs[valid[k]][1]
            gap = max(a - nb, na - b)
            if gap < 1.5 and nb - na >= 1.2 and labels[k] != labels[j]:
                if best is None or gap < best[0]:
                    best = (gap, k)
        if best is not None:
            k = best[1]
            labels[j] = labels[k]
            clusters[i] = remap[int(labels[k])]
    # 超短待核段（<1.2s，含嵌入阈值以下的碎片）：继承时间上最近的可靠邻段标签
    confident = [(j, i) for j, i in enumerate(valid) if not unsure[j]]
    for i in range(len(segs)):
        if clusters[i] != -1 or segs[i][1] - segs[i][0] >= 1.2:
            continue
        a, b = segs[i][0], segs[i][1]
        best = None
        for j, k in confident:
            na, nb = segs[k][0], segs[k][1]
            if nb - na < 1.2:
                continue
            gap = max(a - nb, na - b)
            if gap < 1.5 and (best is None or gap < best[0]):
                best = (gap, k)
        if best is not None:
            clusters[i] = clusters[best[1]]
    teacher_ratio = dur[teacher_raw] / max(sum(dur.values()), 1e-9)
    student_speakers = _student_subclusters(
        X, valid, labels, unsure, teacher_raw, segs, backend)
    n_student_speakers = len({k for k in student_speakers if k >= 0})
    print(f"[speaker] {len(valid)}/{len(segs)} 段有效, 后端 {backend}, "
          f"待核 {int(unsure.sum())}, 簇时长 {dur}, 教师占比 {teacher_ratio:.2f}, "
          f"学生子簇 {n_student_speakers}, 耗时 {time.time() - t0:.1f}s")
    return clusters, 0, {"backend": backend, "valid": len(valid),
                         "teacher_ratio": round(teacher_ratio, 3),
                         "unsure": int(unsure.sum()), "dur": dur,
                         "cluster_sep": round(sep, 3),
                         "student_speakers": student_speakers,
                         "n_student_speakers": n_student_speakers}


def assign_speakers(wav_path, segs, n_clusters=2):
    """兼容旧接口：返回 clusters（教师=0）。"""
    clusters, _, _ = assign_speakers_ex(wav_path, segs, n_clusters)
    return clusters


if __name__ == "__main__":
    pass