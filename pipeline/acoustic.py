# -*- coding: utf-8 -*-
"""声学窗口特征：从原始音频算每 5 秒窗口的能量类证据。

为什么需要：活动打分里的“静默”此前只由 ASR 转写段推算。小组讨论的
标志是多名学生同时低声说话的持续嗡嗡声——ASR 往往转不出来，于是被
算成静默，和自主学习/随堂测试混在一起。原始音频能量能直接区分：
- active_ratio：有声帧占比（能量明显高于噪声底）
- murmur_ratio：中低能量帧占比（高于噪声底、远低于清晰语音电平，
  多人低声交谈/远处说话的典型形态）
- loud_ratio：高能量帧占比（近讲台清晰发言）
- level_rel：窗口中位能量相对全片语音参考电平（0~1）

电平全部相对全片分位数归一，不依赖录音增益。纯 numpy，无新模型。
"""
import numpy as np

SR = 16000
_FRAME = 400          # 25ms 帧，不重叠
WIN = 5.0


def _frame_rms(y):
    n = y.size // _FRAME
    if n == 0:
        return np.empty(0, dtype=np.float32)
    frames = y[:n * _FRAME].reshape(n, _FRAME)
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)


def window_features(y, dur, win=WIN):
    """y: 16k float32 音频 → 每 win 秒一个特征 dict 的列表。

    全片参考电平：noise=10 分位帧能量（噪声底），ref=97 分位（清晰
    语音电平；用高分位避免讨论占大半节课时把嗡嗡声本身当参考）。
    两者太接近（全程近静音/恒定噪声）时返回全零特征，
    让活动打分退回无声学证据的中性状态，而不是拿噪声当信号。
    """
    n_win = max(1, int(dur // win) + (1 if dur % win else 0))
    rms = _frame_rms(np.asarray(y, dtype=np.float32))
    if rms.size == 0:
        return [{'t0': round(i * win, 1), 'active_ratio': 0.0,
                 'murmur_ratio': 0.0, 'loud_ratio': 0.0, 'level_rel': 0.0}
                for i in range(n_win)]
    noise = float(np.percentile(rms, 10))
    ref = float(np.percentile(rms, 97))
    # 参考电平不可靠：全片动态范围太小，声学特征不提供信息
    reliable = ref > max(noise * 3.0, 1e-4)
    active_thr = max(noise * 2.5, ref * 0.06)
    murmur_lo = max(noise * 1.8, ref * 0.03)
    murmur_hi = ref * 0.35
    loud_thr = ref * 0.5
    frames_per_win = max(1, int(win * SR / _FRAME))
    out = []
    for i in range(n_win):
        seg = rms[i * frames_per_win:(i + 1) * frames_per_win]
        if seg.size == 0 or not reliable:
            out.append({'t0': round(i * win, 1), 'active_ratio': 0.0,
                        'murmur_ratio': 0.0, 'loud_ratio': 0.0,
                        'level_rel': 0.0})
            continue
        out.append({
            't0': round(i * win, 1),
            'active_ratio': round(float(np.mean(seg > active_thr)), 3),
            'murmur_ratio': round(float(np.mean(
                (seg > murmur_lo) & (seg <= murmur_hi))), 3),
            'loud_ratio': round(float(np.mean(seg > loud_thr)), 3),
            'level_rel': round(float(min(np.median(seg) / ref, 1.0)), 3),
        })
    return out


def analyze_wav(wav_path, dur, win=WIN):
    """读 wav 算声学窗口特征；失败返回 None（调用方中性降级）。"""
    try:
        from pipeline.vad import read_wav
        y = read_wav(wav_path)
        return window_features(y, dur, win=win)
    except Exception as e:
        print(f"[acoustic] 声学特征计算失败，跳过: {e}")
        return None
