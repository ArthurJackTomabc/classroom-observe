# -*- coding: utf-8 -*-
"""speaker + vad 单测（合成 wav，无模型依赖）。运行：python tests/test_speaker_vad.py"""
import sys, os, wave, tempfile
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline import speaker, vad

SR = 16000


def _tone(freq, dur, amp=0.3):
    t = np.arange(int(dur * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _write_wav(path, y):
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def test_vad_regions():
    # 0-2s 有声(200Hz)，2-4s 静音，4-6s 有声(300Hz)
    y = np.concatenate([_tone(200, 2), np.zeros(2 * SR, dtype=np.float32), _tone(300, 2)])
    regs = vad.vad_regions(y)
    assert len(regs) >= 2, regs
    assert regs[0][0] < 0.5 and regs[0][1] > 1.5, regs
    print("ok vad_regions", regs)


def test_uncovered_speech():
    y = np.concatenate([_tone(200, 2), np.zeros(2 * SR, dtype=np.float32), _tone(300, 2)])
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    _write_wav(path, y)
    try:
        # whisper 只覆盖了 0-2s，4-6s 应被检出为漏段（秒级分辨率，允许 ±1s）
        gaps = vad.uncovered_speech(path, [[0, 2, "hello"]], min_gap=1.2)
        assert len(gaps) >= 1 and 2.5 <= gaps[0][0] <= 4.5, gaps
        # 全覆盖时无漏段
        gaps2 = vad.uncovered_speech(path, [[0, 2, "a"], [4, 6, "b"]], min_gap=1.2)
        assert gaps2 == [], gaps2
    finally:
        os.remove(path)
    print("ok uncovered_speech")


def test_speaker_teacher_remap():
    # 教师(150Hz)讲 4 段共 12s，学生(400Hz)讲 2 段共 4s → 教师簇必须重映射为 0
    parts, segs, t = [], [], 0.0
    for dur in (3, 3, 3, 3):  # 教师
        parts.append(_tone(150, dur))
        segs.append([t, t + dur, "teacher"])
        t += dur
    for dur in (2, 2):  # 学生
        parts.append(_tone(400, dur))
        segs.append([t, t + dur, "student"])
        t += dur
    y = np.concatenate(parts)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    _write_wav(path, y)
    try:
        clusters, teacher, info = speaker.assign_speakers_ex(path, segs)
        assert teacher == 0
        # 前 4 段（教师）应为 0，后 2 段应为 1（或 -1，但不能是 0）
        assert clusters[:4] == [0, 0, 0, 0], clusters
        assert clusters[4:] == [1, 1], clusters
        print("ok speaker_teacher_remap", clusters, info)
    finally:
        os.remove(path)


def test_short_seg_sparse_valid_no_crash():
    # valid 稀疏（含 <0.5s 被跳过的碎片）+ 超短段邻段规则：
    # labels 与 valid 位置对齐，不能拿原始段索引去索引 labels（曾 IndexError）
    parts, segs, t = [], [], 0.0
    for dur in (3, 3, 3, 3):
        parts.append(_tone(150, dur)); segs.append([t, t + dur, "teacher"]); t += dur
    parts.append(_tone(400, 0.3)); segs.append([t, t + 0.3, "tiny"]); t += 0.3  # 被嵌入阈值跳过
    parts.append(_tone(400, 2)); segs.append([t, t + 2, "student"]); t += 2
    parts.append(_tone(150, 0.8)); segs.append([t, t + 0.8, "short"]); t += 0.8  # 超短有效段
    parts.append(_tone(400, 2)); segs.append([t, t + 2, "student2"]); t += 2
    y = np.concatenate(parts)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    _write_wav(path, y)
    try:
        clusters, teacher, info = speaker.assign_speakers_ex(path, segs)
        assert len(clusters) == len(segs)
        assert clusters[:4] == [0, 0, 0, 0], clusters
        print("ok short_seg_sparse_valid_no_crash", clusters)
    finally:
        os.remove(path)


def test_pick_teacher_cue_tiebreak():
    # 讨论课学生簇时长反超教师：时长接近时靠教师口吻密度裁决，不整体标反
    segs = [[0, 30, "请同学们看黑板，我们来讨论一下。"],
            [30, 70, "我觉得这个答案是对的，因为代入以后成立。"],
            [70, 100, "注意，接下来我们看第二题，请大家举手。"]]
    valid = [0, 1, 2]
    labels = [0, 1, 0]
    unsure = [False, False, False]
    dur = {0: 60.0, 1: 70.0}  # 学生簇更长但只长 1.17 倍
    assert speaker._pick_teacher(segs, valid, labels, unsure, dur) == 0
    # 时长悬殊时仍按时长（口吻不推翻明显证据）
    assert speaker._pick_teacher(segs, valid, labels, unsure,
                                 {0: 60.0, 1: 200.0}) == 1


def test_student_subclusters():
    # 合成嵌入：教师 1 簇 + 2 名学生各 4 段（簇内近、簇间远）
    rng = np.random.RandomState(0)
    centers = [np.eye(8)[0], np.eye(8)[1], np.eye(8)[2]]
    X, valid, labels, segs = [], [], [], []
    t = 0
    for cluster in range(3):
        for _ in range(4):
            v = centers[cluster] + rng.randn(8) * 0.05
            X.append(v / np.linalg.norm(v))
            valid.append(len(segs))
            labels.append(cluster)
            segs.append([t, t + 4, "x"])
            t += 5
    unsure = np.zeros(len(valid), dtype=bool)
    out = speaker._student_subclusters(
        np.stack(X), valid, labels, unsure, 0, segs, 'campp')
    assert out[:4] == [-1] * 4, out            # 教师段不编号
    assert len({k for k in out[4:] if k >= 0}) == 2, out
    assert out[4] == out[5] and out[8] == out[9] and out[4] != out[8], out
    # log-mel 后端无区分度 → 全 -1 中性
    out2 = speaker._student_subclusters(
        np.stack(X), valid, labels, unsure, 0, segs, 'logmel')
    assert out2 == [-1] * len(segs), out2
    print("ok student_subclusters", out)


def test_acoustic_windows():
    from pipeline import acoustic
    # 0-20s 清晰大声（教师），20-40s 中低能量持续声（讨论嗡嗡），
    # 40-60s 近静音（自主/测试）
    rng = np.random.RandomState(1)
    y = np.concatenate([
        _tone(200, 20, amp=0.5),
        (rng.randn(20 * SR) * 0.05).astype(np.float32),
        (rng.randn(20 * SR) * 0.001).astype(np.float32)])
    wins = acoustic.window_features(y, 60)
    assert len(wins) == 12, wins
    loud, murmur, quiet = wins[2], wins[6], wins[10]
    assert loud['loud_ratio'] > 0.8, loud
    assert murmur['murmur_ratio'] > 0.8 and murmur['loud_ratio'] < 0.1, murmur
    assert quiet['active_ratio'] < 0.1, quiet
    # 全静音：动态范围不足 → 全零中性特征，不拿噪声当信号
    wins2 = acoustic.window_features(np.zeros(30 * SR, dtype=np.float32), 30)
    assert all(w['active_ratio'] == 0 and w['murmur_ratio'] == 0
               for w in wins2), wins2
    print("ok acoustic_windows", loud, murmur, quiet)


if __name__ == "__main__":
    test_vad_regions()
    test_uncovered_speech()
    test_speaker_teacher_remap()
    test_short_seg_sparse_valid_no_crash()
    test_student_subclusters()
    test_acoustic_windows()
    print("ALL PASS")
    test_pick_teacher_cue_tiebreak()


def test_fractional_gap_and_bounds():
    y = _tone(200, 6)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    _write_wav(path, y)
    try:
        gaps = vad.uncovered_speech(path, [[0, 1.8, "a"], [3.2, 6, "b"]])
        assert len(gaps) == 1 and gaps[0][0] <= 1.8 and gaps[0][1] >= 3.2, gaps
        assert all(0 <= a < b <= 6 for a, b in gaps)
    finally:
        os.remove(path)
