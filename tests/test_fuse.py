# -*- coding: utf-8 -*-
"""fuse 规则单测（纯逻辑，无模型依赖）。运行：python tests/test_fuse.py"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import fuse


def test_detect_lang():
    zh = [[0, 1, "同学们好我们今天学习幂函数"], [1, 2, "请大家讨论一下"]]
    en = [[0, 1, "Good morning class we learn quadratic functions"], [1, 2, "Please look at the graph"]]
    assert fuse.detect_lang(zh) == "zh"
    assert fuse.detect_lang(en) == "en"
    print("ok detect_lang")


def test_en_word_boundary():
    # v1 bug: 'so' 子串命中 'also'；v2 必须词边界
    assert fuse._hit("also good", fuse.EN["T_SOFT"], "en") is False
    assert fuse._hit("so we go", fuse.EN["T_SOFT"], "en") is True
    assert fuse._hit("person", ["son"], "en") is False
    print("ok en_word_boundary")


def test_tag_language_scoring():
    W = fuse.ZH
    # 长段含问候+鼓励：v1 固定优先级判问候(11)，v2 按命中数应判鼓励(9)（鼓励词更多）
    idx = fuse._tag_language("同学们好，真棒很好太棒", "", W, "zh")
    assert idx == 9, f"expected 9 got {idx}"
    # 纯问候
    assert fuse._tag_language("同学们好", "", W, "zh") == 11
    # 感受相关（v1 从未打标）
    assert fuse._tag_language("你们觉得有趣吗", "", W, "zh") == 8
    # 无命中
    assert fuse._tag_language("幂函数的定义域是全体实数", "", W, "zh") == -1
    print("ok tag_language_scoring")


def test_tag_question():
    W = fuse.ZH
    assert fuse._tag_question("这5个函数有什么共同特征？", "", W, "zh") == 6  # 探究式
    assert fuse._tag_question("第三个呢？", "", W, "zh") == 5  # 非探究式
    assert fuse._tag_question("我们今天学习幂函数。", "", W, "zh") == -1
    # 无问号但含疑问词（whisper 丢标点）
    assert fuse._tag_question("谁能起来回答一下", "", W, "zh") == 5
    print("ok tag_question")


def test_tag_rows_teacher():
    segs = [[0, 5, "同学们好我们今天学习幂函数"], [5, 8, "老师我会了"], [8, 12, "为什么呢请大家想一想"]]
    clusters = [0, 1, 0]  # 教师=0
    rows, meta = fuse.tag_rows(segs, clusters, dual=None, lang="zh")
    assert rows[0][3] is True and rows[1][3] is False and rows[2][3] is True
    assert rows[0][5] == 11  # 问候
    assert meta["lang"] == "zh"
    print("ok tag_rows_teacher")


def test_build_acts_coverage():
    # 构造：教师讲解 0-60s，间隙 60-90s（伏案+练习指令→随堂测试），教师 90-120s
    rows = [
        [0, 30, "同学们好我们今天学习幂函数请大家看黑板", True, -1, 11],
        [30, 60, "那么我们来看这个图象的性质", True, -1, 7],
        [90, 120, "好了我们总结一下幂函数的定义", True, -1, -1],
    ]
    windows = []
    for t in range(0, 120, 2):
        if 60 <= t < 90:
            windows.append({"t0": float(t), "n": 30, "handup": 0, "write": 20,
                            "handup_ratio": 0.0, "write_ratio": 0.67,
                            "hip_med": 300.0, "hip_shift": 0.0, "cut": 1.0})
        else:
            windows.append({"t0": float(t), "n": 30, "handup": 0, "write": 0,
                            "handup_ratio": 0.0, "write_ratio": 0.0,
                            "hip_med": 300.0, "hip_shift": 0.0, "cut": 1.0})
    # 间隙前教师文本含练习指令
    rows[1][2] = "请大家独立完成练习题写一写"
    acts = fuse.build_acts(rows, windows, 120, meta={"lang": "zh", "dual": {}})
    # 全片覆盖：首尾对齐，无空洞
    assert acts[0][0] == 0.0, acts[0]
    assert acts[-1][1] == 120.0, acts[-1]
    for i in range(len(acts) - 1):
        assert acts[i][1] == acts[i + 1][0], (i, acts[i], acts[i + 1])
    # 间隙应判随堂测试(4)
    gap = [a for a in acts if a[0] >= 55 and a[0] < 95]
    assert any(a[2] == 4 for a in gap), acts
    print("ok build_acts_coverage", acts)


def test_payload_compat():
    p = fuse.build_payload("a.mp4", 100, [], [], "vid", "media/a.mp4",
                           {"lang": "zh", "agree": 0.8})
    for k in ("name", "src", "dur", "rows", "acts", "labels", "notes", "title",
              "online_id", "online_version", "lang", "asr_agree"):
        assert k in p, k
    assert len(p["labels"]) == 14
    print("ok payload_compat")


if __name__ == "__main__":
    test_detect_lang()
    test_en_word_boundary()
    test_tag_language_scoring()
    test_tag_question()
    test_tag_rows_teacher()
    test_build_acts_coverage()
    test_payload_compat()
    print("ALL PASS")
