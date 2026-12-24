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
    # 纯问候（标签 12=问候语，11 是一般提问）
    assert fuse._tag_language("同学们好", "", W, "zh") == 12
    assert fuse._tag_language("上课，起立", "", W, "zh") == 12
    # 感受相关（v1 从未打标）
    assert fuse._tag_language("你们觉得有趣吗", "", W, "zh") == 8
    # 无命中
    assert fuse._tag_language("幂函数的定义域是全体实数", "", W, "zh") == -1
    # 误判回归：泛词/语境不触发标签，证据不足弃权
    assert fuse._tag_language("我们然后把公式代进去，大家注意符号", "", W, "zh") == -1
    assert fuse._tag_language("下课后把作业交到课代表那里", "", W, "zh") == -1
    assert fuse._tag_language("这个方法很好理解，大家记一下", "", W, "zh") == -1
    assert fuse._tag_language("我们总结一下今天的答案", "", W, "zh") == -1
    assert fuse._tag_language("我觉得这个图形很有趣", "", W, "zh") == -1
    # 第二引擎独有命中不能单独触发（幻觉词防护）
    assert fuse._tag_language("我们继续看这道题", "同学们好", W, "zh") == -1
    # 强模式正常命中
    assert fuse._tag_language("请大家注意看这个图形的变化", "", W, "zh") == 7
    assert fuse._tag_language("答对了，完全正确", "", W, "zh") == 10
    print("ok tag_language_scoring")


def test_tag_question():
    W = fuse.ZH
    assert fuse._tag_question("这5个函数有什么共同特征？", "", W, "zh") == 6  # 探究式
    assert fuse._tag_question("第三个呢？", "", W, "zh") == 5  # 非探究式
    assert fuse._tag_question("我们今天学习幂函数。", "", W, "zh") == -1
    # 无问号但含疑问词（whisper 丢标点）
    assert fuse._tag_question("谁能起来回答一下", "", W, "zh") == 5
    # 陈述句里的疑问字不是提问
    assert fuse._tag_question("谁也不知道这个结果，没什么好说的", "", W, "zh") == -1
    assert fuse._tag_question("这几个函数的图象都经过原点", "", W, "zh") == -1
    # 探究式需强标记：如果/方法不算
    assert fuse._tag_question("如果把x换成2，结果是多少呢", "", W, "zh") == 5
    assert fuse._tag_question("为什么这个函数是增函数呢", "", W, "zh") == 6
    print("ok tag_question")


def test_en_question_words():
    W = fuse.EN
    # 丢问号时按疑问词判定（v3 前英文 GEN_Q 只有 '?'）
    assert fuse._tag_question("Why does the parabola open upward", "", W, "en") == 6
    assert fuse._tag_question("Can anyone explain the reason", "", W, "en") == 6
    assert fuse._tag_question("What is the value of a", "", W, "en") == 5
    assert fuse._tag_question("Do you understand", "", W, "en") == 5
    assert fuse._tag_question("The coefficient a is positive.", "", W, "en") == -1
    # 词边界：'who' 不命中 'whole'，'how' 不命中 'show'
    assert fuse._tag_question("The whole class works.", "", W, "en") == -1
    assert fuse._tag_question("Please show your work.", "", W, "en") == -1
    print("ok en_question_words")


def test_tag_rows_teacher():
    segs = [[0, 5, "同学们好我们今天学习幂函数"], [5, 8, "老师我会了"], [8, 12, "为什么呢请大家想一想"]]
    clusters = [0, 1, 0]  # 教师=0
    rows, meta = fuse.tag_rows(segs, clusters, dual=None, lang="zh")
    assert rows[0][3] is True and rows[1][3] is False and rows[2][3] is True
    assert rows[0][5] == 12  # 问候语
    assert meta["lang"] == "zh"
    print("ok tag_rows_teacher")


def test_student_greeting():
    # 课始起立齐说“老师好”是问候语；学生发言提到老师不算
    segs = [[0, 2, "上课"], [2, 4, "老师好"], [4, 6, "请坐"],
            [6, 10, "老师我觉得这道题应该这样做"]]
    clusters = [0, 1, 0, 1]
    rows, _ = fuse.tag_rows(segs, clusters, dual=None, lang="zh")
    assert rows[0][5] == 12 and rows[2][5] == 12, rows
    assert rows[1][3] is False and rows[1][5] == 12, rows
    assert rows[3][5] == -1, rows
    # 齐声重复/标点变体也算
    assert fuse._student_greeting("老师好老师好", "zh")
    assert fuse._student_greeting("老师，好！", "zh")
    assert not fuse._student_greeting("老师好这道题我会", "zh")
    print("ok student_greeting")


def test_tag_model_fills_rule_abstain():
    # 规则弃权的变体说法由 bge 多标签分类器补标；低概率不补；
    # 一段可多标（第 7 列），主标签保持兼容
    from pipeline import small_models as SM
    orig = SM.classify_language_multilabel
    SM.classify_language_multilabel = lambda ctx: [
        [(9, 0.9), (10, 0.8)], [(7, 0.1)], [(10, 0.4)]]
    try:
        segs = [[0, 3, "答对了说得真好"], [3, 6, "把课本翻到第五页"],
                [6, 9, "嗯这个嘛"]]
        rows, meta = fuse.tag_rows(segs, [0, 0, 0], lang="zh")
        assert rows[0][6] == [9, 10], rows
        assert rows[1][5] == -1 and rows[1][6] == [], rows
        assert rows[2][5] == -1 and rows[2][6] == [], rows
    finally:
        SM.classify_language_multilabel = orig
    print("ok tag_model_fill")


def test_build_acts_coverage():
    # 构造：教师讲解 0-60s，间隙 60-90s（伏案+独立完成练习→自主学习），教师 90-120s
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
    # v4: “独立完成练习”是自主学习(2)，不是随堂测试（旧版系统性误判）
    gap = [a for a in acts if a[0] >= 55 and a[0] < 95]
    assert any(a[2] == 2 for a in gap), acts
    assert not any(a[2] == 4 for a in acts), acts
    print("ok build_acts_coverage", acts)


def test_student_block_stage_share():
    # 学生上台呈现被 VAD 切成 3 段（各 4s，间隔 1s），前有上台指令：
    # 连续发言块 14s ≥10s → 应判“上台分享”(1)，而非按单段 4s 漏判
    rows = [
        [0, 10, "Who can come to the front and write on the blackboard", True, 5, -1],
        [12, 16, "The standard form is y equals a x squared", False, -1, -1],
        [17, 21, "To convert it we complete the square", False, -1, -1],
        [22, 26, "First we factor out the coefficient", False, -1, -1],
        [30, 40, "Well done everyone", True, -1, 9],
    ]
    windows = [{"t0": float(t), "n": 30, "handup": 0, "write": 0,
                "handup_ratio": 0.0, "write_ratio": 0.0,
                "hip_med": 300.0, "hip_shift": 0.0, "cut": 1.0}
               for t in range(0, 40, 2)]
    acts = fuse.build_acts(rows, windows, 40, meta={"lang": "en", "dual": {}})
    gap = [x for x in acts if 10 <= x[0] < 30]
    assert any(x[2] == 1 for x in gap), acts
    print("ok student_block_stage_share")


def test_en_hyphen_boundary():
    # 'present' 不应前缀命中 'present-positive'（连字符复合词）
    assert fuse._hit("the coefficient is present-positive", fuse.EN["STAGE"], "en") is False
    assert fuse._hit("please present your answer", fuse.EN["STAGE"], "en") is True
    print("ok en_hyphen_boundary")


def test_discuss_beats_stage():
    # 讨论指令 + 4 段学生碎语（连续块 16s 但单段 ≤4s）→ 小组讨论(3)，不被上台分享抢判
    rows = [
        [0, 10, "Now work in pairs and discuss with your partner", True, -1, 7],
        [12, 16, "I think the vertex is at the origin", False, -1, -1],
        [17, 21, "Yes and the axis is the y axis", False, -1, -1],
        [22, 26, "What about the range", False, -1, -1],
        [27, 31, "The range is all non negative numbers", False, -1, -1],
        [35, 45, "Let us review together", True, -1, 7],
    ]
    windows = [{"t0": float(t), "n": 30, "handup": 0, "write": 0,
                "handup_ratio": 0.0, "write_ratio": 0.0,
                "hip_med": 300.0, "hip_shift": 0.0, "cut": 1.0}
               for t in range(0, 46, 2)]
    acts = fuse.build_acts(rows, windows, 46, meta={"lang": "en", "dual": {}})
    gap = [x for x in acts if 10 <= x[0] < 35]
    assert any(x[2] == 3 for x in gap), acts
    print("ok discuss_beats_stage")


def test_cluster_rescue_split_teacher():
    # 声纹把教师拆成两簇：簇1（问候）=教师，簇2（讲解）被误归学生；
    # 簇2 大比例含讲解特征 → 整簇回捞为教师
    segs = [
        [0, 3, "同学们好请坐"], [3, 6, "上课"],
        [8, 15, "那么我们来看函数的单调性"], [15, 22, "也就是说图象上升"],
        [22, 29, "所以定义域是全体实数"], [29, 36, "我们总结一下性质"],
        [40, 43, "老师我会了"],
    ]
    clusters = [0, 0, 1, 1, 1, 1, 2]
    rows, meta = fuse.tag_rows(segs, clusters, dual=None, lang='zh',
                               speaker_info={'backend': 'campp', 'teacher_ratio': 0.3})
    assert all(r[3] for r in rows[:6]), rows
    assert rows[6][3] is False  # 学生单独成簇，不被回捞波及
    print("ok cluster_rescue_split_teacher")


def test_payload_compat():
    p = fuse.build_payload("a.mp4", 100, [], [], "vid", "media/a.mp4",
                           {"lang": "zh", "agree": 0.8,
                            "small_models": {"added": 1},
                            "tag_model": {"filled": 2},
                            "small_model_candidates": [{"text": "a"}]})
    for k in ("name", "src", "dur", "rows", "acts", "labels", "notes", "title",
              "online_id", "online_version", "lang", "asr_agree"):
        assert k in p, k
    assert len(p["labels"]) == 14
    # 小模型/标签统计必须透传进报告 meta（曾被 build_payload 丢弃）
    assert p["meta"]["small_models"] == {"added": 1}
    assert p["meta"]["tag_model"] == {"filled": 2}
    assert p["meta"]["small_model_candidates"] == [{"text": "a"}]
    print("ok payload_compat")


if __name__ == "__main__":
    test_detect_lang()
    test_en_word_boundary()
    test_tag_language_scoring()
    test_tag_question()
    test_en_question_words()
    test_tag_rows_teacher()
    test_student_greeting()
    test_tag_model_fills_rule_abstain()
    test_build_acts_coverage()
    test_student_block_stage_share()
    test_en_hyphen_boundary()
    test_discuss_beats_stage()
    test_cluster_rescue_split_teacher()
    test_payload_compat()
    print("ALL PASS")
