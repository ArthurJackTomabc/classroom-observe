# -*- coding: utf-8 -*-
"""activity v4 单测：转写驱动指令事件 + 状态机。运行：python tests/test_activity.py"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import activity as A


def windows(dur, write_ratio=0.0, tz=1, standing=0):
    return [{"t0": float(t), "n": 30, "n_student": 29, "n_teacher_zone": tz,
             "handup": 0, "write": int(29 * write_ratio), "standing": standing,
             "handup_ratio": 0.0, "write_ratio": write_ratio,
             "hip_med": 300.0, "hip_shift": 0.0, "cut": 1.0}
            for t in range(0, int(dur), 2)]


def acts_at(acts, t):
    for a, b, k, _ in acts:
        if a <= t < b:
            return k
    return None


def check_coverage(acts, dur):
    assert acts[0][0] == 0.0 and acts[-1][1] == dur, acts
    for i in range(len(acts) - 1):
        assert acts[i][1] == acts[i + 1][0], acts


def test_self_vs_test():
    # 独立完成练习 = 自主学习；限时答题不许交流 = 随堂测试。画面完全相同。
    base = [[0, 20, "我们来看这道题", True, -1, -1],
            [140, 160, "好我们来看答案", True, -1, -1]]
    rows = [base[0], [20, 30, "请大家独立完成练习题，自己先想一想", True, -1, -1], base[1]]
    meta = {"lang": "zh", "dual": {}}
    acts = A.build_acts(rows, windows(160, write_ratio=0.6), 160, meta)
    check_coverage(acts, 160)
    assert acts_at(acts, 90) == A.SELF, acts
    assert meta["instruction_events"], meta

    rows = [base[0], [20, 30, "现在随堂测试，限时五分钟独立答题，不许交流", True, -1, -1],
            [80, 85, "还有三分钟，抓紧时间", True, -1, -1],  # 教师插话不切碎测试
            base[1]]
    acts = A.build_acts(rows, windows(160, write_ratio=0.6), 160,
                        {"lang": "zh", "dual": {}})
    check_coverage(acts, 160)
    assert acts_at(acts, 60) == A.TEST, acts
    assert acts_at(acts, 100) == A.TEST, acts  # 插话后仍是测试
    print("ok self_vs_test")


def test_discussion_with_teacher_interjection():
    rows = [[0, 15, "同学们好", True, -1, -1],
            [15, 25, "下面小组讨论三分钟，同桌之间交流一下", True, -1, -1]]
    t = 30
    for i in range(16):  # 学生碎语
        rows.append([t, t + 3, "我觉得是这样", False, -1, -1])
        t += 5
    rows.append([70, 76, "讨论的时候注意记录结论", True, -1, -1])  # 巡视指导
    rows.append([115, 125, "时间到，我们来看第一题", True, -1, -1])
    rows.append([125, 150, "这道题的关键是定义域", True, -1, -1])
    acts = A.build_acts(rows, windows(150), 150, {"lang": "zh", "dual": {}})
    check_coverage(acts, 150)
    assert acts_at(acts, 50) == A.DISCUSS, acts
    assert acts_at(acts, 90) == A.DISCUSS, acts
    assert acts_at(acts, 135) == A.LECTURE, acts
    print("ok discussion")


def test_stage_vs_look_at_board():
    # 上台邀请 + 学生持续发言 + 讲台区两人 → 上台分享
    rows = [[0, 15, "这道题谁来试试", True, -1, -1],
            [15, 22, "请你上台给大家讲一讲你的思路", True, -1, -1],
            [28, 55, "我的思路是先求定义域，然后判断单调性，最后代入端点验证", False, -1, -1],
            [60, 70, "讲得很好，请坐", True, -1, -1],
            [70, 95, "我们总结一下刚才的方法", True, -1, -1]]
    acts = A.build_acts(rows, windows(95, tz=2, standing=1), 95,
                        {"lang": "zh", "dual": {}})
    check_coverage(acts, 95)
    assert acts_at(acts, 40) == A.STAGE, acts

    # “请看黑板” + 学生座位回答 ≠ 上台分享
    rows = [[0, 20, "请大家看黑板上的图象", True, -1, -1],
            [22, 34, "这个函数在第一象限是递增的", False, -1, -1],
            [36, 60, "对，单调递增，定义域是全体实数", True, -1, -1]]
    acts = A.build_acts(rows, windows(60, tz=1), 60, {"lang": "zh", "dual": {}})
    assert not any(a[2] == A.STAGE for a in acts), acts
    print("ok stage")


def test_future_and_rule_talk_guards():
    rows = [[0, 20, "下节课我们再小组讨论这个问题", True, -1, -1],
            [20, 45, "考试的时候不能讨论，要独立完成，听清楚了吗", True, -1, -1],
            [45, 80, "好，我们继续看函数的性质", True, -1, -1]]
    events = A.extract_instruction_events(rows, {}, "zh")
    starts = [e for e in events if e["kind"] == "start"]
    assert not starts, events
    acts = A.build_acts(rows, windows(80), 80, {"lang": "zh", "dual": {}})
    assert not any(a[2] in (A.DISCUSS, A.TEST) for a in acts), acts
    print("ok guards")


def test_sequence_instruction():
    # 先独立思考，然后小组讨论：前段自主，后段讨论（教师再次确认后）
    rows = [[0, 18, "你先自己独立思考，然后在小组内探讨四分钟", True, -1, -1],
            [80, 86, "想得差不多了，现在可以讨论了", True, -1, -1]]
    t = 90
    for i in range(12):
        rows.append([t, t + 3, "我同意你的看法", False, -1, -1])
        t += 5
    rows.append([155, 175, "好了，我们请小组代表汇报", True, -1, -1])
    acts = A.build_acts(rows, windows(175, write_ratio=0.4), 175,
                        {"lang": "zh", "dual": {}})
    check_coverage(acts, 175)
    assert acts_at(acts, 50) == A.SELF, acts
    assert acts_at(acts, 120) == A.DISCUSS, acts
    print("ok sequence")


def test_duration_parse():
    assert A._parse_duration("讨论三分钟", "zh") == 180
    assert A._parse_duration("限时5分钟完成", "zh") == 300
    assert A._parse_duration("给大家十分钟", "zh") == 600
    assert A._parse_duration("discuss for 4 minutes", "en") == 240
    assert A._parse_duration("没有时长", "zh") is None
    print("ok duration")


def test_english_discussion_and_test():
    rows = [[0, 12, "Now work in groups and discuss with your partner for three minutes",
             True, -1, -1]]
    t = 16
    for i in range(12):
        rows.append([t, t + 3, "I think so", False, -1, -1])
        t += 5
    rows.append([80, 95, "Time's up. Let us check the answer together", True, -1, -1])
    acts = A.build_acts(rows, windows(95), 95, {"lang": "en", "dual": {}})
    assert acts_at(acts, 45) == A.DISCUSS, acts
    assert acts_at(acts, 90) == A.LECTURE, acts
    print("ok english")


def test_llm_event_parser():
    raw = ('[{"start": 30, "end": 38, "activity": "随堂测试", "kind": "start",'
           ' "expected_seconds": 300, "confidence": 0.9, "evidence": "限时五分钟"},'
           ' {"start": 9999, "end": 10000, "activity": "小组讨论", "kind": "start"},'
           ' {"start": 330, "end": 335, "activity": "教师授课", "kind": "end"}]')
    events = A._parse_llm_events(raw, 600)
    assert len(events) == 2, events
    assert events[0]["act"] == A.TEST and events[0]["expected"] == 300
    assert events[1]["kind"] == "end"
    assert A._parse_llm_events("not json", 600) == []
    print("ok llm_parser")


def test_no_instruction_silent_writing():
    # 无指令、长时间伏案静默：判自主学习且不误判测试
    rows = [[0, 20, "我们看这道例题", True, -1, -1],
            [130, 150, "好，我们继续", True, -1, -1]]
    acts = A.build_acts(rows, windows(150, write_ratio=0.65), 150,
                        {"lang": "zh", "dual": {}})
    check_coverage(acts, 150)
    assert acts_at(acts, 80) == A.SELF, acts
    print("ok silent_writing")


if __name__ == "__main__":
    test_self_vs_test()
    test_discussion_with_teacher_interjection()
    test_stage_vs_look_at_board()
    test_future_and_rule_talk_guards()
    test_sequence_instruction()
    test_duration_parse()
    test_english_discussion_and_test()
    test_llm_event_parser()
    test_no_instruction_silent_writing()
    print("ALL PASS")
