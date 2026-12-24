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


def _rows(*items):
    return [[a, b, t, teacher, -1, -1] for a, b, t, teacher in items]


def test_lecture_mentions_not_activities():
    # “我给大家讲讲”+学生座位回答 ≠ 上台；“我们来讨论一下”全班问答 ≠ 小组讨论；
    # “看书上的例题”授课 ≠ 自主学习；“请小明分享一下你的想法”座位回答 ≠ 上台
    rows = _rows((0, 10, "这道题我给大家讲讲思路", True),
                 (10, 40, "先看条件然后代入公式一步一步来", True),
                 (40, 45, "谁来说说下一步", True),
                 (45, 75, "我觉得应该先移项然后合并同类项", False),
                 (75, 120, "对就是这样我们继续往下讲", True))
    acts = A.build_acts(rows, windows(120), 120, {"lang": "zh", "dual": {}})
    assert acts_at(acts, 60) == A.LECTURE, acts

    rows = _rows((0, 10, "我们来讨论一下这个问题为什么", True),
                 (10, 16, "因为温度升高了", False),
                 (16, 90, "对还有压强的影响我们总结一下", True))
    acts = A.build_acts(rows, windows(90), 90, {"lang": "zh", "dual": {}})
    assert not any(a[2] == A.DISCUSS for a in acts), acts

    rows = _rows((0, 10, "打开书看书上的例题第三行", True),
                 (10, 120, "这个例题用了刚才的方法大家注意看步骤", True))
    acts = A.build_acts(rows, windows(120, write_ratio=0.3), 120,
                        {"lang": "zh", "dual": {}})
    assert acts_at(acts, 60) == A.LECTURE, acts

    rows = _rows((0, 8, "请小明分享一下你的想法", True),
                 (8, 50, "我觉得应该从条件入手先找等量关系", False),
                 (50, 90, "说得很好我们继续看下一题", True))
    acts = A.build_acts(rows, windows(90), 90, {"lang": "zh", "dual": {}})
    assert acts_at(acts, 30) == A.LECTURE, acts
    print("ok lecture_mentions")


def test_activity_tail_not_swallow_review():
    # 自主学习后无明确结束语、直接讲评问答：活动先验不能拖尾吞掉讲评
    rows = _rows((0, 10, "请大家独立完成练习题自己先想一想", True),
                 (200, 215, "好我们来看这道题谁来说说你的做法", True),
                 (215, 230, "我先设未知数然后列方程", False),
                 (230, 260, "对思路很好那第二步呢谁补充", True),
                 (260, 275, "第二步代入求解", False),
                 (275, 360, "非常好我们把完整过程写一遍注意格式", True))
    acts = A.build_acts(rows, windows(360, write_ratio=0.6), 360,
                        {"lang": "zh", "dual": {}})
    assert acts_at(acts, 100) == A.SELF, acts
    assert acts_at(acts, 240) == A.LECTURE, acts
    assert acts_at(acts, 320) == A.LECTURE, acts

    # 讨论后代表汇报（座位）不应继续判讨论
    rows = _rows((0, 10, "小组讨论三分钟", True))
    t = 12
    for _ in range(20):
        rows.append([t, t + 3, "我觉得是这样", False, -1, -1]); t += 6
    rows += _rows((140, 150, "好哪个小组代表来说说", True),
                  (150, 190, "我们组认为应该先分类讨论然后逐个验证", False),
                  (190, 260, "说得很好其他组有没有补充我们总结一下", True))
    acts = A.build_acts(rows, windows(260, write_ratio=0.25), 260,
                        {"lang": "zh", "dual": {}})
    assert acts_at(acts, 80) == A.DISCUSS, acts
    assert acts_at(acts, 170) == A.LECTURE, acts
    print("ok activity_tail")


def test_weak_mention_not_hijack():
    # 讨论中巡视提到“练习题”、测试中说“自己检查一下”不能顶掉正在进行的活动
    rows = _rows((0, 10, "下面小组讨论三分钟同桌之间交流一下", True))
    t = 15
    for _ in range(10):
        rows.append([t, t + 3, "我觉得是这样", False, -1, -1]); t += 6
    rows.append([80, 88, "讨论的时候注意练习题第二问的条件", True, -1, -1])
    t = 90
    for _ in range(12):
        rows.append([t, t + 3, "嗯同意", False, -1, -1]); t += 6
    rows.append([170, 200, "时间到我们来看结论", True, -1, -1])
    acts = A.build_acts(rows, windows(200, write_ratio=0.2), 200,
                        {"lang": "zh", "dual": {}})
    assert acts_at(acts, 130) == A.DISCUSS, acts

    rows = _rows((0, 10, "现在随堂测试限时十分钟独立答题不许交流", True),
                 (120, 128, "做完的自己检查一下有没有漏题", True),
                 (300, 320, "时间到停笔交卷", True))
    acts = A.build_acts(rows, windows(320, write_ratio=0.7), 320,
                        {"lang": "zh", "dual": {}})
    assert acts_at(acts, 200) == A.TEST, acts
    print("ok weak_mention_not_hijack")


def test_real_phrasing_and_asr_typos():
    # 真实课堂话术与常见 ASR 同音错字
    cases = [("把卷子发下去限时十分钟", A.TEST, 0.6),
             ("请大家默读课文第三段", A.SELF, 0.6),
             ("现在随堂测式限时五分钟", A.TEST, 0.6),
             ("请大家自助学习这部分内容", A.SELF, 0.6)]
    for phrase, exp, wr in cases:
        rows = _rows((0, 8, phrase, True))
        acts = A.build_acts(rows, windows(150, write_ratio=wr), 150,
                            {"lang": "zh", "dual": {}})
        assert acts_at(acts, 70) == exp, (phrase, acts)
    rows = _rows((0, 8, "下面小组讨伦三分钟", True))
    t = 10
    for _ in range(14):
        rows.append([t, t + 3, "我觉得", False, -1, -1]); t += 6
    acts = A.build_acts(rows, windows(150, write_ratio=0.15), 150,
                        {"lang": "zh", "dual": {}})
    assert acts_at(acts, 70) == A.DISCUSS, acts
    # 长独白里别处的“课后/明天”不能误杀本句的讨论指令
    events = A.extract_instruction_events(
        _rows((0, 28, "今天的作业是课后完成练习册第五页明天交上来下面我们小组讨论三分钟", True)),
        {}, "zh")
    assert any(e["kind"] == "start" and e["act"] == A.DISCUSS for e in events), events
    print("ok real_phrasing")


def test_choral_reading_not_stage():
    # 齐读/跟读学生持续发声但无讲台区证据 ≠ 上台分享
    rows = _rows((0, 10, "跟我一起读这段话", True),
                 (10, 70, "春眠不觉晓处处闻啼鸟夜来风雨声", False),
                 (70, 120, "读得很好注意停顿我们再看注释", True))
    acts = A.build_acts(rows, windows(120), 120, {"lang": "zh", "dual": {}})
    assert acts_at(acts, 40) == A.LECTURE, acts
    print("ok choral_reading")


def test_english_real_lesson_phrasing():
    # 真实英语课话术（2026-12-21 用户上传课例复盘）：旧版英文模式一条
    # 开始指令都抽不到，听力录音与上台汇报全被判成小组讨论，
    # 真讨论/双人合作因 ASR 无转写被判其他待核。
    # 听力任务：录音语音标成学生持续发言，靠 listen 指令先验判自主学习
    rows = _rows((0, 12, "Today we're going to listen for two news reports. "
                          "You will fill the blanks in the handout.", True),
                 (20, 80, "Breaking news. A strong earthquake struck the "
                          "city this morning and caused severe damage.", False),
                 (80, 120, "Now the first one, let's check. You please?", True))
    acts = A.build_acts(rows, windows(120), 120, {"lang": "en", "dual": {}})
    assert acts_at(acts, 50) == A.SELF, acts
    assert acts_at(acts, 100) == A.LECTURE, acts

    # “one minute to discuss” + 讨论期间 ASR 无转写（静默）仍判小组讨论
    rows = _rows((0, 10, "Now I give you one minute to discuss, go!", True),
                 (75, 110, "Now let's hear from you. Any more advice?", True))
    acts = A.build_acts(rows, windows(110, write_ratio=0.2), 110,
                        {"lang": "en", "dual": {}})
    assert acts_at(acts, 40) == A.DISCUSS, acts
    assert acts_at(acts, 95) == A.LECTURE, acts

    # “work in pairs”双人合作（长时间静默做任务）判小组讨论而非其他待核
    rows = _rows((0, 12, "So you will work in pairs to create two reports.", True),
                 (12, 40, "Reporter A reports the facts, reporter B the strategies.", True),
                 (280, 310, "Now reporters, welcome back! Showtime now.", True))
    acts = A.build_acts(rows, windows(310, write_ratio=0.4), 310,
                        {"lang": "en", "dual": {}})
    assert acts_at(acts, 150) == A.DISCUSS, acts

    # “come here / showtime”上台汇报：学生发言被 ASR 切成碎段也不能判讨论
    rows = _rows((0, 10, "Showtime now. Who wants to go first? Come here please.", True))
    t = 12
    for _ in range(16):
        rows.append([t, t + 4, "Breaking news, a wildfire happened.", False, -1, -1])
        t += 6
    rows.append([120, 150, "Thank you reporters. You can come back.", True, -1, -1])
    acts = A.build_acts(rows, windows(150), 150, {"lang": "en", "dual": {}})
    assert acts_at(acts, 60) == A.STAGE, acts

    # “check in groups”短讨论能检出，且先验不拖尾到后面的问答
    rows = _rows((0, 8, "Alright, you have 30 seconds to check in groups.", True),
                 (35, 90, "Now class, how about the first one? This boy?", True),
                 (90, 100, "We recovered lakes from farmland.", False),
                 (100, 140, "That's right. And the second one?", True))
    acts = A.build_acts(rows, windows(140, write_ratio=0.2), 140,
                        {"lang": "en", "dual": {}})
    assert acts_at(acts, 20) == A.DISCUSS, acts
    assert acts_at(acts, 120) == A.LECTURE, acts
    print("ok english_real_lesson")


def test_student_labeled_strong_instruction_rescue():
    # 声纹把教师指令段误标学生：强指令模式仍应抽出事件
    rows = [[0, 5, "下面我们看这道题。", True],
            [5, 9, "请同学们小组讨论三分钟。", False],
            [9, 60, "我觉得应该这样算。", False],
            [60, 66, "老师，小组讨论完了吗？", False]]
    events = A.extract_instruction_events(rows, {}, 'zh')
    starts = [e for e in events if e['kind'] == 'start']
    assert len(starts) == 1 and starts[0]['act'] == A.DISCUSS, events
    assert starts[0]['strength'] < 1.5  # 救援事件强度打折


def test_boundary_snapping():
    # 活动边界应吸附到指令结束时刻，而非停在 5 秒网格
    rows = [[0, 20, "我们先复习一下上节课的内容，函数的定义域和值域。", True],
            [20, 23, "请同学们小组讨论三分钟。", True],
            [23, 40, "我觉得选A。", False],
            [40, 55, "不对，应该选B，你看这里。", False],
            [55, 70, "嗯，那我们再算一遍。", False]]
    meta = {'lang': 'zh', 'dual': {}}
    acts = A.build_acts(rows, [], 70, meta)
    disc = [a for a in acts if a[2] == A.DISCUSS]
    assert disc, acts
    assert abs(disc[0][0] - 23) <= 1.0, acts


def test_more_instruction_phrasing():
    cases = [
        ("下面听写生词，准备好听写本。", A.TEST),
        ("给大家两分钟背诵这段课文。", A.SELF),
        ("我们分小组做实验，记录数据。", A.DISCUSS),
        ("接下来角色扮演课文对话。", A.DISCUSS),
    ]
    for text, act in cases:
        rows = [[0, 6, text, True], [6, 120, "嗯。", False]]
        events = A.extract_instruction_events(rows, {}, 'zh')
        starts = [e for e in events if e['kind'] == 'start']
        assert starts and starts[0]['act'] == act, (text, events)
    assert A._parse_duration("讨论半分钟", 'zh') == 30
    assert A._parse_duration("给你们一分半", 'zh') == 90


def test_acoustic_murmur_discussion():
    # 无明确指令、ASR 转不出学生的话，但声学上有持续中低能量嗡嗡声
    # （多人低声交谈）→ 应判小组讨论；无声学证据时同一转写不判讨论。
    rows = [[0, 20, "我们来看这道题", True, -1, -1],
            [160, 180, "好我们来看答案", True, -1, -1]]
    acoustic = []
    for i in range(36):
        t = i * 5
        if 25 <= t < 155:
            acoustic.append({"t0": float(t), "active_ratio": 0.85,
                             "murmur_ratio": 0.8, "loud_ratio": 0.05,
                             "level_rel": 0.2})
        else:
            acoustic.append({"t0": float(t), "active_ratio": 0.1,
                             "murmur_ratio": 0.05, "loud_ratio": 0.0,
                             "level_rel": 0.02})
    meta = {"lang": "zh", "dual": {}, "acoustic": acoustic}
    acts = A.build_acts(rows, windows(180, write_ratio=0.3), 180, meta)
    check_coverage(acts, 180)
    assert acts_at(acts, 90) == A.DISCUSS, acts
    assert meta["activity_windows"][18]["murmur_excess"] > 0.5, meta
    acts2 = A.build_acts(rows, windows(180, write_ratio=0.3), 180,
                         {"lang": "zh", "dual": {}})
    assert acts_at(acts2, 90) != A.DISCUSS, acts2
    print("ok acoustic_murmur")


def test_distinct_student_speakers():
    # 学生轮替发言：3 名不同学生 → 讨论；同一名学生持续讲 → 上台。
    rows = [[0, 10, "我们来看这道题", True, -1, -1]]
    t = 12
    for i in range(12):
        rows.append([t, t + 9, "我觉得这道题应该这样解", False, -1, -1])
        t += 10
    rows.append([140, 160, "好我们总结一下", True, -1, -1])
    multi = [-1] + [i % 3 for i in range(12)] + [-1]
    acts = A.build_acts(rows, windows(160), 160,
                        {"lang": "zh", "dual": {}, "student_speakers": multi})
    assert acts_at(acts, 70) == A.DISCUSS, acts
    single = [-1] + [0] * 12 + [-1]
    acts = A.build_acts(rows, windows(160), 160,
                        {"lang": "zh", "dual": {}, "student_speakers": single})
    assert acts_at(acts, 70) == A.STAGE, acts
    print("ok distinct_speakers")


def test_llm_evidence_and_merge():
    rows = [[20, 30, "现在小组讨论三分钟，同桌交流一下", True, -1, -1],
            [200, 210, "我们来看下一题", True, -1, -1]]
    raw = ('[{"start": 20, "end": 30, "activity": "小组讨论", "kind": "start",'
           ' "expected_seconds": 180, "confidence": 0.9,'
           ' "evidence": "现在小组讨论三分钟"},'
           ' {"start": 100, "end": 110, "activity": "随堂测试", "kind": "start",'
           ' "confidence": 0.95, "evidence": "现在开始随堂测试不许说话"}]')
    events = A._parse_llm_events(raw, 300, rows=rows)
    # 第二条证据在转写里不存在（幻觉指令）→ 丢弃
    assert len(events) == 1 and events[0]["act"] == A.DISCUSS, events
    # 合并取并集：规则独有开始指令保留，重复事件互证加成，
    # LLM 独有事件强度封顶
    rule = [{"start": 20, "end": 30, "act": A.DISCUSS, "kind": "start",
             "strength": 1.5, "expected": 180, "text": "小组讨论",
             "queued_from": None},
            {"start": 200, "end": 210, "act": A.SELF, "kind": "start",
             "strength": 1.2, "expected": None, "text": "自己看",
             "queued_from": None}]
    llm = [{"start": 24, "end": 32, "act": A.DISCUSS, "kind": "start",
            "strength": 1.4, "expected": 180, "text": "小组讨论三分钟",
            "queued_from": None},
           {"start": 260, "end": 268, "act": A.STAGE, "kind": "start",
            "strength": 1.6, "expected": None, "text": "上台分享",
            "queued_from": None}]
    merged, source = A._merge_events(rule, llm)
    assert source == "llm+rules" and len(merged) == 3, merged
    assert merged[0]["strength"] == 1.6, merged          # 互证加成封顶
    assert any(e["act"] == A.SELF for e in merged), merged  # 规则独有保留
    stage = [e for e in merged if e["act"] == A.STAGE][0]
    assert stage["strength"] == 1.25, merged            # LLM 独有封顶
    print("ok llm_evidence_merge")


def test_podium_tracking_stage():
    # 学生持续发言但无指令、画面无讲台区人数：单靠语音证据 ambiguous；
    # 人物追踪确认学生轨迹进入讲台区后应判上台分享。
    rows = [[0, 10, "我们来看这道题", True, -1, -1]]
    t = 12
    for i in range(12):
        rows.append([t, t + 9, "我觉得这道题应该这样解", False, -1, -1])
        t += 10
    rows.append([140, 160, "好我们总结一下", True, -1, -1])
    wins = windows(160)
    for w in wins:
        if 10 <= w["t0"] < 135:
            w["podium_student"] = 1
    acts = A.build_acts(rows, wins, 160, {"lang": "zh", "dual": {}})
    assert acts_at(acts, 70) == A.STAGE, acts
    assert any("学生轨迹进入讲台区" in a[3] for a in acts), acts
    print("ok podium_tracking")


def test_ollama_auto_probe_and_chunks():
    """本机 Ollama gemma4:e4b 自动探测 + 分块抽取 + 重叠去重；
    探测不到/关闭时回退 None 不报错。"""
    import io, json as _json
    rows = [[10, 16, "前后左右凑一凑，把想法碰一碰", True, -1, -1, []],
            [700, 706, "都停下来，看黑板", True, -1, -1, []]]
    calls = []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else req
        calls.append(url)
        if url.endswith("/api/tags"):
            return _Resp(_json.dumps(
                {"models": [{"name": "gemma4:e4b"}]}).encode())
        body = _json.loads(req.data.decode())
        assert body["think"] is False and body["options"]["temperature"] == 0
        assert body["format"]["required"] == ["events"]
        # 两块都返回同一条讨论事件（模拟重叠区重复抽取）+ 结束事件
        content = _json.dumps({"events": [
            {"start": 10, "end": 16, "activity": "小组讨论",
             "kind": "start", "expected_seconds": 300,
             "confidence": 0.9, "evidence": "前后左右凑一凑，把想法碰一碰"},
            {"start": 700, "end": 706, "activity": "小组讨论",
             "kind": "end", "expected_seconds": None,
             "confidence": 0.9, "evidence": "都停下来，看黑板"}]},
            ensure_ascii=False)
        return _Resp(_json.dumps(
            {"message": {"content": content}}).encode())

    orig = A.urllib.request.urlopen
    A.urllib.request.urlopen = fake_urlopen
    try:
        meta = {}
        events = A._llm_events(rows, 1200, meta)
    finally:
        A.urllib.request.urlopen = orig
    assert events is not None and len(events) == 2, events
    assert meta["llm"]["model"] == "gemma4:e4b"
    assert meta["llm"]["chunks"] == 2 and meta["llm"]["events"] == 2

    # 关闭开关：不探测直接回退
    import os
    os.environ["CLASSROOM_OLLAMA"] = "0"
    try:
        assert A._llm_events(rows, 1200, {}) is None
    finally:
        del os.environ["CLASSROOM_OLLAMA"]
    print("ok ollama_probe_chunks")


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
    test_lecture_mentions_not_activities()
    test_activity_tail_not_swallow_review()
    test_weak_mention_not_hijack()
    test_real_phrasing_and_asr_typos()
    test_choral_reading_not_stage()
    test_english_real_lesson_phrasing()
    test_student_labeled_strong_instruction_rescue()
    test_boundary_snapping()
    test_more_instruction_phrasing()
    test_acoustic_murmur_discussion()
    test_distinct_student_speakers()
    test_llm_evidence_and_merge()
    test_podium_tracking_stage()
    test_ollama_auto_probe_and_chunks()
    print("ALL PASS")
