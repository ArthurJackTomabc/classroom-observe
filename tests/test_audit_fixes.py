"""全代码审查修复的回归测试。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import activity as A, fuse, vision


def test_rescue_cluster_not_lect():
    # 学生汇报段段含“我们/然后/就是”(LECT)，不得整簇回捞为教师
    segs = [[i * 10, i * 10 + 8, "我们然后就是这样做的"] for i in range(4)]
    clusters = [1, 1, 1, 1]
    rows, meta = fuse.tag_rows(segs, clusters, None, lang='zh',
                               speaker_info={'backend': 'campp',
                                             'teacher_ratio': 0.9})
    assert not any(r[3] for r in rows), rows


def test_handup_not_in_teacher_zone():
    # 头 y=400、举手腕 y=250、zone=320：举手学生不被划进讲台区
    p = np.zeros((17, 3), dtype=np.float32)
    for i, x, y in [(0, 40, 400), (5, 30, 430), (6, 50, 430), (7, 25, 380),
                    (8, 55, 470), (9, 20, 250), (10, 50, 500),
                    (11, 30, 510), (12, 50, 510)]:
        p[i] = [x, y, 0.9]
    st = vision._frame_stats(p[None], zone_y=320)
    assert st['n_student'] == 1 and st['handup'] == 1, st
    assert st['n_teacher_zone'] == 0


def test_duration_clamp():
    assert A._parse_duration("一百分钟后我们再看", 'zh') == 1800
    assert A._parse_duration("讨论三分钟", 'zh') == 180


def test_llm_parse_bad_types():
    raw = ('[{"start":0,"end":5,"activity":"小组讨论","kind":"start",'
           '"confidence":"high","expected_seconds":"3分钟","evidence":"讨论"}]')
    events = A._parse_llm_events(raw, 600)
    assert len(events) == 1 and events[0]['expected'] is None


def test_same_utterance_cancel():
    rows = [[0, 6, "小组讨论三分钟，时间到。", True],
            [6, 300, "我们来看这道题。", True]]
    events = A.extract_instruction_events(rows, {}, 'zh')
    starts = [e for e in events if e['kind'] == 'start']
    assert not starts, events


def test_build_placeholder_guard():
    import build_report
    orig = build_report._TEMPLATE_CACHE
    build_report._TEMPLATE_CACHE = "<html>no placeholder</html>"
    try:
        try:
            build_report.build({"online_id": "abc123"})
            raise AssertionError("应抛错")
        except RuntimeError:
            pass
    finally:
        build_report._TEMPLATE_CACHE = orig


if __name__ == '__main__':
    test_rescue_cluster_not_lect()
    test_handup_not_in_teacher_zone()
    test_duration_clamp()
    test_llm_parse_bad_types()
    test_same_utterance_cancel()
    test_build_placeholder_guard()
    print('ALL PASS')
