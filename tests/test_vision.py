"""Synthetic pose tests, no model weights required."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import vision


def pose():
    p = np.zeros((17, 3), dtype=np.float32)
    for i, x, y in [(5,30,30), (6,50,30), (9,30,10), (10,50,50),
                     (11,30,70), (12,50,70), (13,30,110), (14,50,110),
                     (15,30,150), (16,50,150)]:
        p[i] = [x, y, 0.9]
    return p


def test_pose_candidates():
    standing = pose()
    st = vision._frame_stats(standing[None])
    assert (st['n'], st['handup'], st['standing'], st['legs_visible']) == (1, 1, 1, 1)
    seated = pose()
    seated[13, :2], seated[15, :2] = [70, 70], [70, 110]
    seated[14, :2], seated[16, :2] = [90, 70], [90, 110]
    assert vision._standing_candidate(seated) == (False, True)
    hidden = pose(); hidden[[13, 14, 15, 16], 2] = 0
    assert vision._standing_candidate(hidden) == (False, False)
    low_conf = pose(); low_conf[[9, 10], 2] = 0
    assert vision._frame_stats(low_conf[None])['handup'] == 0
    assert vision._frame_stats(np.zeros((0,17,3)))['n'] == 0
    # v3: 讲台区目标不计入学生行为（头部 y=10 < zone=200 → 讲台区）
    st_zone = vision._frame_stats(standing[None], zone_y=200.0)
    assert st_zone['n_teacher_zone'] == 1 and st_zone['handup'] == 0 and st_zone['standing'] == 0
    # 头部 y=10 > zone=5 → 学生区
    st_stu = vision._frame_stats(standing[None], zone_y=5.0)
    assert st_stu['n_student'] == 1 and st_stu['handup'] == 1


def test_intervals():
    windows = [{'t0': 0, 'handup_raw': 1, 'standing': 0, 'standing_raw': 0},
               {'t0': 2, 'handup_raw': 2, 'standing': 2, 'standing_raw': 2},
               {'t0': 4, 'handup_raw': 0, 'standing': 2, 'standing_raw': 2}]
    events = vision.behavior_events(windows, 5)
    # v3: 至少 2 个连续正窗口才成为候选（过滤单窗口毛刺）
    assert events == [
        {'kind':'handup', 'label':'疑似举手', 'start':0, 'end':4, 'peak':2},
        {'kind':'standing', 'label':'疑似站立', 'start':2, 'end':5, 'peak':2}]
    assert vision.behavior_events([], 10) == []
    single = [{'t0': 0, 'handup_raw': 3, 'standing': 0, 'standing_raw': 0},
              {'t0': 2, 'handup_raw': 0, 'standing': 0, 'standing_raw': 0}]
    assert vision.behavior_events(single, 4) == []
    # 单人站立（多为讲台教师）不成为候选；需 ≥2 人
    one_stand = [{'t0': t, 'handup_raw': 0, 'standing': 1, 'standing_raw': 1} for t in (0, 2, 4)]
    assert vision.behavior_events(one_stand, 6) == []



def test_analyze_mock_model():
    import json, tempfile
    from types import SimpleNamespace
    from unittest.mock import patch
    import cv2
    p = pose()
    pred = np.zeros((1, 56, 1), dtype=np.float32)
    pred[0, :5, 0] = [100, 150, 120, 180, .9]
    # 200x200 frame is letterboxed to 960, and keypoints in model coordinates.
    # 人体放在画面下部（学生区），避开讲台区兜底边界（上 32%）。
    p[:, :2] *= 4.8
    p[:, 1] += 300.0
    pred[0, 5:, 0] = p.reshape(-1)
    class Session:
        def get_inputs(self): return [SimpleNamespace(name='images', shape=[1, 3, 960, 960])]
        def run(self, outputs, inputs): return [pred]
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(2):
            cv2.imwrite(str(Path(tmp) / f'f{i:06}.jpg'), np.zeros((200,200,3), np.uint8))
        with patch.object(vision, '_session', return_value=(Session(), 'CPU')), \
             patch.object(vision.C, 'TEACHER_ZONE_Y', 0.1):
            result = vision.analyze(tmp, 2, str(Path(tmp) / 'result.json'))
        assert result['windows'][0]['legs_visible'] == 1
        # 单人：举手候选可触发；站立需 ≥2 人（单人站立多为教师），此处只有举手
        assert {e['kind'] for e in result['behavior_events']} == {'handup'}
        assert json.loads((Path(tmp) / 'result.json').read_text())['behavior_events']


def test_write_pose_two_tier():
    # 坐标系：肩 y=30、髋 y=70，scale=40；腕桌面带 y∈(38,70)
    def make(nose_y, lw_y, rw_y):
        p = pose()
        p[0] = [40, nose_y, 0.9]
        p[9] = [30, lw_y, 0.9]
        p[10] = [50, rw_y, 0.9]
        return vision._person_flags(p)[1]
    assert make(42, 55, 20) == 1   # 明显低头(0.3)+一腕桌面
    assert make(36, 55, 55) == 1   # 轻微低头(0.15)+双腕桌面
    assert make(36, 55, 20) == 0   # 轻微低头+一腕：证据不足
    assert make(28, 55, 55) == 0   # 抬头听讲不算伏案


def _person(cx, cy, height=150, standing=0):
    top = cy - height / 2
    return {'cx': float(cx), 'cy': float(cy), 'top_y': float(top),
            'height': float(height), 'standing': standing,
            'in_zone': top < 320}


def test_track_student_to_podium():
    # 教师在讲台、巡视下台再返回（不误报）；一名学生从座位走到讲台
    # 停留后回座（应检出）；其余学生静坐。
    frames = []
    for t in range(60):
        persons = [_person(700, 720), _person(850, 760), _person(150, 780)]
        if t < 18:
            tcy = 250
        elif t < 23:
            tcy = 250 + (t - 17) * 70   # 教师下台巡视（渐进移动，同一轨迹）
        elif t < 33:
            tcy = 600
        elif t < 38:
            tcy = 600 - (t - 32) * 70   # 教师返回讲台
        else:
            tcy = 250
        persons.append(_person(500, tcy, height=300, standing=1))
        if t < 10:
            persons.append(_person(300, 720))
        elif t < 15:
            persons.append(_person(300, 720 - (t - 9) * 70, standing=1))
        elif t < 40:
            persons.append(_person(300, 300, height=180, standing=1))
        elif t < 45:
            persons.append(_person(300, 300 + (t - 39) * 84, standing=1))
        else:
            persons.append(_person(300, 720))
        frames.append(persons)
    feats, events = vision.track_persons(frames, 1.0, 320, 1000, 60)
    assert len(events) == 1, events
    assert 12 <= events[0]['start'] <= 16, events
    assert 40 <= events[0]['end'] <= 46, events
    assert feats[10]['podium_student'] == 1, feats[10]   # t=20-22 窗口
    assert feats[2]['podium_student'] == 0, feats[2]
    assert sum(f['podium_arrival'] for f in feats) == 1, feats
    print('ok track_podium', events)


def test_track_front_row_standing_no_false_podium():
    # 前排学生起立回答：top_y 擦进讲台区但中心没明显上移 → 不算上台
    frames = []
    for t in range(30):
        persons = [_person(500, 250, height=300, standing=1)]
        if 10 <= t < 20:
            persons.append(_person(300, 460, height=320, standing=1))
        else:
            persons.append(_person(300, 480, height=300))
        frames.append(persons)
    _feats, events = vision.track_persons(frames, 1.0, 320, 1000, 30)
    assert events == [], events
    print('ok track_front_row_no_false')


if __name__ == '__main__':
    test_pose_candidates(); test_write_pose_two_tier(); test_intervals(); test_analyze_mock_model()
    test_track_student_to_podium(); test_track_front_row_standing_no_false_podium()
    print('ALL PASS')
