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
    n, hand, write, hip, stand, visible = vision._frame_stats(standing[None])
    assert (n, hand, stand, visible) == (1, 1, 1, 1)
    seated = pose()
    seated[13, :2], seated[15, :2] = [70, 70], [70, 110]
    seated[14, :2], seated[16, :2] = [90, 70], [90, 110]
    assert vision._standing_candidate(seated) == (False, True)
    hidden = pose(); hidden[[13, 14, 15, 16], 2] = 0
    assert vision._standing_candidate(hidden) == (False, False)
    low_conf = pose(); low_conf[[9, 10], 2] = 0
    assert vision._frame_stats(low_conf[None])[1] == 0
    assert vision._frame_stats(np.zeros((0,17,3)))[0] == 0


def test_intervals():
    windows = [{'t0': 0, 'handup_raw': 1, 'standing': 0},
               {'t0': 2, 'handup_raw': 2, 'standing': 1},
               {'t0': 4, 'handup_raw': 0, 'standing': 1}]
    events = vision.behavior_events(windows, 5)
    assert events == [
        {'kind':'handup', 'label':'疑似举手', 'start':0, 'end':4, 'peak':2},
        {'kind':'standing', 'label':'疑似站立', 'start':2, 'end':5, 'peak':1}]
    assert vision.behavior_events([], 10) == []



def test_analyze_mock_model():
    import json, tempfile
    from types import SimpleNamespace
    from unittest.mock import patch
    import cv2
    p = pose()
    pred = np.zeros((1, 56, 1), dtype=np.float32)
    pred[0, :5, 0] = [100, 100, 120, 180, .9]
    # 200x200 frame is letterboxed to 960, and keypoints in model coordinates.
    p[:, :2] *= 4.8
    pred[0, 5:, 0] = p.reshape(-1)
    class Session:
        def get_inputs(self): return [SimpleNamespace(name='images', shape=[1, 3, 960, 960])]
        def run(self, outputs, inputs): return [pred]
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(2):
            cv2.imwrite(str(Path(tmp) / f'f{i:06}.jpg'), np.zeros((200,200,3), np.uint8))
        with patch.object(vision, '_session', return_value=(Session(), 'CPU')):
            result = vision.analyze(tmp, 2, str(Path(tmp) / 'result.json'))
        assert result['windows'][0]['legs_visible'] == 1
        assert {e['kind'] for e in result['behavior_events']} == {'standing', 'handup'}
        assert json.loads((Path(tmp) / 'result.json').read_text())['behavior_events']


if __name__ == '__main__':
    test_pose_candidates(); test_intervals(); test_analyze_mock_model(); print('ALL PASS')
