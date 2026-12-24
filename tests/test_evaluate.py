# -*- coding: utf-8 -*-
"""evaluate 单测：原始预测 vs 人工修订的时长加权评估。
运行：python tests/test_evaluate.py"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import evaluate as E


def test_act_diff_and_confusion():
    # 原始：0-60 授课，60-120 自主；修订：60-90 改讨论，90-120 自主不变
    orig = [[0, 60, 0, ''], [60, 120, 2, '']]
    rev = [[0, 60, 0, ''], [60, 90, 3, ''], [90, 120, 2, '']]
    d = E.act_diff(orig, rev, 120)
    assert d['changed_seconds'] == 30, d
    assert d['changed_ratio'] == 0.25, d
    assert d['confusion'] == {'自主学习->小组讨论': 30.0}, d
    print("ok act_diff")


def test_evaluate_report_gating():
    base = {'name': 'a.mp4', 'dur': 120,
            'acts_original': [[0, 120, 0, '']], 'acts': [[0, 120, 0, '']],
            'revision': {'count': 0}}
    # 未修订不计入（没改过 ≠ 预测全对）
    assert E.evaluate_report(base) is None
    assert E.evaluate_report(base, include_unrevised=True) is not None
    # 修订过（哪怕改完与原始相同）计入
    base['revision'] = {'count': 1}
    assert E.evaluate_report(base) is not None
    # 无原始预测（旧报告）不可评估
    assert E.evaluate_report({'dur': 60, 'acts': [[0, 60, 0, '']]}) is None
    print("ok gating")


def test_aggregate_metrics():
    # 两节课：讨论被误判为自主 30s，授课全对
    payloads = [
        {'name': 'a', 'dur': 120, 'revision': {'count': 1},
         'acts_original': [[0, 60, 0, ''], [60, 120, 2, '']],
         'acts': [[0, 60, 0, ''], [60, 90, 3, ''], [90, 120, 2, '']]},
        {'name': 'b', 'dur': 60, 'revision': {'count': 2},
         'acts_original': [[0, 60, 0, '']], 'acts': [[0, 60, 0, '']]},
    ]
    results = [E.evaluate_report(p) for p in payloads]
    agg = E.aggregate(results)
    assert agg['n_lessons'] == 2 and agg['total_seconds'] == 180, agg
    assert abs(agg['accuracy'] - 150 / 180) < 1e-3, agg
    # 自主学习：预测 60s，对 30s → P=0.5；标注 30s 全对 → R=1.0
    assert agg['per_class'][2]['precision'] == 0.5, agg
    assert agg['per_class'][2]['recall'] == 1.0, agg
    # 小组讨论：从未预测 → P=0，R=0
    assert agg['per_class'][3]['precision'] == 0.0, agg
    assert agg['per_class'][3]['recall'] == 0.0, agg
    assert agg['top_confusions'][0]['from'] == '自主学习', agg
    # 边界：原始内部边界 60s，修订边界 60/90 → 距离 0
    assert agg['boundary']['mean'] == 0.0, agg
    text = E.format_report(results, agg)
    assert '小组讨论' in text and '准确率' in text
    print("ok aggregate")


def test_boundary_error():
    orig = [[0, 100, 0, ''], [100, 200, 3, '']]
    rev = [[0, 112, 0, ''], [112, 200, 3, '']]
    assert E.boundary_errors(orig, rev, 200) == [12.0]
    print("ok boundary")


if __name__ == '__main__':
    test_act_diff_and_confusion()
    test_evaluate_report_gating()
    test_aggregate_metrics()
    test_boundary_error()
    print('ALL PASS')
