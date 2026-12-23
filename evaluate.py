# -*- coding: utf-8 -*-
"""活动识别评估 CLI：原始预测 vs 人工修订。

用法：
  python evaluate.py                      # 评估 data/reports/ 下全部已修订报告
  python evaluate.py data/reports/a.json data/reports/b.json
  python evaluate.py --json eval.json     # 同时把结构化结果写到 eval.json
  python evaluate.py --include-unrevised  # 未修订报告也计入（默认不计：
                                          # 没改过不等于预测全对）

在报告页把活动段改对并保存后，这里就能按课和汇总给出每类活动的
精确率/召回率/F1、边界误差和主要混淆方向，用来验收每次优化。
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from pipeline import evaluate as E


def main(argv):
    include_unrevised = '--include-unrevised' in argv
    json_out = None
    paths = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--json' and i + 1 < len(argv):
            json_out = argv[i + 1]
            i += 2
        elif a.startswith('--'):
            i += 1
        else:
            paths.append(a)
            i += 1
    if not paths:
        root = os.path.abspath(os.path.dirname(__file__))
        paths = sorted(glob.glob(os.path.join(root, 'data', 'reports', '*.json')))
    results, skipped = [], 0
    for p in paths:
        try:
            with open(p, encoding='utf-8') as f:
                payload = json.load(f)
        except Exception as e:
            print(f"跳过 {p}：{e}")
            skipped += 1
            continue
        r = E.evaluate_report(payload, include_unrevised=include_unrevised)
        if r is None:
            skipped += 1
        else:
            results.append(r)
    if not results:
        print(f"没有可评估的报告（共 {len(paths)} 份，跳过 {skipped} 份）。")
        print("需要在报告页修订活动段并保存后，原始预测与修订的差异才能评估；"
              "旧报告没有原始预测留存，重新分析后生成的报告才有。")
        return 1
    agg = E.aggregate(results)
    print(E.format_report(results, agg))
    if skipped:
        print(f"\n（跳过 {skipped} 份未修订或无原始预测的报告）")
    if json_out:
        out = {'aggregate': agg,
               'lessons': [{'name': r['name'], 'dur': r['dur'], 'diff': r['diff'],
                            'boundary_errors': r['boundary_errors']}
                           for r in results]}
        with open(json_out, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"结构化结果已写到 {json_out}")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
