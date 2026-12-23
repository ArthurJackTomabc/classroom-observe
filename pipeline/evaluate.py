# -*- coding: utf-8 -*-
"""活动识别评估：原始预测 vs 人工修订（标注闭环的度量层）。

报告 payload 里 `acts_original` 是系统原始预测，`acts` 是人工修订后的
当前版本。把修订当作标注真值，按时长（秒）统计：
- 每类活动的精确率 / 召回率 / F1（时长加权，不是段数加权）
- 混淆矩阵（原始标签 → 修订标签的秒数）
- 边界误差：原始边界到最近修订边界的距离分布

没有原始预测或从未修订过的报告不计入评估（未修订 ≠ 预测全对，
可能只是没人看过），除非调用方显式 include_unrevised。
"""
import math

ACT_NAME = {0: '教师授课', 1: '上台分享', 2: '自主学习', 3: '小组讨论',
            4: '随堂测试', 13: '其他待核'}
STATES = [0, 1, 2, 3, 4, 13]


def _clean(acts, dur):
    """校验并规整 acts：[(a,b,k)]，裁剪到 [0,dur]，丢弃非法段。"""
    out = []
    for seg in acts or []:
        try:
            a, b, k = float(seg[0]), float(seg[1]), int(seg[2])
        except (TypeError, ValueError, IndexError):
            continue
        if k not in ACT_NAME or not (math.isfinite(a) and math.isfinite(b)):
            continue
        a, b = max(0.0, a), min(float(dur), b)
        if b > a:
            out.append((a, b, k))
    return sorted(out)


def _label_at(segs, t):
    for a, b, k in segs:
        if a <= t < b:
            return k
    return None


def confusion_seconds(original, revised, dur):
    """{(orig_k, rev_k): 秒数}，按两组边界切分后逐片累计。"""
    orig = _clean(original, dur)
    rev = _clean(revised, dur)
    points = sorted({0.0, float(dur)}
                    | {a for a, _, _ in orig} | {b for _, b, _ in orig}
                    | {a for a, _, _ in rev} | {b for _, b, _ in rev})
    conf = {}
    for a, b in zip(points, points[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2
        ko, kr = _label_at(orig, mid), _label_at(rev, mid)
        if ko is None or kr is None:
            continue
        conf[(ko, kr)] = conf.get((ko, kr), 0.0) + (b - a)
    return conf


def act_diff(original, revised, dur):
    """一次修订的差异摘要（服务端保存修订时落盘，评估时也可复算）。"""
    conf = confusion_seconds(original, revised, dur)
    changed = sum(v for (ko, kr), v in conf.items() if ko != kr)
    total = sum(conf.values())
    return {
        'changed_seconds': round(changed, 2),
        'total_seconds': round(total, 2),
        'changed_ratio': round(changed / total, 4) if total else 0.0,
        'confusion': {f'{ACT_NAME[ko]}->{ACT_NAME[kr]}': round(v, 2)
                      for (ko, kr), v in sorted(conf.items()) if ko != kr},
        'n_segments_original': len(_clean(original, dur)),
        'n_segments_revised': len(_clean(revised, dur)),
    }


def _boundaries(segs):
    return sorted({round(b, 2) for _, b, _ in segs[:-1]})


def boundary_errors(original, revised, dur):
    """原始内部边界到最近修订内部边界的距离（秒）列表。"""
    orig = _clean(original, dur)
    rev = _clean(revised, dur)
    rb = _boundaries(rev)
    if not rb:
        return []
    return [min(abs(x - y) for y in rb) for x in _boundaries(orig)]


def evaluate_report(payload, include_unrevised=False):
    """单份报告 payload → 评估结果 dict；不可评估返回 None 并说明原因。"""
    dur = float(payload.get('dur') or 0)
    original = payload.get('acts_original')
    revised = payload.get('acts')
    if dur <= 0 or not original or not revised:
        return None
    revision = payload.get('revision') or {}
    revised_once = bool(revision.get('count')) or _clean(original, dur) != _clean(revised, dur)
    if not revised_once and not include_unrevised:
        return None
    return {
        'name': payload.get('name') or payload.get('title') or payload.get('online_id') or '?',
        'dur': dur,
        'confusion': confusion_seconds(original, revised, dur),
        'boundary_errors': boundary_errors(original, revised, dur),
        'diff': act_diff(original, revised, dur),
    }


def aggregate(results):
    """多节课结果聚合（时长微平均）→ 每类 P/R/F1、总体准确率、边界统计。"""
    conf = {}
    errors = []
    total_dur = 0.0
    for r in results:
        total_dur += r['dur']
        errors.extend(r['boundary_errors'])
        for key, v in r['confusion'].items():
            conf[key] = conf.get(key, 0.0) + v
    total = sum(conf.values())
    correct = sum(v for (ko, kr), v in conf.items() if ko == kr)
    per_class = {}
    for k in STATES:
        tp = conf.get((k, k), 0.0)
        pred = sum(v for (ko, _), v in conf.items() if ko == k)
        gold = sum(v for (_, kr), v in conf.items() if kr == k)
        if pred == 0 and gold == 0:
            continue
        precision = tp / pred if pred else 0.0
        recall = tp / gold if gold else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall > 0 else 0.0)
        per_class[k] = {'name': ACT_NAME[k], 'precision': round(precision, 4),
                        'recall': round(recall, 4), 'f1': round(f1, 4),
                        'pred_seconds': round(pred, 1),
                        'gold_seconds': round(gold, 1)}
    errors_sorted = sorted(errors)
    boundary = {'n': len(errors)}
    if errors:
        boundary.update({
            'mean': round(sum(errors) / len(errors), 2),
            'median': round(errors_sorted[len(errors) // 2], 2),
            'within_5s': round(sum(1 for e in errors if e <= 5) / len(errors), 4),
            'within_10s': round(sum(1 for e in errors if e <= 10) / len(errors), 4),
        })
    top_confusions = sorted(
        ((ko, kr, v) for (ko, kr), v in conf.items() if ko != kr),
        key=lambda x: -x[2])[:10]
    return {
        'n_lessons': len(results),
        'total_seconds': round(total, 1),
        'accuracy': round(correct / total, 4) if total else 0.0,
        'per_class': per_class,
        'boundary': boundary,
        'top_confusions': [
            {'from': ACT_NAME[ko], 'to': ACT_NAME[kr], 'seconds': round(v, 1)}
            for ko, kr, v in top_confusions],
    }


def format_report(results, agg):
    """人读的评估报告文本。"""
    lines = [f"评估 {agg['n_lessons']} 节课，共 {agg['total_seconds'] / 60:.1f} 分钟，"
             f"时长加权准确率 {agg['accuracy'] * 100:.1f}%"]
    for r in results:
        d = r['diff']
        lines.append(f"- {r['name']}: 修订改动 {d['changed_seconds']:.0f}s"
                     f"（{d['changed_ratio'] * 100:.1f}%）")
    lines.append('')
    lines.append(f"{'活动':<8}{'精确率':>8}{'召回率':>8}{'F1':>8}{'预测分钟':>10}{'标注分钟':>10}")
    for k in STATES:
        pc = agg['per_class'].get(k)
        if not pc:
            continue
        lines.append(f"{pc['name']:<8}{pc['precision'] * 100:>7.1f}%"
                     f"{pc['recall'] * 100:>7.1f}%{pc['f1']:>8.3f}"
                     f"{pc['pred_seconds'] / 60:>10.1f}{pc['gold_seconds'] / 60:>10.1f}")
    b = agg['boundary']
    if b['n']:
        lines.append('')
        lines.append(f"边界误差（{b['n']} 个原始边界）：平均 {b['mean']}s，"
                     f"中位 {b['median']}s，≤5s 占 {b['within_5s'] * 100:.0f}%，"
                     f"≤10s 占 {b['within_10s'] * 100:.0f}%")
    if agg['top_confusions']:
        lines.append('')
        lines.append('主要混淆（原始预测 → 人工修订）：')
        for c in agg['top_confusions']:
            lines.append(f"- {c['from']} → {c['to']}：{c['seconds'] / 60:.1f} 分钟")
    return '\n'.join(lines)
