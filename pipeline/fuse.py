# -*- coding: utf-8 -*-
"""融合：ASR + 第二引擎交叉验证 + 说话人聚类 + 画面指标 → payload（对齐 codex 版格式）。

rows: [start, end, text, is_teacher, q_idx, lang_idx]   q∈{-1,5,6} lang∈{-1,7..12}
acts: [start, end, act_idx, reason]                     act∈{0,1,2,3,4,13}
labels: 14 类，与 codex 版页面索引完全一致。
双引擎：关键词/活动判定在 whisper 与 Paraformer 两份文本上取并集，展示文本保留 whisper
（带标点）；meta={'lang','dual','agree'} 记录语言与一致率。

v3 改进（师生与活动误判）：
- 声纹可信（CAM++ 且教师占比 ≥0.55）时关闭激进的文本回捞，只保留强口吻兜底；
  log-mel 回退时保留 v2 回捞。修复“教师声纹被聚类错分后又被文本规则乱补”的叠加误差。
- 提问/用语判定只看主引擎文本 + 双引擎一致的部分：Paraformer 幻觉词不再单独触发标签。
- 活动判定用学生区比例（vision v3 的 write_ratio/handup_ratio 分母已剔除教师），
  小组讨论需讨论指令或高学生碎语占比，自主学习需持续伏案。
"""
import difflib
import re

import numpy as np

LABELS = ['教师授课', '上台分享', '自主学习', '小组讨论', '随堂测试', '非探究式',
          '探究式', '引导相关', '感受相关', '鼓励语', '评价相关', '一般提问',
          '问候语', '其他待核']
ACT_NAME = {0: '教师授课', 1: '上台分享', 2: '自主学习', 3: '小组讨论',
            4: '随堂测试', 13: '其他待核'}

# ---------------- 中文词表 ----------------
ZH = dict(
    GEN_Q=['？', '?', '吗', '呢', '什么', '哪', '多少', '几', '谁', '是不是', '能不能', '对不对',
           '有没有', '会不会', '可不可以', '行不行', '对吗', '是吗'],
    EXPL=['为什么', '怎么', '如何', '怎样', '猜想', '比较', '区别', '理由', '规律', '发现',
          '验证', '思路', '办法', '方法', '如果', '体会', '说说你的', '说说看', '谈谈', '你来讲',
          '你想', '凭什么', '依据', '归纳', '总结一下', '有没有什么', '有没有发现',
          '有什么', '有什么不同', '有什么发现', '有什么规律', '有什么办法', '你觉得呢',
          '你认为呢', '你怎么看', '说说', '讲讲', '解释一下', '说明一下', '分析一下'],
    GREET=['同学们好', '上课', '起立', '请坐', '下课', '再见', '大家好', '早上好', '下午好'],
    PRAISE=['真棒', '很好', '太棒', '不错', '厉害', '掌声', '鼓掌', '聪明', '好极了', '表扬',
            '非常好', '特别好', '回答得好', '说得好', '完美', '出色', '加油'],
    EVAL=['回答', '正确', '不对', '答案', '说得', '判断', '得分', '总结', '对了', '错了',
          '完全正确', '基本正确', '再想想', '不对哦'],
    GUIDE=['想一想', '我们', '大家', '试试', '观察', '接着', '接下来', '请看', '注意',
           '讨论', '首先', '然后', '一起', '跟我', '看一看', '想想', '猜一猜', '提示'],
    FEEL=['感觉', '觉得', '体会', '感受', '有趣', '有意思', '好玩', '开心', '喜欢',
          '不喜欢', '难不难', '容易吗', '简单吗', '有什么感受', '什么感觉'],
    TASK=['练习', '完成', '做一做', '独立', '写一写', '算一算', '做一下', '做题',
          '自己做', '独立完成', '写下来', '算出来', '试着做', '动手做'],
    DISCUSS=['讨论', '同桌', '交流', '商量', '小组', '两个人', '前后桌', '互相', '四个人',
             '同桌之间', '小组之间', '说一说', '聊一聊'],
    STAGE=['上台', '黑板', '板演', '给大家讲', '讲一讲', '来给大家', '展示', '示范', '你来当', '请你讲',
           '到前面', '前面来', '黑板上', '写到黑板', '上来写', '请你上来'],
    T_STRONG=['同学们', '请大家', '请同学们', '本节课', '学习目标', '请坐', '举手', '学案', '作业本',
              '回答一下', '思考一下', '想一想', '交流一下', '强调一下', '起来回答', '先能起来',
              '你来说说', '你来讲', '你想想', '你能举出', '举个', '讨论一下', '给我', '听懂',
              '没问题吧', '清楚了吗', '记下来', '来 第一个', '我们一起', '一起来看',
              '安静', '坐好', '看黑板', '跟我读', '大家一起'],
    T_SOFT=['我们', '那么', '也就是说', '接下来', '对吧', '是不是啊'],
    LECT=['我们', '那么', '所以', '然后', '就是', '也就是说', '函数', '单调', '图象', '图像',
          '性质', '定义域', '值域', '解析式'],
)
# ---------------- 英文词表 ----------------
EN = dict(
    GEN_Q=['?', 'what', 'why', 'how', 'when', 'where', 'which', 'who', 'whose',
           'can you', 'could you', 'would you', 'do you', 'does it', 'did you',
           'is it', 'are there', 'is there', 'any questions', 'right?',
           'anyone', 'anybody', 'shall we'],
    EXPL=['why', 'how', 'what do you think', 'explain', 'compare', 'reason', 'conclude',
          'summarize', 'any ideas', 'tell me', 'find out', 'figure out', 'in your own words',
          'what happens if', 'can you describe', 'what if', 'do you agree', 'can you explain',
          'justify', 'prove', 'derive', 'what makes', 'how come', 'what causes'],
    GREET=['good morning', 'good afternoon', 'hello everyone', 'class begins', 'sit down',
           'goodbye', 'see you next', 'hello class'],
    PRAISE=['well done', 'good job', 'excellent', 'wonderful', 'perfect', 'clap', 'bravo',
            'very good', 'great job', 'nice work', 'amazing'],
    EVAL=['correct', 'wrong', 'your answer', 'the answer is', 'check your', 'true or false',
          'not quite', 'almost right'],
    GUIDE=['look at', 'think about', "let's", 'pay attention', 'next', 'together',
           'discuss', 'first', 'then', 'notice', 'follow me', 'guess'],
    FEEL=['how do you feel', 'interesting', 'fun', 'enjoy', 'like it', 'easy or hard',
          'how was it', 'what do you think about it'],
    TASK=['practice', 'exercise', 'write down', 'work on', 'complete', 'by yourselves',
          'on your own', 'do number', 'try it yourself'],
    DISCUSS=['discuss', 'talk about', 'pair work', 'group work', 'share with',
             'with your partner', 'work in groups', 'talk to your'],
    STAGE=['come to the front', 'blackboard', 'on the board', 'come up', 'present',
           'demonstrate', 'show us', 'write it on', 'come here and', 'at the front'],
    T_STRONG=['everyone', 'everybody', 'please look', 'open your books', 'take notes',
              'listen to me', 'any volunteers', 'raise your hand', 'sit down', 'quiet',
              'pay attention', 'can anyone', 'who can', 'let me show', 'class,'],
    T_SOFT=['we', 'then', 'so', 'ok', 'okay', 'now'],
    LECT=['we', 'then', 'so', 'because', 'this means', 'remember', 'notice', 'that is'],
)
WORDS = {'zh': ZH, 'en': EN}


def detect_lang(segments):
    """中文课 / 英语课：按转写文本字符构成判断。"""
    t = ''.join(s[2] for s in segments).lower()
    n_zh = sum(1 for ch in t if '一' <= ch <= '鿿')
    n_en = sum(1 for ch in t if ch.isascii() and ch.isalpha())
    return 'en' if n_en > n_zh * 2 else 'zh'


# ---------------- 匹配工具（英文词边界 / 中文子串） ----------------

def _hit(text_low, words, lang):
    if lang == 'en':
        # 字母数字/连字符边界：避免 'present' 前缀命中 'present-positive' 复合词
        return any(re.search(r'(?<![a-z0-9-])' + re.escape(w) + r'(?![a-z0-9-])',
                             text_low) for w in words)
    return any(w in text_low for w in words)


def _count_hits(text_low, words, lang):
    if lang == 'en':
        return sum(1 for w in words if re.search(
            r'(?<![a-z0-9-])' + re.escape(w) + r'(?![a-z0-9-])', text_low))
    return sum(1 for w in words if w in text_low)


def _tag_language(t1, t2, W, lang):
    """教师段 → 用语标签 idx（7/8/9/10/11），未命中 -1。双引擎文本并集，按命中数计分。

    v1 固定优先级（问候>鼓励>评价>引导）导致长段只要含问候词就判问候；
    v2 按命中数取最大，平局时鼓励/评价优先、引导最后（引导词最泛）。
    """
    both = (t1 + ' ' + t2).lower()
    if not both.strip():
        return -1
    scored = []
    for idx, key in ((11, 'GREET'), (9, 'PRAISE'), (10, 'EVAL'), (7, 'GUIDE'), (8, 'FEEL')):
        scored.append((idx, _count_hits(both, W[key], lang)))
    best_idx, best_n = max(scored, key=lambda p: (p[1], _tie_break(p[0])))
    return best_idx if best_n > 0 else -1


def _tie_break(idx):
    # 平局优先级：鼓励(9) > 评价(10) > 问候(11) > 感受(8) > 引导(7)
    return {9: 5, 10: 4, 11: 3, 8: 2, 7: 1}.get(idx, 0)


def _tag_question(t1, t2, W, lang):
    """教师疑问段 → 5 非探究式 / 6 探究式，未命中 -1。双引擎文本并集。"""
    for t in (t1, t2):
        low = t.lower()
        if not low.strip():
            continue
        if '？' in low or '?' in low or _hit(low, W['GEN_Q'], lang):
            if _hit(low, W['EXPL'], lang):
                return 6
            return 5
    return -1


def tag_rows(segments, clusters, dual=None, lang=None, speaker_info=None):
    """ASR 段 + 说话人簇号 (+第二引擎文本) → rows, meta。教师簇=0（speaker 已重映射）。

    speaker_info: assign_speakers_ex 的 info；CAM++ 且教师占比高时视为可信声纹，
    关闭激进的文本回捞（v2 回捞会把学生齐读/回答误标成教师）。
    """
    lang = lang or detect_lang(segments)
    W = WORDS[lang]
    rows = []
    for i, ((a, b, text), cl) in enumerate(zip(segments, clusters)):
        is_teacher = (cl == 0)
        t2 = (dual[i] if isinstance(dual, list) else (dual.get(i) if dual else None)) if dual else ''
        if isinstance(t2, dict):
            t2 = t2.get('text', '')
        q = _tag_question(text, t2 or '', W, lang) if is_teacher else -1
        lg = _tag_language(text, t2 or '', W, lang) if is_teacher else -1
        rows.append([round(a, 2), round(b, 2), text, is_teacher, q, lg])
    trust = bool(speaker_info and speaker_info.get('backend') == 'campp'
                 and (speaker_info.get('teacher_ratio') or 0) >= 0.55)
    _rescue_cluster(rows, clusters, lang, dual)
    agree = _rescue_teacher(rows, lang, dual, trust_voiceprint=trust)
    n_t = sum(1 for r in rows if r[3])
    meta = {'lang': lang,
            'dual': {i: (dual[i]['text'] if isinstance(dual[i], dict) else dual[i])
                     for i in range(len(dual))} if dual else {},
            'agree': agree,
            'n_teacher': n_t,
            'n_student': len(rows) - n_t,
            'voiceprint_trusted': trust,
            'speaker_unknown': [i for i, cl in enumerate(clusters) if cl == -1]}
    return rows, meta


def _dual_texts(rows, dual, i):
    """第 i 段的两引擎文本（dual 兼容 list / dict）。"""
    if dual is None:
        return rows[i][2], ''
    t2 = dual[i] if isinstance(dual, list) else dual.get(i) or dual.get(str(i)) or ''
    if isinstance(t2, dict):
        t2 = t2.get('text', '')
    return rows[i][2], t2


def _rescue_cluster(rows, clusters, lang, dual):
    """簇级回捞：声纹把同一教师拆成多簇时，非教师簇若大比例含教师口吻/讲解
    特征（≥50% 且 ≥3 段），整簇回捞为教师。比逐段回捞更稳，短片段也适用。
    学生齐读簇偶含“我们”但达不到半数讲解特征，不会被误捞。
    """
    W = WORDS[lang]
    from collections import defaultdict
    groups = defaultdict(list)
    for i, cl in enumerate(clusters):
        if cl not in (0, -1):
            groups[cl].append(i)
    for cl, idxs in groups.items():
        if len(idxs) < 3:
            continue
        n_t = 0
        for i in idxs:
            t1, t2 = _dual_texts(rows, dual, i)
            both = (t1 + ' ' + t2).lower()
            if (_hit(both, W['T_STRONG'], lang) or _hit(both, W['LECT'], lang)
                    or (_hit(both, W['T_SOFT'], lang) and len(both) >= 14)):
                n_t += 1
        if n_t >= 3 and n_t / len(idxs) >= 0.5:
            for i in idxs:
                rows[i][3] = True
                t1, t2 = _dual_texts(rows, dual, i)
                rows[i][4] = _tag_question(t1, t2, W, lang)
                rows[i][5] = _tag_language(t1, t2, W, lang)


def _rescue_teacher(rows, lang, dual, trust_voiceprint=False):
    """声纹误归纠偏：教师口吻的学生段回捞为教师（双引擎文本特征兜底），重算标签。

    trust_voiceprint=True（CAM++ 且教师占比高）时只做单段强口吻回捞，
    不做 T_SOFT/长块回捞——声纹可信时这些规则弊大于利（学生齐读“我们…”会被误捞）。
    """
    W = WORDS[lang]
    stu = [i for i, r in enumerate(rows) if not r[3]]
    marks = set()
    for i in stu:
        t1, t2 = _dual_texts(rows, dual, i)
        both = (t1 + ' ' + t2).lower()
        if _hit(both, W['T_STRONG'], lang):
            marks.add(i)
        elif not trust_voiceprint and _hit(both, W['T_SOFT'], lang) and len(both) >= 14:
            marks.add(i)
    if not trust_voiceprint:
        # 相邻学生段拼块，长块含讲解特征 → 整块回捞（教师独白被误归的典型形态）
        blocks, cur = [], None
        for i in stu:
            if cur and rows[i][0] - cur[1] < 2:
                cur[1] = rows[i][1]
                cur[2].append(i)
            else:
                if cur:
                    blocks.append(cur)
                cur = [rows[i][0], rows[i][1], [i]]
        if cur:
            blocks.append(cur)
        for b in blocks:
            n_lect = sum(_hit((_dual_texts(rows, dual, i)[0] + _dual_texts(rows, dual, i)[1]).lower(),
                              W['LECT'], lang) for i in b[2])
            if (b[1] - b[0]) >= 6 and n_lect >= 2:
                marks.update(b[2])
    for i in range(len(rows)):
        if not rows[i][3] and i in marks:
            rows[i][3] = True
            t1, t2 = _dual_texts(rows, dual, i)
            rows[i][4] = _tag_question(t1, t2, W, lang)
            rows[i][5] = _tag_language(t1, t2, W, lang)
    # 一致率（教师段两引擎文本相似度均值，无 dual 返回 None）
    if not dual:
        return None
    sims = []
    for i, r in enumerate(rows):
        if not r[3]:
            continue
        _, t2 = _dual_texts(rows, dual, i)
        if t2:
            sims.append(difflib.SequenceMatcher(None, r[2], t2).ratio())
    return round(sum(sims) / len(sims), 3) if sims else None


def _win_stat(windows, a, b):
    """[a,b) 区间的画面聚合特征（绝对数 + 相对比例）。"""
    ws = [w for w in windows if a - 2 <= w['t0'] < b]
    if not ws:
        return dict(handup=0, write=0, hip_shift=0.0, cut=1.0, n=0,
                    handup_ratio=0.0, write_ratio=0.0)
    hips = [w['hip_shift'] for w in ws if w['hip_shift'] is not None]
    hand_ratios = [w.get('handup_ratio', w['handup'] / max(w['n'], 1)) for w in ws]
    write_ratios = [w.get('write_ratio', w['write'] / max(w['n'], 1)) for w in ws]
    return dict(
        handup=max(w['handup'] for w in ws),
        write=int(np.median([w['write'] for w in ws])),
        hip_shift=float(np.median(hips)) if hips else 0.0,
        cut=min((w['cut'] for w in ws), default=1.0),
        n=int(np.median([w.get('n_student', w['n']) for w in ws])),
        handup_ratio=float(np.median(hand_ratios)) if hand_ratios else 0.0,
        write_ratio=float(np.median(write_ratios)) if write_ratios else 0.0,
    )


def _assign_gap(w, stu_ratio, longest_stu, prev_text, seg_dur, stu_rows, W, lang,
                next_text='', single_longest=0.0, recent_text=''):
    """静默/学生间隙 → 活动标签。

    longest_stu: 连续学生发言块时长（间隔<2s 合并）；single_longest: 最长单段。
    recent_text: 间隙前教师最近一句（讨论/上台指令只看最近一句，避免旧指令残留误判）。
    口径：座位回答计入教师授课（全班问答）；上台分享需上台指令+长单段或长时间无语音起立；
    小组讨论需讨论任务指令或多人碎语。画面用比例（班级人数/机位无关）。
    """
    ctx = (prev_text + ' ' + next_text).lower()
    rctx = (recent_text + ' ' + next_text).lower()
    # 随堂测试：练习指令 + 大量伏案（比例优先，绝对数兜底兼容老 vision）
    if (w['write_ratio'] >= 0.35 or w['write'] >= 10) and _hit(ctx, W['TASK'], lang):
        return 4
    # 小组讨论优先于上台分享：明确讨论指令（最近一句）+ 多人碎语
    if stu_ratio > 0.35 and (_hit(rctx, W['DISCUSS'], lang)
                             or (len(stu_rows) >= 6 and longest_stu < 10)):
        return 3
    # 上台分享：明确上台指令（最近一句）+ 连续学生语流（呈现常被 VAD 切成多段，用块时长）；
    # 或无指令但长单段 + 几乎无学生语音的起立特征。
    # 讨论的多人碎语虽也成块，但其最近指令是 DISCUSS，已在上一分支判为小组讨论。
    if _hit(rctx, W['STAGE'], lang) and longest_stu >= 10:
        return 1
    if single_longest >= 10 and stu_ratio <= 0.1 and seg_dur >= 20:
        return 1
    if (w['hip_shift'] is not None and w['hip_shift'] <= -5
            and stu_ratio <= 0.1 and seg_dur >= 15):
        return 1
    if w['write_ratio'] >= 0.20 or w['write'] >= 4:
        return 2
    if w['handup_ratio'] >= 0.10 or w['handup'] >= 2:
        return 0
    return 13


def _reason(k, a, b, w, rows, stu_rows, stu_ratio, longest_stu):
    if k == 0:
        n_q = sum(1 for r in rows if r[3] and r[4] >= 0 and r[0] >= a and r[1] <= b)
        n_lang = sum(1 for r in rows if r[3] and r[5] >= 0 and r[0] >= a and r[1] <= b)
        s = f'教师连续讲解 {b - a:.0f}s'
        if n_q:
            s += f'，提问 {n_q} 次'
        if n_lang:
            s += f'，教学用语 {n_lang} 处'
        s += f'，画面检出约 {w["n"]} 人'
        if w['handup'] >= 2:
            s += f'，最多 {w["handup"]} 人举手'
        return s
    if k == 1:
        s = ''
        if w['hip_shift'] is not None and w['hip_shift'] <= -5:
            s = f'画面人群起立（髋部上移 {-w["hip_shift"]:.0f}%）'
        if longest_stu >= 8:
            s += (f'，学生连续发言 {longest_stu:.0f}s' if s else f'学生连续发言 {longest_stu:.0f}s')
        return s or '伴随明显起立/走动特征'
    if k == 3:
        return (f'教师停顿 {b - a:.0f}s，学生短句交替发言 {len(stu_rows)} 段'
                f'（占比 {stu_ratio * 100:.0f}%），小组活动特征')
    if k == 4:
        return f'练习指令后教师停顿 {b - a:.0f}s，画面约 {w["write"]} 人伏案书写'
    if k == 2:
        return f'教师停顿 {b - a:.0f}s，画面约 {w["write"]} 人伏案书写，无学生发言'
    return f'长时间未检出主要说话人（{b - a:.0f}s），需回放确认'


def _smooth_acts(acts, dur):
    """活动段平滑 + 全片覆盖：短段并入邻居，空洞补“其他待核”，首尾对齐 [0, dur]。"""
    if not acts:
        return [[0.0, round(dur, 2), 13, '未检出活动段，需回放确认']]
    # 短段（<8s）并入更长的邻居（同标签优先）
    changed = True
    while changed and len(acts) > 1:
        changed = False
        for i, (a, b, k, r) in enumerate(acts):
            if b - a >= 8:
                continue
            left = acts[i - 1] if i > 0 else None
            right = acts[i + 1] if i < len(acts) - 1 else None
            if left and left[2] == k:
                left[1] = b
                del acts[i]
            elif right and right[2] == k:
                right[0] = a
                del acts[i]
            elif left and (not right or (left[1] - left[0]) >= (right[1] - right[0])):
                left[1] = b
                del acts[i]
            elif right:
                right[0] = a
                del acts[i]
            else:
                break
            changed = True
            break
    # 全片覆盖：首尾对齐 + 空洞填 13
    out = []
    if acts[0][0] > 0.5:
        out.append([0.0, round(acts[0][0], 2), 13,
                    f'片头未检出主要活动（{acts[0][0]:.0f}s），需回放确认'])
    for i, act in enumerate(acts):
        if out and act[0] - out[-1][1] > 2:
            out.append([round(out[-1][1], 2), round(act[0], 2), 13,
                        f'该时段未检出主要活动（{act[0] - out[-1][1]:.0f}s），需回放确认'])
        elif out and act[0] > out[-1][1]:
            out[-1][1] = act[0]  # 小空洞并入前段
        out.append(list(act))
    if out[-1][1] < dur - 0.5:
        out.append([round(out[-1][1], 2), round(dur, 2), 13,
                    f'片尾未检出主要活动（{dur - out[-1][1]:.0f}s），需回放确认'])
    else:
        out[-1][1] = round(dur, 2)
    return out


def build_acts(rows, windows, dur, meta=None):
    """教师语音段（授课）+ 静默间隙（画面分派）→ acts（平滑+全覆盖）。"""
    lang = (meta or {}).get('lang') or detect_lang([[0, 0, r[2]] for r in rows])
    W = WORDS[lang]
    dual = (meta or {}).get('dual') or {}
    speak = np.zeros(int(dur) + 2, dtype=bool)
    for a, b, t, is_t, q, l in rows:
        if is_t:
            speak[int(a):int(b) + 1] = True
    n = len(speak)

    # 教师文本时间线（供间隙前后文判定）
    teacher_timeline = []  # (start, end, text)
    for ri, r in enumerate(rows):
        if r[3]:
            t2 = dual.get(str(ri), dual.get(ri, ''))
            teacher_timeline.append((r[0], r[1], r[2] + ' ' + (t2 or '')))

    raw = []
    t = 0.0
    while t < dur:
        i = int(t)
        if i < n and speak[i]:
            a = t
            b = t
            gap = 0
            j = i
            while j < min(n, int(dur) + 1):
                if speak[j]:
                    b = j + 1
                    gap = 0
                else:
                    gap += 1
                    if gap > 4:
                        break
                j += 1
            seg_end = min(b, dur)
            if seg_end - a >= 3:
                raw.append([a, seg_end, 0])
            t = seg_end
        else:
            a = t
            j = i
            while j < min(n, int(dur)) and not speak[j]:
                j += 1
            seg_end = min(j, dur)
            if seg_end <= a:
                seg_end = min(a + 1, dur)
            if seg_end - a >= 5:
                raw.append([a, seg_end, None])
            t = seg_end

    # 相邻同标签合并（间隔 <3s），过滤 <4s 碎段
    merged = []
    for a, b, k in raw:
        if merged and merged[-1][2] == k and a - merged[-1][1] < 3:
            merged[-1][1] = b
        else:
            merged.append([a, b, k])
    merged = [m for m in merged if m[1] - m[0] >= 4]

    acts = []
    for a, b, k in merged:
        w = _win_stat(windows, a, b)
        stu_rows = [r for r in rows if not r[3] and r[0] < b and r[1] > a]
        stu_speech = sum(min(r[1], b) - max(r[0], a) for r in stu_rows)
        stu_ratio = stu_speech / max(b - a, 1e-6)
        # 连续学生发言块（间隔<2s 合并）：上台呈现常被 VAD 切成多段，
        # 用单段最长会漏判“上台分享”
        longest_stu = 0.0
        blk_a = blk_b = None
        for r in sorted(stu_rows, key=lambda r: r[0]):
            ra, rb = max(r[0], a), min(r[1], b)
            if blk_b is not None and ra - blk_b < 2:
                blk_b = max(blk_b, rb)
            else:
                if blk_b is not None:
                    longest_stu = max(longest_stu, blk_b - blk_a)
                blk_a, blk_b = ra, rb
        if blk_b is not None:
            longest_stu = max(longest_stu, blk_b - blk_a)
        single_longest = max((min(r[1], b) - max(r[0], a) for r in stu_rows), default=0.0)
        if k is None:
            prev_list = [(ta, tb, txt) for (ta, tb, txt) in teacher_timeline if tb <= a]
            prev_text = ''.join(txt for (ta, tb, txt) in prev_list)[-320:]
            recent_text = prev_list[-1][2] if prev_list else ''
            next_text = ''.join(txt for (ta, tb, txt) in teacher_timeline if ta >= b)[:320]
            k = _assign_gap(w, stu_ratio, longest_stu, prev_text, b - a, stu_rows,
                            W, lang, next_text, single_longest, recent_text)
        reason = _reason(k, a, b, w, rows, stu_rows, stu_ratio, longest_stu)
        acts.append([round(a, 2), round(b, 2), k, reason])
    return _smooth_acts(acts, dur)


def build_payload(name, dur, rows, acts, video_id, src, meta=None):
    meta = meta or {}
    return {
        'name': name,
        'src': src,
        'dur': round(dur, 2),
        'rows': rows,
        'acts': acts,
        'labels': LABELS,
        'notes': [],
        'title': name.rsplit('.', 1)[0],
        'online_id': video_id,
        'online_version': 0,
        'lang': meta.get('lang', 'zh'),
        'asr_agree': meta.get('agree'),
        'meta': {
            'lang': meta.get('lang', 'zh'),
            'agree': meta.get('agree'),
            'n_teacher': meta.get('n_teacher'),
            'n_student': meta.get('n_student'),
            'speaker_unknown': meta.get('speaker_unknown', []),
            'speaker': meta.get('speaker'),
            'voiceprint_trusted': meta.get('voiceprint_trusted', False),
            'vision': meta.get('vision'),
            'recovered': meta.get('recovered', 0),
        },
    }