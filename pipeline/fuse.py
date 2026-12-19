# -*- coding: utf-8 -*-
"""融合：ASR + 第二引擎交叉验证 + 说话人聚类 + 画面指标 → payload（对齐 codex 版格式）。

rows: [start, end, text, is_teacher, q_idx, lang_idx]   q∈{-1,5,6} lang∈{-1,7..12}
acts: [start, end, act_idx, reason]                     act∈{0,1,2,3,4,13}
labels: 14 类，与 codex 版页面索引完全一致。
双引擎：关键词/活动判定在 whisper 与 Paraformer 两份文本上取并集，展示文本保留 whisper
（带标点）；meta={'lang','dual','agree'} 记录语言与一致率。
"""
import difflib

import numpy as np

LABELS = ['教师授课', '上台分享', '自主学习', '小组讨论', '随堂测试', '非探究式',
          '探究式', '引导相关', '感受相关', '鼓励语', '评价相关', '一般提问',
          '问候语', '其他待核']
ACT_NAME = {0: '教师授课', 1: '上台分享', 2: '自主学习', 3: '小组讨论',
            4: '随堂测试', 13: '其他待核'}

# ---------------- 中文词表 ----------------
ZH = dict(
    GEN_Q=['？', '?', '吗', '呢', '什么', '哪', '多少', '几', '谁', '是不是', '能不能', '对不对'],
    EXPL=['为什么', '怎么', '如何', '怎样', '猜想', '比较', '区别', '理由', '规律', '发现',
          '验证', '思路', '办法', '方法', '如果', '体会', '说说你的', '说说看', '谈谈', '你来讲',
          '你想', '凭什么', '依据', '归纳', '总结一下', '有没有什么', '有没有发现'],
    GREET=['同学们好', '上课', '起立', '请坐', '下课', '再见'],
    PRAISE=['真棒', '很好', '太棒', '不错', '厉害', '掌声', '鼓掌', '聪明', '好极了', '表扬'],
    EVAL=['回答', '正确', '不对', '答案', '说得', '判断', '得分', '总结'],
    GUIDE=['想一想', '我们', '大家', '试试', '观察', '接着', '接下来', '请看', '注意',
           '讨论', '首先', '然后', '一起'],
    TASK=['练习', '完成', '做一做', '独立', '写一写', '算一算', '做一下'],
    DISCUSS=['讨论', '同桌', '交流', '商量', '小组', '两个人', '前后桌', '互相', '四个人'],
    STAGE=['上台', '黑板', '板演', '给大家讲', '讲一讲', '来给大家', '展示', '示范', '你来当', '请你讲'],
    T_STRONG=['同学们', '请大家', '请同学们', '本节课', '学习目标', '请坐', '举手', '学案', '作业本',
              '回答一下', '思考一下', '想一想', '交流一下', '强调一下', '起来回答', '先能起来',
              '你来说说', '你来讲', '你想想', '你能举出', '举个', '讨论一下', '给我', '听懂',
              '没问题吧', '清楚了吗', '记下来', '来 第一个', '我们一起', '一起来看'],
    T_SOFT=['我们', '那么', '也就是说', '接下来', '对吧', '是不是啊'],
    LECT=['我们', '那么', '所以', '然后', '就是', '也就是说', '函数', '单调', '图象', '图像',
          '性质', '定义域', '值域', '解析式'],
)
# ---------------- 英文词表 ----------------
EN = dict(
    GEN_Q=['?'],
    EXPL=['why', 'how', 'what do you think', 'explain', 'compare', 'reason', 'conclude',
          'summarize', 'any ideas', 'tell me', 'find out', 'figure out', 'in your own words',
          'what happens if', 'can you describe'],
    GREET=['good morning', 'good afternoon', 'hello everyone', 'class begins', 'sit down',
           'goodbye', 'see you next'],
    PRAISE=['well done', 'good job', 'excellent', 'wonderful', 'perfect', 'clap', 'bravo',
            'very good', 'great job'],
    EVAL=['correct', 'wrong', 'your answer', 'the answer is', 'check your', 'true or false'],
    GUIDE=['look at', 'think about', "let's", 'pay attention', 'next', 'together',
           'discuss', 'first', 'then', 'notice'],
    TASK=['practice', 'exercise', 'write down', 'work on', 'complete', 'by yourselves',
          'on your own', 'do number'],
    DISCUSS=['discuss', 'talk about', 'pair work', 'group work', 'share with',
             'with your partner', 'work in groups', 'talk to your'],
    STAGE=['come to the front', 'blackboard', 'on the board', 'come up', 'present',
           'demonstrate', 'show us', 'write it on', 'come here and'],
    T_STRONG=['everyone', 'everybody', 'please look', 'open your books', 'take notes',
              'listen to me', 'any volunteers', 'raise your hand', 'sit down', 'quiet',
              'pay attention', 'can anyone', 'who can', 'let me show', 'class,'],
    T_SOFT=['we', 'then', 'so ', 'ok ', 'okay', 'now'],
    LECT=['we', 'then', 'so', 'because', 'this means', 'remember', 'notice', 'that is'],
)
WORDS = {'zh': ZH, 'en': EN}


def detect_lang(segments):
    """中文课 / 英语课：按转写文本字符构成判断。"""
    t = ''.join(s[2] for s in segments).lower()
    n_zh = sum(1 for ch in t if '\u4e00' <= ch <= '\u9fff')
    n_en = sum(1 for ch in t if ch.isascii() and ch.isalpha())
    return 'en' if n_en > n_zh * 2 else 'zh'


def _tag_language(t1, t2, W):
    """教师段 → 用语标签 idx（7/8/9/10/11），未命中 -1。双引擎文本并集。"""
    for idx, key in ((11, 'GREET'), (9, 'PRAISE'), (10, 'EVAL'), (7, 'GUIDE')):
        words = W[key]
        for t in (t1, t2):
            low = t.lower()
            if any(w in low for w in words):
                return idx
    return -1


def _tag_question(t1, t2, W):
    """教师疑问段 → 5 非探究式 / 6 探究式，未命中 -1。双引擎文本并集。"""
    for t in (t1, t2):
        low = t.lower()
        if '？' in low or '?' in low or any(w in low for w in W['GEN_Q']):
            if any(w in low for w in W['EXPL']):
                return 6
            return 5
    return -1


def tag_rows(segments, clusters, dual=None, lang=None):
    """ASR 段 + 说话人簇号 (+第二引擎文本) → rows, meta。0 号簇为教师。"""
    lang = lang or detect_lang(segments)
    W = WORDS[lang]
    rows = []
    for i, ((a, b, text), cl) in enumerate(zip(segments, clusters)):
        is_teacher = (cl == 0)
        t2 = (dual[i] if isinstance(dual, list) else (dual.get(i) if dual else None)) if dual else ''
        if isinstance(t2, dict):
            t2 = t2.get('text', '')
        q = _tag_question(text, t2 or '', W) if is_teacher else -1
        lg = _tag_language(text, t2 or '', W) if is_teacher else -1
        rows.append([round(a, 2), round(b, 2), text, is_teacher, q, lg])
    agree = _rescue_teacher(rows, lang, dual)
    meta = {'lang': lang,
            'dual': {i: (dual[i]['text'] if isinstance(dual[i], dict) else dual[i])
                     for i in range(len(dual))} if dual else {},
            'agree': agree}
    return rows, meta


def _dual_texts(rows, dual, i):
    """第 i 段的两引擎文本（dual 兼容 list / dict）。"""
    if dual is None:
        return rows[i][2], ''
    t2 = dual[i] if isinstance(dual, list) else dual.get(i) or dual.get(str(i)) or ''
    if isinstance(t2, dict):
        t2 = t2.get('text', '')
    return rows[i][2], t2


def _rescue_teacher(rows, lang, dual):
    """声纹误归纠偏：教师口吻的学生段回捞为教师（双引擎文本特征兜底），重算标签。"""
    W = WORDS[lang]
    stu = [i for i, r in enumerate(rows) if not r[3]]
    marks = set()
    for i in stu:
        t1, t2 = _dual_texts(rows, dual, i)
        both = (t1 + ' ' + t2).lower()
        if any(w in both for w in W['T_STRONG']):
            marks.add(i)
        elif any(w in both for w in W['T_SOFT']) and len(both) >= 14:
            marks.add(i)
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
        n_lect = sum(any(w in (_dual_texts(rows, dual, i)[0] + _dual_texts(rows, dual, i)[1]).lower()
                         for w in W['LECT']) for i in b[2])
        if (b[1] - b[0]) >= 6 and n_lect >= 2:
            marks.update(b[2])
    for i in range(len(rows)):
        if not rows[i][3] and i in marks:
            rows[i][3] = True
            t1, t2 = _dual_texts(rows, dual, i)
            rows[i][4] = _tag_question(t1, t2, W)
            rows[i][5] = _tag_language(t1, t2, W)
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
    """[a,b) 区间的画面聚合特征。"""
    ws = [w for w in windows if a - 2 <= w['t0'] < b]
    if not ws:
        return dict(handup=0, write=0, hip_shift=0.0, cut=1.0, n=0)
    hips = [w['hip_shift'] for w in ws if w['hip_shift'] is not None]
    return dict(
        handup=max(w['handup'] for w in ws),
        write=int(np.median([w['write'] for w in ws])),
        hip_shift=float(np.median(hips)) if hips else 0.0,
        cut=min((w['cut'] for w in ws), default=1.0),
        n=int(np.median([w['n'] for w in ws])),
    )


def _assign_gap(w, stu_ratio, longest_stu, prev_text, seg_dur, stu_rows, W):
    """静默/学生间隙 → 活动标签。
    口径：座位回答计入教师授课（全班问答）；上台分享需上台指令或长时间无语音起立；
    小组讨论需讨论任务指令或多人碎语。"""
    if w['write'] >= 10 and any(t in prev_text for t in W['TASK']):
        return 4                                  # 练习指令后大量伏案 → 随堂测试
    if longest_stu >= 10 and (any(t in prev_text for t in W['STAGE'])
                              or (stu_ratio <= 0.1 and seg_dur >= 20)):
        return 1                                  # 上台指令 / 长时无他人语音 → 上台分享
    if (w['hip_shift'] is not None and w['hip_shift'] <= -5
            and stu_ratio <= 0.1 and seg_dur >= 15):
        return 1                                  # 长时间人群起立且无人发言（板演/展示）
    if stu_ratio > 0.35 and (any(t in prev_text for t in W['DISCUSS'])
                             or (len(stu_rows) >= 6 and longest_stu < 10)):
        return 3                                  # 讨论任务指令 / 多人短句交替 → 小组讨论
    if w['write'] >= 4:
        return 2                                  # 伏案 + 教师静默 → 自主学习
    if w['handup'] >= 2:
        return 0                                  # 举手 → 教师组织问答
    return 13                                     # 其他待核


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


def build_acts(rows, windows, dur, meta=None):
    """教师语音段（授课）+ 静默间隙（画面分派）→ acts。meta 携带语言与第二引擎文本。"""
    lang = (meta or {}).get('lang') or detect_lang([[0, 0, r[2]] for r in rows])
    W = WORDS[lang]
    dual = (meta or {}).get('dual') or {}
    speak = np.zeros(int(dur) + 2, dtype=bool)
    for a, b, t, is_t, q, l in rows:
        if is_t:
            speak[int(a):int(b) + 1] = True
    n = len(speak)

    raw = []
    t = 0.0
    last_teacher_text = ''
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
                texts = []
                for ri, r in enumerate(rows):
                    if r[3] and r[0] < seg_end and r[1] > a:
                        texts.append(r[2])
                        t2 = dual.get(str(ri), dual.get(ri, ''))
                        if t2:
                            texts.append(t2)
                last_teacher_text = ''.join(texts)[-320:]
            t = seg_end
        else:
            a = t
            j = i
            while j < min(n, int(dur)) and not speak[j]:
                j += 1
            seg_end = min(j, dur)
            if seg_end <= a:                      # 边界：避免 t 不前进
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
        longest_stu = max((r[1] - r[0] for r in stu_rows), default=0.0)
        if k is None:
            k = _assign_gap(w, stu_ratio, longest_stu, last_teacher_text,
                            b - a, stu_rows, W)
        reason = _reason(k, a, b, w, rows, stu_rows, stu_ratio, longest_stu)
        acts.append([round(a, 2), round(b, 2), k, reason])
    return acts


def build_payload(name, dur, rows, acts, video_id, src, meta=None):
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
        'lang': (meta or {}).get('lang', 'zh'),
        'asr_agree': (meta or {}).get('agree'),
    }
