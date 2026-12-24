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
- v4 活动判定推倒重来：转写驱动的指令事件 + 多证据状态机，见 pipeline/activity.py。
  旧版“教师静默间隙 + 关键词硬优先级”已删除。
"""
import difflib
import re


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
    GREET=['同学们好', '老师好', '老师早上好', '老师下午好', '老师再见', '同学们再见',
           '上课', '起立', '请坐', '下课', '再见', '大家好', '早上好', '下午好'],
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
           'goodbye', 'see you next', 'hello class', 'good morning teacher',
           'good afternoon teacher', 'hello teacher', 'goodbye teacher'],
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


# ---------------- 教学用语/提问标签（强弱模式+防护+弃权） ----------------
# 旧版子串词表命中即打标：引导词含“我们/大家/然后”导致普通讲解
# 几乎全被标引导；“下课后交作业”标问候、“方法很好理解”标鼓励、
# “谁也不知道”标提问。现改为带权模式：强模式 2 分、弱模式 1 分，
# 总分>=2 且不与他类平局才打标，否则弃权（-1 不归类）；双引擎
# 第二文本独有命中只计半分，幻觉词不能单独触发标签。
_LANG_PATTERNS_ZH = {
    12: [  # 问候语
        (r'同学们好|大家好|早上好|下午好|同学们再见|老师好', 2),
        (r'^(上课|起立|请坐|下课)[，。！!]*$', 2),
        (r'(现在|开始|准备)上课|上课了|下课了|今天(的课)?就(上)?到这里', 2),
        (r'^(好[，。]?)?(上课|起立|请坐|下课)[，。]', 2),
    ],
    9: [  # 鼓励语
        (r'真棒|太棒|非常棒|很棒|好极了|太厉害|表扬|掌声|鼓掌', 2),
        (r'(回答|说|讲|做)得(很|非常|真)?好', 2),
        (r'很好(?![理解用玩看听吃记])|不错|厉害|加油|很聪明|出色', 1),
    ],
    10: [  # 评价相关（对学生回答的反馈，非泛泛提到答案/总结）
        (r'答对了|答错了|回答正确|完全正确|基本正确|判断正确', 2),
        (r'(说|讲|回答)得对|不对哦|还差一点|再想想', 2),
        (r'^(对了|不对|正确)[，。！!]', 1),
        (r'(?<!不)正确(?!率|的答案是)', 1),
    ],
    7: [  # 引导相关（明确的引导动作，非“我们/大家/然后”等泛词）
        (r'请看|注意看|想一想|想想看|试一试|试试看|观察一下|看一看|听一听|跟我读|猜一猜', 2),
        (r'提示一下|注意(?!事项)|观察(?=一下|这个|图形|数据)', 1),
    ],
    8: [  # 感受相关（询问学生感受，非教师自述“我觉得有趣”）
        (r'感觉怎么样|什么感觉|有什么感受|难不难|容易吗|有趣吗|有意思吗|喜欢吗|开心吗', 2),
        (r'(觉得|感觉)[^。？?]{0,8}吗', 2),
    ],
}
_LANG_GUARDS_ZH = {
    12: r'下课后|上课时|上课的时候|上课前|下课前',
}
_LANG_PATTERNS_EN = {
    12: [(r'\b(good morning|good afternoon|hello everyone|hello class|'
          r'class begins|goodbye|see you next)\b', 2),
         (r'^\s*sit down[.!]*\s*$', 2)],
    9: [(r'\b(well done|good job|excellent|wonderful|bravo|'
          r'very good|great job|nice work|amazing|clap)\b', 2),
        (r'\bperfect\b', 1)],
    10: [(r'\b(correct|not quite|true or false)\b', 2),
         (r'\bwrong\b', 1)],
    7: [(r'\b(look at|think about|pay attention|follow me|'
          r'guess what)\b', 2),
        (r"\blet's (look|think|see|try)\b", 1)],
    8: [(r'\bhow do you feel\b|\bdo you (like|enjoy)\b|'
          r'\bis it (easy|hard|interesting)\b', 2)],
}


def _pattern_score(text, patterns):
    return sum(w for pat, w in patterns if re.search(pat, text))


def _tag_language(t1, t2, W, lang):
    """教师段 → 用语标签 idx（7/8/9/10/12），证据不足弃权 -1。

    标签索引与 LABELS 对齐：问候语=12（11 是一般提问，由提问段
    无其他功能标签时补，见 tag_rows）。
    """
    patterns = _LANG_PATTERNS_EN if lang == 'en' else _LANG_PATTERNS_ZH
    main = (t1 or '').lower()
    dual = (t2 or '').lower()
    if not main.strip() and not dual.strip():
        return -1
    scored = []
    for idx, pats in patterns.items():
        if lang != 'en' and idx in _LANG_GUARDS_ZH \
                and re.search(_LANG_GUARDS_ZH[idx], main):
            continue
        score = _pattern_score(main, pats)
        if dual and dual != main:
            # 第二引擎独有命中半分：需与主文本证据叠加才够阈值
            dual_only = [(p, w) for p, w in pats
                         if not re.search(p, main)]
            score += 0.5 * _pattern_score(dual, dual_only)
        scored.append((idx, score))
    scored.sort(key=lambda p: -p[1])
    if not scored or scored[0][1] < 2:
        return -1
    if len(scored) > 1 and scored[1][1] == scored[0][1]:
        return -1  # 两类证据等强，弃权不猜
    return scored[0][0]


_STUDENT_GREET_ZH = re.compile(
    r'^(老师(您)?(早上|下午)?好|老师再见)+$')
_STUDENT_GREET_EN = re.compile(
    r'^((good (morning|afternoon)|hello|goodbye)[, ]+teacher[.! ]*)+$',
    re.I)


def _student_greeting(text, lang):
    """学生齐声问候（起立“老师好”，含齐声重复/标点变体）：整段
    只有问候语才算，避免学生发言中提到老师被误标。用语占比仍按
    教师段统计，此标签只在转写列表与筛选里呈现这段问候。"""
    t = re.sub(r'\s+', ' ', str(text)).strip()
    if lang == 'en':
        return bool(_STUDENT_GREET_EN.match(t))
    return bool(_STUDENT_GREET_ZH.match(
        re.sub(r'[\s，。！!、,.]', '', t)))


# 提问判定：疑问结构而非单个疑问字子串（“谁也不知道”“没什么”
# “几个”都是陈述）。探究式需强探究标记，“如果/方法/总结”不算。
_Q_ZH = re.compile(
    r'[？?]|(吗|呢)[。！!]*$|为什么|怎么(做|办|想|看|理解|推导|证明|回事)'
    r'|如何|怎样|什么(?!都|也)|谁(来|能|愿意|先)|哪(一|个|些|里|种)'
    r'|多少|是不是|对不对|有没有|会不会|能不能|可不可以|行不行'
    r'|懂了吗|明白了吗|清楚了吗|听懂了吗|是吗|对吗')
_Q_GUARD_ZH = re.compile(r'谁也|谁都|什么都|没什么|什么也|哪怕')
_EXPL_ZH = re.compile(
    r'为什么|如何|怎样|怎么(做|办|想|看|理解|推导|证明)|区别|理由|依据'
    r'|规律|你怎么看|说说你的(想法|思路|理由)|谈谈你的|猜想|凭什么'
    r'|有什么(不同|发现|规律|办法|共同|相同|区别|特征|特点)'
    r'|共同(特征|点)|归纳一下|验证一下')
_Q_EN = re.compile(
    r'\?|^\s*(what|why|how|when|where|which|who|whose|can|could|'
    r'do|does|did|is|are|was|were|would|shall)\b', re.I)
_EXPL_EN = re.compile(
    r'\b(why|how come|explain|compare|reason|conclude|summarize|'
    r'any ideas|figure out|what happens if|what if|justify|prove|'
    r'derive|in your own words|what do you think)\b', re.I)


def _is_question(text, lang):
    if lang == 'en':
        return bool(_Q_EN.search(text))
    if _Q_GUARD_ZH.search(text) and '？' not in text and '?' not in text:
        # 陈述句里的疑问字不算提问；带问号的仍按提问处理
        text = _Q_GUARD_ZH.sub('', text)
    return bool(_Q_ZH.search(text))


def _tag_question(t1, t2, W, lang):
    """教师疑问段 → 5 非探究式 / 6 探究式，未命中 -1。
    主文本判定；主文本无疑问结构时第二引擎也不能单独触发。"""
    main = (t1 or '').lower()
    if not main.strip() or not _is_question(main, lang):
        return -1
    expl = _EXPL_EN if lang == 'en' else _EXPL_ZH
    return 6 if expl.search(main) else 5


def tag_rows(segments, clusters, dual=None, lang=None, speaker_info=None):
    """ASR 段 + 说话人簇号 (+第二引擎文本) → rows, meta。教师簇=0（speaker 已重映射）。

    speaker_info: assign_speakers_ex 的 info；CAM++ 且教师占比高时视为可信声纹，
    关闭激进的文本回捞（v2 回捞会把学生齐读/回答误标成教师）。
    """
    if len(clusters) != len(segments):
        # zip 静默截断会让段无声消失；长度不一致补待核或截断并显式告警
        print(f"[fuse] clusters({len(clusters)}) 与 segments({len(segments)}) "
              "长度不一致，补待核对齐")
        clusters = list(clusters) + [-1] * (len(segments) - len(clusters))
        clusters = clusters[:len(segments)]
    lang = lang or detect_lang(segments)
    if lang not in WORDS:
        lang = 'zh'
    W = WORDS[lang]
    # bge 多标签分类器批量预判教师段（带上下句上下文，见 small_models）
    model_tags = {}
    if lang == 'zh':
        try:
            from pipeline import small_models as _SM
            if _SM.enabled():
                t_idx = [i for i, cl in enumerate(clusters) if cl == 0]
                contexts = [(
                    segments[i - 1][2][-40:] if i > 0 else '',
                    segments[i][2],
                    segments[i + 1][2][:40]
                    if i + 1 < len(segments) else '')
                    for i in t_idx]
                preds = _SM.classify_language_multilabel(contexts)
                if preds:
                    model_tags = dict(zip(t_idx, preds))
        except Exception as e:
            print(f'[fuse] 标签分类器不可用，仅规则打标: {e}')
    rows = []
    tag_filled = 0
    for i, ((a, b, text), cl) in enumerate(zip(segments, clusters)):
        is_teacher = (cl == 0)
        t2 = (dual[i] if i < len(dual) else '') if isinstance(dual, list) else ((dual.get(i) if dual else None) or '')
        if isinstance(t2, dict):
            t2 = t2.get('text', '')
        q = _tag_question(text, t2 or '', W, lang) if is_teacher else -1
        tags = []
        if is_teacher:
            lg = _tag_language(text, t2 or '', W, lang)
            model_hits = [(lab, p) for lab, p in model_tags.get(i, [])
                          if p >= 0.55]
            model_hits.sort(key=lambda x: -x[1])
            if lg == -1 and model_hits:
                lg = model_hits[0][0]
                tag_filled += 1
            if lg == -1 and q >= 0:
                lg = 11  # 一般提问（六类用语之一，无其他功能标签时）
            # 多标签：第 7 列为全部命中标签（主标签 lg 仍兼容旧报告）
            tags = sorted({lg} | {lab for lab, _ in model_hits}
                          if lg != -1 else
                          {lab for lab, _ in model_hits})
            if q >= 0 and 11 not in tags and lg == 11:
                tags = [11]
        else:
            lg = 12 if _student_greeting(text, lang) else -1
            tags = [12] if lg == 12 else []
        rows.append([round(a, 2), round(b, 2), text, is_teacher, q, lg,
                     tags])
    trust = bool(speaker_info and speaker_info.get('backend') == 'campp'
                 and (speaker_info.get('teacher_ratio') or 0) >= 0.55)
    _rescue_cluster(rows, clusters, lang, dual, trust_voiceprint=trust)
    agree = _rescue_teacher(rows, lang, dual, trust_voiceprint=trust)
    n_t = sum(1 for r in rows if r[3])
    meta = {'lang': lang,
            'dual': ({i: (dual[i]['text'] if isinstance(dual[i], dict) else dual[i])
                      for i in range(len(dual))} if isinstance(dual, list)
                     else {int(k): (v['text'] if isinstance(v, dict) else v)
                           for k, v in dual.items()
                           if str(k).lstrip('-').isdigit()} if dual else {}),
            'agree': agree,
            'n_teacher': n_t,
            'n_student': len(rows) - n_t,
            'voiceprint_trusted': trust,
            'student_speakers': (speaker_info or {}).get(
                'student_speakers') or [],
            'speaker_unknown': [i for i, cl in enumerate(clusters)
                                if cl == -1 and not rows[i][3]],
            'tag_model': {'available': bool(model_tags),
                          'filled': tag_filled}}
    return rows, meta


def _dual_texts(rows, dual, i):
    """第 i 段的两引擎文本（dual 兼容 list / dict）。"""
    if dual is None:
        return rows[i][2], ''
    t2 = (dual[i] if i < len(dual) else '') if isinstance(dual, list) else dual.get(i) or dual.get(str(i)) or ''
    if isinstance(t2, dict):
        t2 = t2.get('text', '')
    return rows[i][2], t2


def _rescue_cluster(rows, clusters, lang, dual, trust_voiceprint=False):
    """簇级回捞：声纹把同一教师拆成多簇时，非教师簇若大比例含教师强口吻
    （≥50% 且 ≥3 段），整簇回捞为教师。
    LECT 词表（我们/那么/所以…）学生汇报段段命中，绝不单独计数；
    声纹可信时门槛再提高到 60%，避免把学生上台汇报整簇误捞为教师。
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
            if _hit(both, W['T_STRONG'], lang):
                n_t += 1
            elif not trust_voiceprint and _hit(both, W['T_SOFT'], lang) and len(both) >= 14:
                n_t += 1
        if n_t >= 3 and n_t / len(idxs) >= (0.6 if trust_voiceprint else 0.5):
            for i in idxs:
                rows[i][3] = True
                t1, t2 = _dual_texts(rows, dual, i)
                rows[i][4] = _tag_question(t1, t2, W, lang)
                rows[i][5] = _tag_language(t1, t2, W, lang)
                if len(rows[i]) > 6:
                    rows[i][6] = [rows[i][5]] if rows[i][5] >= 0 else []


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
            if len(rows[i]) > 6:
                rows[i][6] = [rows[i][5]] if rows[i][5] >= 0 else []
    # 一致率（教师段两引擎文本相似度均值，无 dual 返回 None）
    if not dual:
        return None
    sims = []
    for i, r in enumerate(rows):
        if not r[3]:
            continue
        _, t2 = _dual_texts(rows, dual, i)
        if t2:
            strip = lambda x: re.sub(r'[\s，。！？；：、,.!?;:]', '', x)
            sims.append(difflib.SequenceMatcher(None, strip(r[2]), strip(t2)).ratio())
    return round(sum(sims) / len(sims), 3) if sims else None


def build_acts(rows, windows, dur, meta=None):
    """活动段判定（v4 转写驱动状态机，见 pipeline/activity.py）。

    保留此入口兼容 run_all 与旧调用；指令事件、置信度写入 meta。
    """
    from pipeline import activity
    meta = meta if meta is not None else {}
    if not meta.get('lang'):
        meta['lang'] = detect_lang([[0, 0, r[2]] for r in rows])
    return activity.build_acts(rows, windows, dur, meta)


def build_payload(name, dur, rows, acts, video_id, src, meta=None):
    meta = meta or {}
    return {
        'name': name,
        'src': src,
        'dur': round(dur, 2),
        'rows': rows,
        'acts': acts,
        # 原始预测单独留存：报告页修订只改 acts，acts_original 不动，
        # 两者差异就是标注数据（评估见 evaluate.py）。服务端保存修订
        # 时以库中 acts_original 为准，客户端改不动它。
        'acts_original': [list(a) for a in acts],
        'revision': {'count': 0},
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
            'asr_engine': meta.get('asr_engine'),
            'asr_failed_segments': meta.get('asr_failed_segments', 0),
            'instruction_events': meta.get('instruction_events', []),
            'activity_confidence': meta.get('activity_confidence', []),
            'activity_source': meta.get('activity_source', 'rules'),
            # 窗口级特征随报告落盘：修订后可直接作训练/评估样本
            'activity_windows': meta.get('activity_windows', []),
            'acoustic_windows': meta.get('acoustic') or [],
            'student_speakers': meta.get('student_speakers', []),
            'small_models': meta.get('small_models'),
            'small_model_candidates': meta.get(
                'small_model_candidates', []),
            'tag_model': meta.get('tag_model'),
            'llm': meta.get('llm'),
        },
    }
