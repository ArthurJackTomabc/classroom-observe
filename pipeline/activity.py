# -*- coding: utf-8 -*-
"""活动识别 v4：转写驱动的指令事件 + 多证据状态机。

旧版（fuse._assign_gap）的问题是把活动判定做成“教师静默间隙 + 关键词
硬优先级”：自主学习与随堂测试画面几乎一样，只能靠老师指令的语义区分，
关键词必然系统性混淆；教师在活动期间插话又会把整段吞成教师授课。

新版把课堂活动看作教师组织出来的状态：
1. 指令事件抽取：从教师转写中抽取活动开始/结束事件（类型、预计时长），
   带否定、将来时、假设语境防护；可选接入 OpenAI 兼容的语义模型
   （本地 Ollama 或云端 API，由环境变量配置，默认关闭、纯规则运行）。
2. 窗口证据打分：每 5 秒窗口融合教师/学生语音、学生碎语密度、
   伏案比例、讲台区人数、站立人数等证据。
3. 状态机解码：Viterbi + 转移惩罚，活动状态持续到结束指令或新指令，
   教师中途插话（巡视指导、提醒时间）不再切碎活动段。

输出与旧版兼容：acts = [[start, end, act_idx, reason], ...]，全片覆盖。
act_idx: 0 教师授课 1 上台分享 2 自主学习 3 小组讨论 4 随堂测试 13 其他待核
"""
import json
import os
import re
import urllib.request

LECTURE, STAGE, SELF, DISCUSS, TEST, OTHER = 0, 1, 2, 3, 4, 13
STATES = [LECTURE, STAGE, SELF, DISCUSS, TEST, OTHER]
ACT_NAME = {0: '教师授课', 1: '上台分享', 2: '自主学习', 3: '小组讨论',
            4: '随堂测试', 13: '其他待核'}
_NAME2ACT = {v: k for k, v in ACT_NAME.items()}
_NAME2ACT.update({'lecture': 0, 'stage': 1, 'presentation': 1, 'self': 2,
                  'self_study': 2, 'discussion': 3, 'discuss': 3, 'test': 4,
                  'quiz': 4, 'other': 13})

WIN = 5.0
# 无明确时长时指令的默认有效期（秒）：活动状态在此期间保持先验，之后衰减
_DEFAULT_TTL = {STAGE: 240, SELF: 360, DISCUSS: 360, TEST: 600}
_TRANSITION = 1.4

# ---------------- 指令语义模式（强/中两档，带语境防护） ----------------
# 每条: (正则, 强度)。强模式是明确的活动组织指令，中模式需要画面/语音佐证。
_ZH_PATTERNS = {
    TEST: [
        (r'随堂(测试|测验|检测|测式)|小测(验)?|当堂(测试|检测)|闭卷', 1.5),
        (r'(开始|现在)(考试|答题|测试)|考试开始|限时.{0,8}(完成|答题|做完|做)', 1.5),
        (r'不许(交流|讨论|说话|商量)|禁止(交流|讨论|说话)|独立答题', 1.4),
        (r'发(一下)?(试卷|卷子)|把(试卷|卷子)发|(试卷|卷子)发(下去|给大家)', 1.3),
        (r'限时.{0,6}(分钟|分)', 1.2),
        (r'(安静地?|不要说话).{0,10}(做|答题|完成)', 1.1),
        (r'(自己|先)(测一下|测试一下|检测一下)|测一下大家|检测一下大家', 1.1),
        (r'听写|默写(一下|生词|单词)?', 1.3),
    ],
    SELF: [
        (r'自主学习|自助学习|自学(一下)?|自己先(看|想|思考|读|做|完成|整理)', 1.5),
        (r'先自己(看|想|思考|读|做|完成|整理|消化)|独立(思考|完成|做|阅读)', 1.5),
        (r'自己(看|读|想|思考|整理|消化|完成|做)(一下|一会|几分钟)?', 1.2),
        (r'(自己|先|请大家|大家)看书|看书(一下|一会|几分钟)|阅读(课本|教材|材料)|预习|整理消化|消化一下', 1.1),
        (r'默读|朗读|读一读|读课文|拿出练习本|在练习本上(写|做)|动笔(写|做)|写一写', 1.1),
        (r'(大家|自己|独立).{0,6}完成|完成(下面的|这几道)练习|做一做|动手做|算一算|先做第|做第.{0,4}题|练习题', 0.8),
        (r'自己(改正|订正|检查|改一下)|给大家.{0,6}分钟.{0,8}(整理|消化|思考|看|做)', 1.3),
        (r'给(大家|你们|你).{0,4}时间(做|思考|完成|看)', 1.0),
        (r'背诵|背一背|画图|作图|画一画', 1.1),
    ],
    DISCUSS: [
        (r'小组(讨论|探讨|交流|合作|讨伦)|分组(讨论|合作|完成)|四人小组|四个人一组|几个人一组|小组内', 1.5),
        (r'同桌(之间)?(交流|交留|讨论|说|商量)|前后桌(交流|讨论|商量)|前后左右(交流|讨论)', 1.5),
        (r'(互相|相互)(说一说|交流|讨论|商量)|讨论一下|交流一下|商量一下', 1.3),
        (r'(现在|可以|开始)讨论|讨论吧', 1.3),
        (r'两个人(说|交流|讨论)|和(你的)?同桌|跟(你的)?同桌|旁边(的)?同学(交流|讨论|说)', 1.1),
        (r'辩论|角色扮演|(分小组|分组|小组).{0,4}(实验|操作)|合作(完成|探究|实验)', 1.2),
    ],
    STAGE: [
        (r'上台(讲|分享|展示|来)?|到(前面|讲台).{0,6}(讲|分享|展示|写)', 1.5),
        (r'上来(讲|写|分享|展示|做|完成)|上黑板|到黑板上|板演', 1.5),
        (r'给大家(讲一讲|讲讲|分享|展示|说说)|当(小)?老师.{0,4}讲', 1.4),
        (r'谁来(展示|分享|讲一讲|讲讲)|哪位同学(愿意|来)(展示|分享|讲)|到前面来|请到前面', 1.3),
        (r'请.{0,10}(讲一讲|分享一下|展示一下|汇报一下)', 0.9),
        (r'小组代表.{0,6}(讲|汇报|分享)|代表.{0,4}汇报', 1.1),
    ],
}
_EN_PATTERNS = {
    TEST: [
        (r'\b(quiz|test|exam)\b.{0,20}\b(start|begin|now)\b|\bstart\b.{0,12}\b(quiz|test|exam)\b', 1.5),
        (r'\bno (talking|discussing|discussion)\b|\bwork (silently|independently) on (the )?(quiz|test)\b', 1.4),
        (r'\byou have \d+ minutes\b.{0,30}\b(finish|complete|answer)\b', 1.2),
        (r'\bdictation\b|\bspelling test\b', 1.3),
    ],
    SELF: [
        (r'\b(on your own|by yourselves|independently|self[- ]study)\b', 1.4),
        # 听力任务：录音语音会被声纹标成“学生持续发言”，必须靠指令先验
        # 压过上台/讨论的语音证据，否则听力段必被误判
        (r"\b(going to|let'?s|please|now|ready to|time to)\b.{0,24}\blisten\b|\blisten (to|for|carefully)\b", 1.3),
        (r'\bfill (in )?(the )?blanks?\b|\bgo through the (pictures|questions|sentences|text)\b', 1.2),
        (r'\bread\b.{0,20}\b(page|text|passage|book)\b|\bthink (about it )?on your own\b', 1.2),
        (r'\byou have \d+ (seconds|minutes) to (read|look|go through|finish|complete)\b', 1.1),
        (r'\b(work on|complete|do)\b.{0,16}\b(exercise|practice|problem)', 0.8),
        (r'\bread (aloud )?(together|after me)\b|\bdraw\b.{0,16}\b(picture|graph|diagram)\b', 1.1),
    ],
    DISCUSS: [
        (r'\b(group work|work in (groups|pairs)|in your groups|pair work|pair up)\b', 1.5),
        (r'\bdiscuss\b.{0,24}\b(partner|group|each other)\b|\btalk (to|with) your partner\b', 1.5),
        (r'\b(check|talk|discuss|work) in (groups|pairs)\b|\bin pairs\b.{0,20}\b(create|make|discuss|work|talk)\b', 1.4),
        (r'\b(minute|minutes|seconds) to discuss\b|\bgive you\b.{0,24}\bto discuss\b', 1.4),
        (r'\bdiscuss (this|it|the question)\b|\bturn to your partner\b', 1.2),
        (r'\b(role[- ]?play|debate)\b|\bdo the experiment in (groups|pairs)\b', 1.2),
    ],
    STAGE: [
        (r'\bcome (up )?to the front\b|\bcome up and (show|present|write|explain)\b', 1.5),
        (r'\bcome here\b|\bstand here\b|\bshow ?time\b|\bface the (audience|class|classmates)\b', 1.5),
        (r'\bwho wants to go first\b|\bnext (pair|group)\b.{0,16}\b(come|please|go)\b', 1.3),
        (r'\b(on|at) the (black)?board\b.{0,16}\b(write|show|explain)\b|\bpresent (your|to the class)\b', 1.3),
        (r'\bshow us\b.{0,20}\b(how|your)\b|\bshare with the class\b', 1.1),
    ],
}
_PATTERNS = {'zh': _ZH_PATTERNS, 'en': _EN_PATTERNS}

_ZH_END = (r'时间到|停笔|交卷|收上来|讨论结束|先停(一下)?|停下来|看这里|眼睛看|抬头看|'
           r'看黑板|看大屏幕|听老师讲|差不多了|我们一起来(看|分析|总结)|好我们来看|'
           r'谁来说说|哪个小组(代表)?(来|说)')
# 只结束特定活动的结束语（请坐只结束上台，不能清掉讨论/测试先验）
_ZH_END_ACT = {STAGE: r'请坐|回(到)?座位|回到位置上'}
_EN_END = (r"\btime'?s up\b|\bstop (writing|discussing|talking)\b|\bpencils down\b|"
           r"\beyes (on me|up here)\b|\blet'?s check\b|\blet'?s hear from you\b|"
           r"\bwelcome back\b")
# 英语课学生常起立座位回答，“sit down”只结束上台，不能清讨论/听力先验
_EN_END_ACT = {STAGE: r'\bsit down\b|\bback to your seats\b|\byou can come back\b'}
_END_PAT = {'zh': _ZH_END, 'en': _EN_END}

# 将来时/假设/讲规则语境：命中且无“现在开始”类即时标记时，不构成活动指令
_ZH_GUARD = r'下节课|下一次|下次|以后|将来|课后|回家|明天'
# 讲规则/假设语境作用于整句（“考试的时候不能讨论，要独立完成”）
_ZH_RULE_GUARD = r'考试的时候|考试时|如果.{0,12}(考试|测试|讨论)|假如'
_EN_GUARD = r'\bnext (class|lesson|time)\b|\bhomework\b|\bif you\b.{0,24}\b(exam|test)\b|\bwhen you take\b'
_GUARD_PAT = {'zh': _ZH_GUARD, 'en': _EN_GUARD}
_ZH_NOW = r'现在|马上|立刻|立即|接下来'
_EN_NOW = r'\bnow\b|\bstart\b|\bfirst\b|\bminutes?\b'
_NOW_PAT = {'zh': _ZH_NOW, 'en': _EN_NOW}

_ZH_NEG_DISCUSS = r'(不许|不要|禁止|不能|别)(交流|讨论|说话|商量)'
_ZH_NEG_SELF = r'(不要|先别|别)自己(做|想|看)'

_CN_NUM = {'一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
           '六': 6, '七': 7, '八': 8, '九': 9, '十': 10}


def _parse_duration(text, lang):
    """从指令文本解析预计时长（秒），无则 None。clamp 到 [10,1800]：
    “一百分钟后”这类无关数字不得把先验覆盖整节课。"""
    v = _parse_duration_raw(text, lang)
    return max(10.0, min(1800.0, v)) if v else None


def _parse_duration_raw(text, lang):
    if lang == 'en':
        m = re.search(r'(\d+(?:\.\d+)?)\s*(minutes?|mins?|seconds?|secs?)\b', text.lower())
        if m:
            v = float(m.group(1))
            return v * 60 if m.group(2).startswith('min') else v
        if re.search(r'\ba few minutes\b', text.lower()):
            return 180.0
        return None
    if '一分半' in text:
        return 90.0
    if '半分钟' in text:
        return 30.0
    m = re.search(r'(\d+(?:\.\d+)?)\s*(分钟|分|秒)', text)
    if m:
        v = float(m.group(1))
        return v if m.group(2) == '秒' else v * 60
    m = re.search(r'([一二两三四五六七八九十百]+)\s*(分钟|分|秒)', text)
    if m:
        s = m.group(1)
        v, unit = 0, 1
        for ch in reversed(s):
            if ch == '十':
                unit = 10
                if len(s) == 1:
                    v = 10
            elif ch == '百':
                unit = 100
            else:
                v += _CN_NUM.get(ch, 0) * unit
                unit = 1
        return float(v if m.group(2) == '秒' else v * 60) or None
    if '几分钟' in text:
        return 180.0
    if '一会儿' in text or '一会' in text:
        return 120.0
    return None


def _clause(text, pos):
    """取匹配位置所在分句作为指令证据，避免长段教师独白整段进报告。"""
    if pos is None or pos >= len(text):
        return text[:60]
    start = max(text.rfind(c, 0, pos) for c in '。！？；，,.!?;') + 1
    ends = [text.find(c, pos) for c in '。！？；，,.!?;']
    ends = [e for e in ends if e != -1]
    end = min(ends) if ends else len(text)
    clause = text[start:end].strip()
    if len(clause) > 40:  # 无标点长段：截取匹配点附近
        rel = max(pos - start, 0)
        clause = clause[max(0, rel - 8):rel + 32]
    return clause or text[:40]


def _teacher_utterances(rows, dual):
    """相邻同说话人段（间隔<2.5s）合并为一句指令单元，附第二引擎文本。

    学生段也保留（is_teacher=False）：声纹把教师指令段误标学生时，
    强指令模式还能救援（见 extract_instruction_events 的过滤）。
    """
    utts = []
    for i, r in enumerate(rows):
        t2 = ''
        if dual:
            t2 = dual.get(str(i), dual.get(i, '')) or ''
            if isinstance(t2, dict):
                t2 = t2.get('text', '')
        if (utts and utts[-1]['is_teacher'] == bool(r[3])
                and r[0] - utts[-1]['end'] < 2.5
                and r[1] - utts[-1]['start'] < 30
                and len(utts[-1]['text']) < 120):
            utts[-1]['end'] = r[1]
            utts[-1]['text'] += r[2]
            if t2:
                utts[-1]['dual'] += t2
        else:
            utts.append({'start': r[0], 'end': r[1], 'text': r[2], 'dual': t2,
                         'is_teacher': bool(r[3])})
    return utts


def extract_instruction_events(rows, dual=None, lang='zh'):
    """教师转写 → 指令事件列表。

    事件: {start, end, act, kind: 'start'|'end', strength, expected, text,
           queued_from}。queued_from 非空表示顺序指令的后一项
    （“先独立思考，然后小组讨论”），其先验从该时刻起才生效。
    """
    pats = _PATTERNS.get(lang, _ZH_PATTERNS)
    events = []
    for u in _teacher_utterances(rows, dual):
        text = u['text']
        probe = (text + ' ' + u['dual']).lower() if lang == 'en' else text + ' ' + u['dual']

        def evidence(pos):
            return _clause(text, pos) if pos < len(text) else _clause(u['dual'], pos - len(text))

        hits = []  # (act, strength, pos)
        for act, plist in pats.items():
            best = None
            for pat, strength in plist:
                m = re.search(pat, probe, re.I)
                if m and (best is None or strength > best[1]):
                    best = (act, strength, m.start())
            if best:
                hits.append(best)
        # 语境防护按命中位置局部判定：长独白里别处的“课后/明天”不能误杀
        # 本句的真指令（“作业课后交，下面小组讨论三分钟”），将来时标记
        # 必须紧贴活动词才算数（“下节课我们小组讨论”）。
        kept = []
        for act, strength, pos in hits:
            near = probe[max(0, pos - 14):pos + 24]
            if lang == 'zh':
                # 将来时标记须紧贴活动词（结尾距命中 ≤4 字）才算修饰它：
                # “下节课我们小组讨论”算，“作业明天交，下面小组讨论”不算
                lo = max(0, pos - 16)
                guarded = any(m.end() + lo >= pos - 4 for m in
                              re.finditer(_GUARD_PAT[lang], probe[lo:pos + 8]))
                guarded = guarded or bool(
                    re.search(_ZH_RULE_GUARD, probe[max(0, pos - 20):pos + 8]))
            else:
                guarded = bool(re.search(_GUARD_PAT[lang], near, re.I))
            if guarded and not re.search(_NOW_PAT[lang], near, re.I):
                continue
            if lang == 'zh':
                before = probe[max(0, pos - 20):pos]
                # 条件式后续活动不是立即指令：“做完的同学可以和同桌讨论”
                if re.search(r'(做完|写完|完成后|讨论完).{0,16}$', before):
                    continue
                if act == DISCUSS:
                    if re.search(_ZH_NEG_DISCUSS, near):
                        continue
                    if re.search(r'(通过|刚才|刚刚|已经).{0,12}(小组)?(讨论|探讨|交流)', near):
                        continue
                    # “我们来讨论一下这个问题”是全班问答，不是小组讨论
                    if (re.search(r'(我们|咱们)(来|一起)(讨论|交流)', near)
                            and not re.search(r'小组|同桌|分组', near)):
                        continue
                    if (re.search(r'讨论一下(这个|这道)', near)
                            and not re.search(r'小组|同桌|分组', near)):
                        continue
                if act == SELF and re.search(_ZH_NEG_SELF, near):
                    continue
                if act in (TEST, STAGE) and re.search(
                        r'(通过|刚才|刚刚|已经).{0,12}(测试|测验|分享|展示)', near):
                    continue
                if act == STAGE:
                    # “我给大家讲讲”是老师自己讲，不是学生上台
                    if re.search(r'我(来)?给大家(讲|说)', near):
                        continue
                    # “请小明分享一下你的想法”多为座位回答，无上台标记不算上台
                    if (re.search(r'分享(一下)?你的想法', near)
                            and not re.search(r'上台|前面|黑板|讲台', probe)):
                        continue
            kept.append((act, strength, pos))
        hits = kept
        if not u['is_teacher']:
            # 误标救援：学生段只认强指令模式（声纹误标的教师指令），
            # 且排除学生提问/复述形态（“老师，小组讨论吗？”不是指令）
            if re.search(r'老师|吗[？?]?$|[？?]', text):
                continue
            hits = [(a, st * 0.85, pos) for a, st, pos in hits if st >= 1.4]
            if not hits:
                continue

        # 结束事件：通用结束清全部先验，特定结束只清对应活动；
        # 同句后面紧跟新活动指令时不单独记结束（新指令会覆盖旧状态）
        end_specs = [(None, _END_PAT.get(lang, _END_PAT['zh']))]
        end_specs += [(act, pat) for act, pat in
                      (_ZH_END_ACT if lang == 'zh' else _EN_END_ACT).items()]
        for end_act, end_pat in (end_specs if u['is_teacher'] else []):
            end_m = re.search(end_pat, probe, re.I)
            if not end_m:
                continue
            if any(pos > end_m.start() for _, _, pos in hits):
                continue
            # 同句“布置完马上收回”（小组讨论三分钟，时间到）：结束短语在
            # 指令之后，指令视为取消，不生成开始事件
            if hits and end_act is None:
                hits = [(a, st, pos) for a, st, pos in hits if pos > end_m.start()]
            events.append({'start': u['start'], 'end': u['end'], 'act': end_act,
                           'kind': 'end', 'strength': 1.0, 'expected': None,
                           'text': evidence(end_m.start()),
                           'queued_from': None})

        if not hits:
            continue
        hits.sort(key=lambda h: h[2])
        expected = _parse_duration(probe, lang)
        seq = bool(re.search(r'先.{0,40}(然后|再|接着|之后)', probe)) or \
            bool(re.search(r'\bfirst\b.{0,60}\bthen\b', probe, re.I))
        if seq and len(hits) >= 2:
            # 顺序指令：时长归属其所在分句（“先思考三分钟，然后讨论”三分钟是前项的）；
            # 后续项在前项预计时长（无则 60s）之后才生效，避免先验提前覆盖前项
            def _seg_duration(i):
                lo = hits[i][2]
                hi = hits[i + 1][2] if i + 1 < len(hits) else len(probe)
                return _parse_duration(probe[lo:hi], lang)
            first = hits[0]
            first_expected = _seg_duration(0)
            events.append({'start': u['start'], 'end': u['end'], 'act': first[0],
                           'kind': 'start', 'strength': first[1],
                           'expected': first_expected,
                           'text': evidence(first[2]), 'queued_from': None})
            _acc = first_expected or 60
            for i, (act, strength, pos) in enumerate(hits[1:], 1):
                events.append({'start': u['start'], 'end': u['end'], 'act': act,
                               'kind': 'start', 'strength': strength * 0.9,
                               'expected': _seg_duration(i),
                               'text': evidence(pos),
                               'queued_from': u['end'] + _acc})
                _acc += _seg_duration(i) or 60
        else:
            act, strength, pos = max(hits, key=lambda h: h[1])
            events.append({'start': u['start'], 'end': u['end'], 'act': act,
                           'kind': 'start', 'strength': strength,
                           'expected': expected, 'text': evidence(pos),
                           'queued_from': None})
    return events


# ---------------- 可选语义模型抽取（OpenAI 兼容接口，默认关闭） ----------------

def _norm_text(text):
    return re.sub(r'[^0-9a-z\u4e00-\u9fff]', '', str(text or '').lower())


def _evidence_ok(evidence, rows, start, end):
    """校验 LLM 给的证据原话确实出现在 claimed 时间附近的转写里。

    语义模型可能编造指令或把时间报到几分钟外；证据对不上转写的
    事件一律不采信。允许标点/空格差异与轻微转写差异（字符二元组
    相似度），但不接受改写概括。
    """
    ev = _norm_text(evidence)
    if len(ev) < 3 or not rows:
        return False
    cand = [_norm_text(r[2]) for r in rows
            if r[1] >= start - 120 and r[0] <= end + 120 and r[2]]
    if not cand:
        return False
    joined = ''.join(cand)
    if ev in joined:
        return True
    if len(ev) < 4:
        return False  # 短证据（如“时间到”）只接受逐字命中
    def bigrams(s):
        return {s[i:i + 2] for i in range(len(s) - 1)}
    ev_bg = bigrams(ev)
    if not ev_bg:
        return False
    for c in cand:
        if len(c) < 4:
            continue
        c_bg = bigrams(c)
        dice = 2 * len(ev_bg & c_bg) / (len(ev_bg) + len(c_bg))
        # 证据是整句摘录时与单行转写的 Dice 会被行长稀释，
        # 用证据被覆盖的比例兜底：≥70% 的证据二元组出现在该行
        cover = len(ev_bg & c_bg) / len(ev_bg)
        if dice >= 0.6 or cover >= 0.7:
            return True
    return False


def _parse_llm_events(raw, dur, rows=None):
    """解析语义模型返回的 JSON 事件并校验，非法条目丢弃。

    rows 给定时逐条校验 evidence 原话（见 _evidence_ok），
    校验不过的事件丢弃并计数打印，不让幻觉指令进入状态机。
    """
    if not raw:
        return []
    items = None
    try:
        data = json.loads(raw)
        items = data.get('events') if isinstance(data, dict) else data
    except (ValueError, TypeError):
        m = re.search(r'\[.*\]', raw, re.S)
        if m:
            try:
                items = json.loads(m.group(0))
            except (ValueError, TypeError):
                items = None
    if not isinstance(items, list):
        return []
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        act = _NAME2ACT.get(str(it.get('activity', '')).strip().lower(),
                            _NAME2ACT.get(str(it.get('activity', '')).strip()))
        kind = it.get('kind', 'start')
        try:
            start = float(it.get('start', 0))
            end = float(it.get('end', start))
        except (TypeError, ValueError):
            continue
        if kind == 'start' and act not in (STAGE, SELF, DISCUSS, TEST):
            continue
        if not (0 <= start <= dur) or end < start:
            continue
        def _num(v, default=None):
            try:
                x = float(v)
            except (TypeError, ValueError):
                return default
            return x if x == x and abs(x) != float('inf') else default
        exp = _num(it.get('expected_seconds'))
        conf = _num(it.get('confidence', 1.0), 1.0)
        evidence = str(it.get('evidence', ''))[:120]
        verified = True
        if rows is not None:
            verified = _evidence_ok(evidence, rows, start, end)
            if not verified:
                print(f"[activity] LLM 事件证据对不上转写，丢弃: "
                      f"{kind}@{start:.0f}s {evidence[:40]!r}")
                continue
        out.append({'start': start, 'end': min(end, dur),
                    'act': act if kind == 'start' else None, 'kind': kind,
                    'strength': max(0.3, min(1.6, conf * 1.4)),
                    'expected': max(10.0, min(1800.0, exp)) if exp else None,
                    'text': evidence, 'verified': verified,
                    'queued_from': None})
    return out


_LLM_PROMPT = (
    '下面是一节课一段时间的语音转写（带时间与说话人）。请抽取教师组织'
    '课堂活动的指令事件，只输出 JSON，不要解释。格式：'
    '{"events":[{"start":指令开始秒,"end":指令结束秒,'
    '"activity":"上台分享/自主学习/小组讨论/随堂测试",'
    '"kind":"start或end（end表示活动结束指令）",'
    '"expected_seconds":教师提到的预计时长秒数或null,'
    '"confidence":0到1,'
    '"evidence":"教师原话逐字摘录，不要改写概括，系统会与转写逐字核对，'
    '对不上的事件会被丢弃"}]}。没有指令事件时输出 {"events":[]}。'
    '注意区分：独立完成练习是自主学习不是测试；限时答题/不许交流是随堂测试；'
    '请看黑板是授课不是上台分享；提到下节课/考试规则/假设情形不算正在组织的活动；'
    '“先独立思考然后小组讨论”是两个先后事件，分别给出。\n\n')

_LLM_SCHEMA = {
    'type': 'object',
    'properties': {'events': {'type': 'array', 'items': {
        'type': 'object',
        'properties': {
            'start': {'type': 'number'}, 'end': {'type': 'number'},
            'activity': {'type': 'string'}, 'kind': {'type': 'string'},
            'expected_seconds': {'type': ['number', 'null']},
            'confidence': {'type': 'number'},
            'evidence': {'type': 'string'}},
        'required': ['start', 'end', 'activity', 'kind', 'evidence']}}},
    'required': ['events']}


def _ollama_probe():
    """探测本机 Ollama 并选模型；不可用返回 (None, None)。

    默认只认 gemma4:e4b（用户本地已装的模型），避免误用机器上
    其他用途的模型；CLASSROOM_OLLAMA_MODEL 可指定别的，
    CLASSROOM_OLLAMA=0 关闭自动探测，CLASSROOM_OLLAMA_URL
    可指向局域网另一台机器。探测失败不缓存，下次分析再试。
    """
    if os.environ.get('CLASSROOM_OLLAMA', '1') == '0':
        return None, None
    base = os.environ.get(
        'CLASSROOM_OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/')
    want = os.environ.get('CLASSROOM_OLLAMA_MODEL', 'gemma4:e4b')
    try:
        with urllib.request.urlopen(base + '/api/tags', timeout=2) as resp:
            tags = json.loads(resp.read().decode('utf-8'))
    except Exception:
        return None, None
    names = [m.get('name') for m in tags.get('models', [])]
    if want in names:
        return base, want
    print(f'[activity] 本机 Ollama 无 {want}（现有 {names}），'
          '跳过语义抽取；可用 CLASSROOM_OLLAMA_MODEL 指定')
    return None, None


def _llm_chunk_ollama(base, model, lines):
    body = json.dumps({
        'model': model, 'stream': False, 'think': False,
        'format': _LLM_SCHEMA, 'keep_alive': '10m',
        'options': {'temperature': 0, 'num_ctx': 16384,
                    'num_predict': 2048},
        'messages': [{'role': 'user',
                      'content': _LLM_PROMPT + '\n'.join(lines)}],
    }).encode()
    req = urllib.request.Request(
        base + '/api/chat', data=body,
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    return data['message']['content']


def _llm_events(rows, dur, meta=None):
    """语义模型抽取指令事件；失败返回 None 走规则。

    两条路径：配置了 CLASSROOM_LLM_BASE_URL/MODEL 时走 OpenAI
    兼容接口（整节一次）；否则自动探测本机 Ollama（默认
    gemma4:e4b），按 10 分钟分块、块间重叠 60 秒逐块抽取——
    整节转写一次塞入会超默认上下文被截断，分块也让每块的
    指令判断更聚焦。注意：转写文本会发送到所配置接口；本地
    Ollama 不出网，配置云端 API 前请确认授权与数据合规。
    """
    base = os.environ.get('CLASSROOM_LLM_BASE_URL', '').rstrip('/')
    model = os.environ.get('CLASSROOM_LLM_MODEL', '')
    stats = {'model': None, 'chunks': 0, 'events': 0, 'failed_chunks': 0}
    if base and model:
        stats['model'] = model
        lines = [f"[{r[0]:.0f}-{r[1]:.0f}][{'教师' if r[3] else '学生'}]{r[2]}"
                 for r in rows if r[2].strip()]
        body = json.dumps({'model': model, 'temperature': 0,
                           'messages': [{'role': 'user',
                                         'content': _LLM_PROMPT
                                         + '\n'.join(lines)}]}).encode()
        req = urllib.request.Request(
            base + '/chat/completions', data=body,
            headers={'Content-Type': 'application/json'})
        key = os.environ.get('CLASSROOM_LLM_API_KEY', '')
        if key:
            req.add_header('Authorization', 'Bearer ' + key)
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            raw = data['choices'][0]['message']['content']
        except Exception as e:
            print(f'[activity] 语义模型抽取失败，回退规则: {e}')
            if meta is not None:
                meta['llm'] = stats
            return None
        stats['chunks'] = 1
        events = _parse_llm_events(raw, dur, rows=rows)
        stats['events'] = len(events)
        if meta is not None:
            meta['llm'] = stats
        return events or None

    base, model = _ollama_probe()
    if not base:
        if meta is not None:
            meta['llm'] = stats
        return None
    stats['model'] = model
    print(f'[activity] 本机 Ollama {model} 语义抽取指令事件（分块）…')
    events, t = [], 0.0
    while t < dur:
        chunk = [r for r in rows if r[2].strip()
                 and t - 60 <= r[0] < t + 600]
        if chunk:
            lines = [f"[{r[0]:.0f}-{r[1]:.0f}]"
                     f"[{'教师' if r[3] else '学生'}]{r[2]}" for r in chunk]
            stats['chunks'] += 1
            try:
                raw = _llm_chunk_ollama(base, model, lines)
                events.extend(_parse_llm_events(raw, dur, rows=rows))
            except Exception as e:
                stats['failed_chunks'] += 1
                print(f'[activity] Ollama 分块抽取失败（{t:.0f}s 起）: {e}')
        t += 600
    # 重叠区同一指令会被抽两次：同活动 30 秒内去重（与规则合并同口径）
    dedup = []
    for e in sorted(events, key=lambda x: x['start']):
        if any(m['kind'] == e['kind'] and m.get('act') == e.get('act')
               and abs(m['start'] - e['start']) < 30 for m in dedup):
            continue
        dedup.append(e)
    stats['events'] = len(dedup)
    print(f"[activity] Ollama 抽取完成：{stats['chunks']} 块，"
          f"证据核对后事件 {len(dedup)} 条，"
          f"失败块 {stats['failed_chunks']}")
    if meta is not None:
        meta['llm'] = stats
    return dedup or None


def _merge_events(rule_events, llm_events):
    """规则与语义模型事件取并集（旧版 LLM 一有结果就丢弃规则开始
    指令，LLM 漏抽的活动会整段消失）。

    同活动、时间接近（30s 内）的事件视为同一指令：保留规则事件的
    时间与原话（确定性来源），强度取两者较高再小幅加成（双来源
    互证）；LLM 独有事件保留但强度封顶 1.25，低于规则强指令，
    避免单个语义判断压过明确的规则证据。
    """
    if not llm_events:
        return rule_events, 'rules'
    merged = [dict(e) for e in rule_events]
    for e in llm_events:
        dup = None
        for m in merged:
            if m['kind'] != e['kind'] or abs(m['start'] - e['start']) >= 30:
                continue
            if e['kind'] == 'start' and m.get('act') != e.get('act'):
                continue
            dup = m
            break
        if dup is not None:
            dup['strength'] = min(1.6, max(dup['strength'],
                                           e['strength']) + 0.15)
            if dup.get('expected') is None and e.get('expected'):
                dup['expected'] = e['expected']
        else:
            e = dict(e)
            e['strength'] = min(e['strength'], 1.25)
            merged.append(e)
    merged.sort(key=lambda e: e['start'])
    return merged, 'llm+rules'


# ---------------- 1G 内小模型组合（三路投票补指令） ----------------

_SMALL_KEY2ACT = {'stage': STAGE, 'self': SELF, 'discuss': DISCUSS,
                  'test': TEST}
# 英语课无中文语义模型：宽松触发词圈候选，0.6B 分类确认（两信号一致）
_EN_CANDIDATE = re.compile(
    r'\b(discuss|partner|group|pair|own|yourself|present|share|show|front|'
    r'board|quiz|test|listen|read|write|think|talk|check|answer)\b', re.I)


def _small_guarded(text, act, lang):
    """小模型候选的语境防护（与规则同口径的简化版）：将来时/讲规则/
    否定/回顾不构成正在组织的活动。"""
    if lang == 'en':
        return bool(re.search(_EN_GUARD, text, re.I))
    if re.search(_ZH_RULE_GUARD, text):
        return True
    if re.search(_ZH_GUARD, text) and not re.search(_ZH_NOW, text):
        return True
    if act == DISCUSS and re.search(_ZH_NEG_DISCUSS, text):
        return True
    if act == SELF and re.search(_ZH_NEG_SELF, text):
        return True
    if re.search(r'(通过|刚才|刚刚|已经).{0,12}(讨论|探讨|交流|测试|分享|展示)',
                 text):
        return True
    if act == DISCUSS and re.search(r'(我们|咱们)(来|一起)(讨论|交流)', text) \
            and not re.search(r'小组|同桌|分组', text):
        return True
    return False


def augment_small_model_events(rows, dual, lang, rule_events, meta):
    """规则 + bge 语义 + 分类器三路投票补指令事件（默认免 Ollama）。

    - 语义与规则同活动命中 → 规则事件强度小幅加成（双来源互证，
      每事件最多加成一次）；
    - 语义与分类器一致且规则未命中 → 新增事件（强度 1.15，
      低于规则强指令）；英语课以触发词+分类器一致为准；
    - 单路命中只记 meta['small_model_candidates'] 供复核，不进状态机；
    - 语义模型不可用时原样返回规则事件。
    """
    from pipeline import small_models as SM
    stats = {'enabled': SM.enabled(), 'backend': SM.backend(),
             'semantic': False, 'chat_calls': 0,
             'candidates': 0, 'added': 0, 'boosted': 0}
    meta['small_models'] = stats
    meta['small_model_candidates'] = []
    if not stats['enabled']:
        return rule_events
    # 候选单位用原始教师行而非合并句：指令常紧跟授课句被合并，
    # 整句语义会被授课内容稀释（真实 bge 实测合并后相似度跌破阈值）
    utts = [{'start': r[0], 'end': r[1], 'text': r[2]}
            for r in rows if r[3] and len(r[2].strip()) >= 4]
    if not utts:
        return rule_events
    candidates = []  # (utt, act or None, sim or None)
    if lang == 'zh':
        votes = SM.semantic_votes([u['text'] for u in utts])
        if votes is None:
            print('[activity] 小模型语义投票不可用，回退纯规则')
            return rule_events
        stats['semantic'] = True
        for u, v in zip(utts, votes):
            # lecture 是负类原型，只挡候选不产生候选；阈值经真实
            # bge 校准：变体说法 0.60-0.79、授课句可达 0.66，
            # 故 0.62 圈候选、新增另需分类器一致
            if v and v['act'] in _SMALL_KEY2ACT \
                    and v['sim'] >= 0.62 and v['margin'] >= 0.03:
                candidates.append((u, _SMALL_KEY2ACT[v['act']], v['sim']))
        candidates.sort(key=lambda c: -c[2])
    else:
        seen = set()
        for u in utts:
            if _EN_CANDIDATE.search(u['text']) \
                    and u['text'] not in seen:
                seen.add(u['text'])
                candidates.append((u, None, None))
    events = [dict(e) for e in rule_events]
    boosted_ids = set()
    for u, act, sim in candidates:
        if act is not None and _small_guarded(u['text'], act, lang):
            continue
        # 规则已命中同活动（45s 内）：语义互证加成，不重复建事件
        dup = None
        if act is not None:
            for e in events:
                if e['kind'] == 'start' and e.get('act') == act \
                        and abs(e['start'] - u['start']) < 45:
                    dup = e
                    break
        if dup is not None:
            if id(dup) not in boosted_ids:
                boosted_ids.add(id(dup))
                dup['strength'] = min(1.6, dup['strength'] + 0.1)
                stats['boosted'] += 1
            continue
        # 英语课规则已命中附近活动时不浪费分类调用
        if act is None and any(
                e['kind'] == 'start' and abs(e['start'] - u['start']) < 45
                for e in events):
            continue
        if stats['chat_calls'] >= 20:
            break
        stats['candidates'] += 1
        stats['chat_calls'] += 1
        label = SM.classify_candidate(u['text'])
        chat_act = _NAME2ACT.get(label) if label else None
        agree = chat_act in (STAGE, SELF, DISCUSS, TEST) and \
            (act is None or chat_act == act)
        if agree and not _small_guarded(u['text'], chat_act, lang):
            if any(e['kind'] == 'start' and e.get('act') == chat_act
                   and abs(e['start'] - u['start']) < 60 for e in events):
                continue
            events.append({
                'start': u['start'], 'end': u['end'], 'act': chat_act,
                'kind': 'start', 'strength': 1.15,
                'expected': _parse_duration(u['text'], lang),
                'text': _clause(u['text'], 0), 'queued_from': None,
                'source': 'small-models'})
            stats['added'] += 1
        elif len(meta['small_model_candidates']) < 20:
            meta['small_model_candidates'].append({
                'start': round(u['start'], 1), 'text': u['text'][:60],
                'semantic_act': ACT_NAME.get(act) if act else None,
                'semantic_sim': sim, 'chat_label': label})
    events.sort(key=lambda e: e['start'])
    if stats['added'] or stats['boosted']:
        print(f"[activity] 小模型投票：新增指令 {stats['added']} 条，"
              f"互证加成 {stats['boosted']} 条")
    return events


# ---------------- 窗口证据与状态机解码 ----------------

def _window_features(rows, windows, a, b, unknown=frozenset(),
                     acoustic=None, student_speakers=None):
    span = max(b - a, 1e-6)
    t_speech = s_speech = 0.0
    stu_segs, stu_short, t_segs = 0, 0, 0
    for i, r in enumerate(rows):
        ov = min(r[1], b) - max(r[0], a)
        if ov <= 0 or i in unknown:
            # 声纹待核段不计入师生证据（此前全被当学生，讨论/上台易误判）
            continue
        if r[3]:
            t_speech += ov
            t_segs += 1
        else:
            s_speech += ov
            stu_segs += 1
            if r[1] - r[0] <= 6:
                stu_short += 1
    # 不同学生说话人数：5 秒窗口太短装不下轮替，扩到 ±7.5s 看子簇分布。
    # 一名学生持续讲（上台）vs 多名学生轮替（讨论）靠这个区分；
    # 无子聚类数据（log-mel 回退/旧报告）时为 0，打分保持中性。
    stu_speakers, stu_dominant = 0, 0.0
    if student_speakers:
        by_speaker = {}
        for i, r in enumerate(rows):
            if r[3] or i in unknown or i >= len(student_speakers):
                continue
            k = student_speakers[i]
            if k is None or k < 0:
                continue
            ov = min(r[1], b + 7.5) - max(r[0], a - 7.5)
            if ov > 0:
                by_speaker[k] = by_speaker.get(k, 0.0) + ov
        if by_speaker:
            stu_speakers = len(by_speaker)
            stu_dominant = max(by_speaker.values()) / sum(by_speaker.values())
    # 声学证据：有声但 ASR 没归属到任何人的部分，多半是转不出来的
    # 多人低声交谈；murmur_excess 是“中低能量持续声”扣掉清晰发言后
    # 的部分。无声学数据时全为 0，打分与旧版一致。
    ac_active = ac_murmur = ac_loud = 0.0
    if acoustic:
        ac_active = float(acoustic.get('active_ratio') or 0.0)
        ac_murmur = float(acoustic.get('murmur_ratio') or 0.0)
        ac_loud = float(acoustic.get('loud_ratio') or 0.0)
    teacher_ratio = min(t_speech / span, 1.0)
    student_ratio = min(s_speech / span, 1.0)
    ws = [w for w in windows if a - 2 <= w.get('t0', 0) < b]

    def med(key, default=0.0):
        vals = sorted(w[key] for w in ws if w.get(key) is not None)
        return vals[len(vals) // 2] if vals else default

    return {
        'teacher_ratio': teacher_ratio,
        'student_ratio': student_ratio,
        'stu_segs': stu_segs,
        't_segs': t_segs,
        'stu_short_ratio': stu_short / stu_segs if stu_segs else 0.0,
        'stu_speakers': stu_speakers,
        'stu_dominant': round(stu_dominant, 3),
        'ac_active': ac_active,
        'ac_murmur': ac_murmur,
        'ac_loud': ac_loud,
        'murmur_excess': round(ac_murmur * (1.0 - ac_loud), 3),
        'untranscribed': round(max(
            0.0, ac_active - teacher_ratio - student_ratio), 3),
        'silence': max(0.0, 1.0 - (t_speech + s_speech) / span),
        'write_ratio': med('write_ratio'),
        'handup_ratio': med('handup_ratio'),
        'standing': med('standing'),
        'n_teacher_zone': med('n_teacher_zone'),
        # 人物追踪：学生轨迹迁移进讲台区（旧画面缓存无此字段 → 0 中性）
        'podium_student': max((w.get('podium_student', 0) for w in ws),
                              default=0),
        'podium_arrival': max((w.get('podium_arrival', 0) for w in ws),
                              default=0),
        'cut': min((w.get('cut', 1.0) for w in ws), default=1.0),
    }


def _instruction_priors(events, t):
    """时刻 t 各活动状态的指令先验分。最新指令覆盖旧指令，结束指令清零。

    防劫持：活动进行中老师巡视提及的弱关键词（讨论时说“注意练习题”、
    测试时说“自己检查一下”）不能顶掉正在进行的强指令状态；只有活动
    已接近预计时长、或新指令本身够强时才允许切换。
    """
    active = None  # (act, strength, active_from, expiry, ttl)
    lecture_boost = 0.0
    def _eff(e):
        return e['start'] if e['kind'] == 'end' else (e['queued_from'] or e['end'])
    for e in sorted(events, key=_eff):
        if e['kind'] == 'end':
            if e['start'] <= t:
                # 特定结束（如请坐）只清对应活动，不误清讨论/测试
                if (active and e['start'] >= active[2] - 1
                        and (e['act'] is None or e['act'] == active[0])):
                    active = None
                    if t - e['start'] < 30:
                        lecture_boost = max(lecture_boost, 1.2)
            continue
        start_at = e['queued_from'] if e['queued_from'] else e['end']
        if start_at > t:
            continue
        _floor = {SELF: 90, DISCUSS: 45, STAGE: 60, TEST: 120}.get(e['act'], 60)
        ttl = max(e['expected'] or _DEFAULT_TTL.get(e['act'], 360), _floor)
        if active and start_at < active[3] and e['act'] != active[0]:
            age = start_at - active[2]
            # 弱提及不劫持：新指令弱于现状态且现活动还没接近预计时长
            if e['strength'] < 1.0 and active[1] >= 1.0:
                continue
            if (e['strength'] < 1.35 and active[1] >= 1.35
                    and age < active[4] * 0.8):
                continue
        if active and e['act'] == active[0] and start_at < active[3]:
            # 同活动重复指令：刷新时长、保留较强强度
            active = (e['act'], max(active[1], e['strength']), active[2],
                      max(active[3], start_at + ttl * 1.35), max(active[4], ttl))
        else:
            # 预计时长后保留 35% 缓冲，活动常超时
            active = (e['act'], e['strength'], start_at,
                      start_at + ttl * 1.35, ttl)
    priors = {s: 0.0 for s in STATES}
    priors[LECTURE] += lecture_boost
    if active and t < active[3]:
        act, strength, start_at, expiry, ttl = active
        age = t - start_at
        if age < ttl * 0.85:
            decay = 1.0
        else:
            decay = max(0.18, 1.0 - 0.82 * (age - ttl * 0.85) / max(expiry - ttl * 0.85, 1.0))
        priors[act] += 2.1 * strength * decay
    return priors, (active[0] if active and t < active[3] else None)


def _emission(f, priors):
    frag = min(f['stu_segs'] / 3.0, 1.0) * (0.4 + 0.6 * f['stu_short_ratio'])
    alternation = min(f.get('t_segs', 0), f['stu_segs'], 2)
    dominant = f['student_ratio'] if f['stu_segs'] <= 2 else f['student_ratio'] * 0.5
    scores = {
        LECTURE: 0.4 + 3.2 * f['teacher_ratio'] + 0.8 * f['handup_ratio']
                 + 0.6 * alternation - 1.2 * f['student_ratio'],
        # 无讲台区/站立证据时额外扣分：齐读、座位长回答不判上台，
        # 真上台指令的先验足以补偿画面漏检
        STAGE: -2.4 + 2.8 * dominant - 1.6 * f['teacher_ratio']
               + (1.1 if f['n_teacher_zone'] >= 2 else 0.0)
               + (0.7 if f['standing'] >= 1 else 0.0)
               - (1.0 if f['n_teacher_zone'] < 2 and f['standing'] < 1 else 0.0),
        SELF: -0.4 + 2.2 * f['write_ratio'] + 1.0 * f['silence']
              - 1.8 * f['student_ratio'] - 1.2 * f['teacher_ratio'],
        DISCUSS: -0.9 + 1.7 * frag + 1.5 * f['student_ratio']
                 - 5.0 * max(0.0, f['student_ratio'] - 0.5)
                 - 2.6 * f['teacher_ratio'] - 0.6 * alternation
                 - 0.8 * f['write_ratio'],
        TEST: -1.0 + 2.4 * f['write_ratio'] + 1.3 * f['silence']
              - 2.4 * f['student_ratio'] - 1.0 * f['teacher_ratio'],
        OTHER: -1.3 + 2.2 * f['silence'] * (1.0 - f['write_ratio'])
               + (0.9 if f['cut'] < 0.5 else 0.0)
               - 1.5 * f['teacher_ratio'] - 1.5 * f['student_ratio'],
    }
    # 声学 + 不同学生说话人数证据（无数据时全为 0，与旧版打分一致）：
    # 持续中低能量嗡嗡声 + 有声但转不出来 → 多人低声讨论；
    # ≥3 名不同学生轮替 → 讨论而非上台；只有 1 名学生持续讲 → 上台。
    murmur = f.get('murmur_excess', 0.0)
    untranscribed = min(f.get('untranscribed', 0.0), 0.8)
    n_speakers = f.get('stu_speakers', 0)
    scores[DISCUSS] += 1.5 * murmur + 1.1 * untranscribed
    scores[STAGE] -= 0.8 * murmur
    scores[SELF] -= 1.1 * murmur + 0.7 * untranscribed
    scores[TEST] -= 1.3 * murmur + 0.9 * untranscribed
    scores[OTHER] -= 0.8 * murmur
    if n_speakers >= 3:
        scores[DISCUSS] += 0.9
        scores[STAGE] -= 0.9
    elif n_speakers == 2:
        scores[DISCUSS] += 0.45
    elif n_speakers == 1 and f['student_ratio'] > 0.3:
        scores[STAGE] += 0.5
    # 人物追踪：学生轨迹进入讲台区是上台分享的直接画面证据；
    # 教师+学生在讲台问答仍可能是授课，所以对授课只小幅扣分
    if f.get('podium_student'):
        scores[STAGE] += 1.6
        scores[DISCUSS] -= 0.7
        scores[SELF] -= 0.7
        scores[TEST] -= 0.7
        scores[LECTURE] -= 0.5
    if f.get('podium_arrival'):
        scores[STAGE] += 0.8
    for s in STATES:
        scores[s] += priors.get(s, 0.0)
    return scores


def _viterbi(emissions):
    """emissions: 每窗口 {state: score} → 状态序列。"""
    if not emissions:
        return []
    dp = [{s: emissions[0][s] for s in STATES}]
    back = []
    for i in range(1, len(emissions)):
        cur, bk = {}, {}
        for s in STATES:
            best_prev, best_val = None, None
            for p in STATES:
                val = dp[i - 1][p] - (0.0 if p == s else _TRANSITION)
                if best_val is None or val > best_val:
                    best_prev, best_val = p, val
            cur[s] = best_val + emissions[i][s]
            bk[s] = best_prev
        dp.append(cur)
        back.append(bk)
    state = max(STATES, key=lambda s: dp[-1][s])
    seq = [state]
    for bk in reversed(back):
        state = bk[state]
        seq.append(state)
    return list(reversed(seq))


def _reason(act, a, b, feats_list, events):
    n = max(len(feats_list), 1)
    avg = lambda k: sum(f[k] for f in feats_list) / n
    ev = [e for e in events if e['kind'] == 'start' and e['act'] == act
          and e['end'] <= b and (e['queued_from'] or e['end']) >= a - 90]
    parts = []
    if ev:
        parts.append(f"指令「{ev[-1]['text'][:36]}」")
    if act == LECTURE:
        parts.append(f"教师语音占比 {avg('teacher_ratio') * 100:.0f}%")
    elif act == STAGE:
        parts.append(f"学生持续发言占比 {avg('student_ratio') * 100:.0f}%")
        if avg('n_teacher_zone') >= 1.5:
            parts.append('讲台区多人')
        if max((f.get('stu_speakers', 0) for f in feats_list), default=0) == 1:
            parts.append('单一学生持续发言')
        if any(f.get('podium_student') for f in feats_list):
            parts.append('学生轨迹进入讲台区')
    elif act == DISCUSS:
        parts.append(f"学生碎语 {sum(f['stu_segs'] for f in feats_list)} 段")
        n_spk = max((f.get('stu_speakers', 0) for f in feats_list), default=0)
        if n_spk >= 2:
            parts.append(f"{n_spk} 名学生轮替发言")
        if avg('murmur_excess') >= 0.35:
            parts.append('持续低声交谈声')
    elif act in (SELF, TEST):
        parts.append(f"伏案比例 {avg('write_ratio') * 100:.0f}%")
        parts.append(f"静默占比 {avg('silence') * 100:.0f}%")
    else:
        parts.append('证据不足，需回放确认')
    return '；'.join(parts)


def build_acts(rows, windows, dur, meta=None):
    """rows + 画面窗口 → acts（全片覆盖）。指令事件与置信度写入 meta。"""
    meta = meta if meta is not None else {}
    lang = meta.get('lang') or 'zh'
    dual = meta.get('dual') or {}
    if dur <= 0:
        return [[0.0, 0.0, OTHER, '时长为零，需回放确认']]
    rule_events = extract_instruction_events(rows, dual, lang)
    rule_events = augment_small_model_events(rows, dual, lang,
                                             rule_events, meta)
    events, source = _merge_events(rule_events,
                                   _llm_events(rows, dur, meta))
    sm = meta.get('small_models') or {}
    if sm.get('added') or sm.get('boosted'):
        source += '+small'
    meta['instruction_events'] = [
        {k: e[k] for k in ('start', 'end', 'act', 'kind', 'strength',
                           'expected', 'text')} for e in events]
    meta['activity_source'] = source

    unknown = frozenset((meta or {}).get('speaker_unknown') or [])
    acoustic = meta.get('acoustic') or []
    student_speakers = meta.get('student_speakers') or []
    n_win = max(1, int(dur // WIN) + (1 if dur % WIN else 0))
    feats, emissions = [], []
    for i in range(n_win):
        a, b = i * WIN, min((i + 1) * WIN, dur)
        ac = acoustic[i] if i < len(acoustic) else None
        f = _window_features(rows, windows or [], a, b, unknown,
                             acoustic=ac, student_speakers=student_speakers)
        priors, _ = _instruction_priors(events, (a + b) / 2)
        feats.append(f)
        emissions.append(_emission(f, priors))
    # 窗口特征落盘进报告：人工修订后可直接当训练样本，不必重跑管线
    meta['activity_windows'] = [
        {k: (round(v, 3) if isinstance(v, float) else v)
         for k, v in f.items()} for f in feats]
    seq = _viterbi(emissions)

    # 窗口序列 → 段；<10s 碎段并入相邻更长段
    segs = []
    for i, s in enumerate(seq):
        a, b = i * WIN, min((i + 1) * WIN, dur)
        if segs and segs[-1][2] == s:
            segs[-1][1] = b
            segs[-1][3].append(i)
        else:
            segs.append([a, b, s, [i]])
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, seg in enumerate(segs):
            if seg[1] - seg[0] >= 10:
                continue
            left = segs[i - 1] if i > 0 else None
            right = segs[i + 1] if i < len(segs) - 1 else None
            if left and (not right or left[1] - left[0] >= right[1] - right[0]):
                left[1] = seg[1]
                left[3].extend(seg[3])
            elif right:
                right[0] = seg[0]
                right[3] = seg[3] + right[3]
            else:
                break
            del segs[i]
            changed = True
            break
    # 无指令支撑的短活动段多为误判碎片（授课问答中学生长回答+站立尖峰
    # 冒出的十几秒“上台”、齐读冒出的短“讨论”）：<25s 且附近无该活动
    # 开始指令的，并入相邻更长段；有指令支撑的短活动（如30秒小组核对）保留
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, seg in enumerate(segs):
            a, b, act = seg[0], seg[1], seg[2]
            if act == LECTURE or b - a >= 25:
                continue
            supported = any(e['kind'] == 'start' and e['act'] == act
                            and a - 90 <= (e['queued_from'] or e['end']) <= b
                            for e in events)
            if supported:
                continue
            left = segs[i - 1] if i > 0 else None
            right = segs[i + 1] if i < len(segs) - 1 else None
            if left and (not right or left[1] - left[0] >= right[1] - right[0]):
                left[1] = seg[1]
                left[3].extend(seg[3])
            elif right:
                right[0] = seg[0]
                right[3] = seg[3] + right[3]
            else:
                break
            del segs[i]
            changed = True
            break
    # 相邻同标签再合并
    merged = []
    for seg in segs:
        if merged and merged[-1][2] == seg[2]:
            merged[-1][1] = seg[1]
            merged[-1][3].extend(seg[3])
        else:
            merged.append(seg)

    # 边界吸附：5 秒网格边界吸附到附近指令结束时刻/语音段边界，
    # 活动起止与真实指令/发言对齐（吸附后段长 <5s 则放弃该吸附）
    snap_points = sorted({round(e['end'], 2) for e in events
                          if e['kind'] == 'start'}
                         | {round(r[0], 2) for r in rows}
                         | {round(r[1], 2) for r in rows})
    for i in range(len(merged) - 1):
        boundary = merged[i][1]
        near = [t for t in snap_points if abs(t - boundary) <= 4]
        if not near:
            continue
        t = min(near, key=lambda x: abs(x - boundary))
        if t - merged[i][0] >= 5 and merged[i + 1][1] - t >= 5:
            merged[i][1] = merged[i + 1][0] = t

    acts, confidences = [], []
    for a, b, s, idxs in merged:
        margins = []
        for i in idxs:
            others = [v for k, v in emissions[i].items() if k != s]
            margins.append(emissions[i][s] - max(others) if others else emissions[i][s])
        margin = sum(margins) / max(len(margins), 1)
        conf = round(1.0 / (1.0 + pow(2.71828, -margin)), 3)
        confidences.append(conf)
        reason = _reason(s, a, b, [feats[i] for i in idxs], events)
        if conf < 0.62 and s != OTHER:
            reason += '（低置信，需复核）'
        acts.append([round(a, 2), round(b, 2), s, reason])
    if acts:
        acts[0][0] = 0.0
        acts[-1][1] = round(dur, 2)
        for i in range(len(acts) - 1):
            acts[i][1] = acts[i + 1][0]
    meta['activity_confidence'] = confidences
    return acts
