# -*- coding: utf-8 -*-
"""1G 内小模型组合：bge 语义匹配 + Qwen3-0.6B 候选验证（本地 Ollama）。

设计约束（用户 2026-12-23 定的 1G 上限）：
- qwen3:0.6b 约 523MB，只对单句候选做六选一分类，不通读转写自由抽取；
- znbang/bge:small-zh-v1.5-q8_0 约 26MB，教师句与活动原型句语义匹配；
- 两者都经本地 Ollama（127.0.0.1）调用，文本不出本机；
- Ollama 未装/模型未拉/超时一律返回 None，上层回退纯规则，不阻塞分析。
判定在 activity.augment_small_model_events：规则、语义、0.6B 三路投票，
至少两路一致才新增/加成指令事件，单路命中只记候选供复核。
"""
import json
import math
import os
import urllib.request

# 活动原型句：语义匹配的锚点。刻意用多种说法（含口语变体），
# 与规则正则互补——正则抓关键词，原型抓“意思像但词没命中”的说法。
PROTOTYPES = {
    'stage': [
        '请一位同学到讲台前面来给大家讲一讲',
        '谁愿意上来把你的做法展示给大家看',
        '请小组代表站到前面汇报你们的成果',
        '到黑板上把这道题的解法写出来',
        '请你当小老师给大家分享一下思路',
    ],
    'self': [
        '先自己安静地看书思考几分钟',
        '大家独立完成下面的练习不要交谈',
        '自己先把这段材料读一遍整理一下',
        '拿出练习本自己动手算一算写一写',
        '给大家一点时间自己消化刚才讲的内容',
    ],
    'discuss': [
        '前后左右四个人凑在一起商量商量',
        '和你的同桌互相说说各自的想法',
        '以小组为单位交流一下你们的看法',
        '大家分组讨论讨论这个问题怎么解决',
        '两个人一组互相检查一下对方的答案',
    ],
    'test': [
        '现在开始限时答题不许交流说话',
        '把试卷发下去闭卷完成这几道题',
        '接下来小测一下大家掌握得怎么样',
        '听写几个生词写在练习本上交上来',
        '安静地独立答题时间到了停笔交卷',
    ],
}

ACT_KEYS = ('stage', 'self', 'discuss', 'test')


def _env(name, default):
    v = os.environ.get(name)
    return v if v not in (None, '') else default


def enabled():
    return _env('CLASSROOM_SMALL_MODELS', '1') == '1'


def ollama_url():
    return _env('CLASSROOM_OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/')


def embed_model():
    return _env('CLASSROOM_SMALL_EMBED_MODEL',
                'znbang/bge:small-zh-v1.5-q8_0')


def chat_model():
    return _env('CLASSROOM_SMALL_CHAT_MODEL', 'qwen3:0.6b')


def _post(path, body, timeout):
    req = urllib.request.Request(
        ollama_url() + path,
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


_AVAILABLE = None


def available_models():
    """探测本地 Ollama 已拉取的模型名集合；不可达返回 None（结果缓存）。"""
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    try:
        req = urllib.request.Request(ollama_url() + '/api/tags')
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        _AVAILABLE = {m.get('name', '') for m in data.get('models', [])}
    except Exception:
        _AVAILABLE = None
    return _AVAILABLE


def _model_present(name):
    models = available_models()
    if models is None:
        return False
    return any(m == name or m.split(':')[0] == name.split(':')[0]
               and name.split(':')[-1] in m for m in models)


def embed_texts(texts):
    """批量文本 → 向量列表；Ollama/模型不可用返回 None。"""
    if not texts or not _model_present(embed_model()):
        return None
    try:
        data = _post('/api/embed',
                     {'model': embed_model(), 'input': list(texts)},
                     timeout=60)
        vecs = data.get('embeddings')
        if not vecs or len(vecs) != len(texts):
            return None
        return vecs
    except Exception as e:
        print(f'[small] 语义模型调用失败，跳过语义投票: {e}')
        return None


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (na * nb)


def semantic_votes(texts, embed_fn=None):
    """每条文本 → {act, sim, margin} 或 None（无把握/模型不可用）。

    sim 为与该活动原型句的最大余弦相似度；margin 为与第二名活动的
    差。阈值在调用方判定，这里只给原始分数，方便测试与调参。
    """
    embed_fn = embed_fn or embed_texts
    proto_texts, proto_acts = [], []
    for act in ACT_KEYS:
        for phrase in PROTOTYPES[act]:
            proto_texts.append(phrase)
            proto_acts.append(act)
    vecs = embed_fn(list(texts) + proto_texts)
    if not vecs or len(vecs) != len(texts) + len(proto_texts):
        return None
    text_vecs, proto_vecs = vecs[:len(texts)], vecs[len(texts):]
    out = []
    for tv in text_vecs:
        best = {}
        for pv, act in zip(proto_vecs, proto_acts):
            sim = _cosine(tv, pv)
            if act not in best or sim > best[act]:
                best[act] = sim
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        act, sim = ranked[0]
        margin = sim - ranked[1][1] if len(ranked) > 1 else sim
        out.append({'act': act, 'sim': round(sim, 3),
                    'margin': round(margin, 3)})
    return out


_CLASSIFY_SCHEMA = {
    'type': 'object',
    'properties': {
        'activity': {
            'type': 'string',
            'enum': ['上台分享', '自主学习', '小组讨论', '随堂测试',
                     '教师授课', '无指令'],
        },
    },
    'required': ['activity'],
}


def classify_candidate(text, chat_fn=None):
    """0.6B 对单句教师话做六选一分类；不可用/解析失败返回 None。

    只给单句、不给整节转写：小模型做窄分类可靠，做长文抽取会漏会编。
    输出用 JSON schema 锁死枚举，温度 0，关思考模式省时。
    """
    if chat_fn is None:
        if not _model_present(chat_model()):
            return None
        chat_fn = _ollama_chat
    prompt = (
        '判断下面这句教师课堂用语正在组织哪种活动，只输出 JSON。\n'
        '分类标准：学生到讲台/黑板前讲或展示=上台分享；'
        '学生自己看书思考做练习=自主学习；学生之间互相交流商量=小组讨论；'
        '限时答题/听写/不许交流=随堂测试；教师自己讲解提问=教师授课；'
        '提到下节课、考试规则、假设情形或回顾刚才的活动=无指令。\n'
        f'教师原话：{text}')
    try:
        raw = chat_fn(prompt)
    except Exception as e:
        print(f'[small] 0.6B 分类调用失败，跳过该候选: {e}')
        return None
    if not raw:
        return None
    try:
        label = json.loads(raw).get('activity', '')
    except (ValueError, TypeError, AttributeError):
        return None
    return label if label in _CLASSIFY_SCHEMA['properties']['activity']['enum'] else None


def _ollama_chat(prompt):
    data = _post('/api/chat', {
        'model': chat_model(),
        'messages': [{'role': 'user', 'content': prompt}],
        'stream': False,
        'think': False,
        'format': _CLASSIFY_SCHEMA,
        'options': {'temperature': 0, 'num_ctx': 2048},
    }, timeout=60)
    return (data.get('message') or {}).get('content', '')
