# -*- coding: utf-8 -*-
"""1G 内小模型组合（默认免 Ollama）：bge ONNX 语义匹配 + 字符分类器。

默认后端 local，不需要装任何服务：
- bge-small-zh-v1.5 量化 ONNX（约 24MB）经已有依赖 onnxruntime 直跑，
  教师句与活动原型句做语义匹配；模型缺失时自动下载（可关）；
- 第三票是字符 n-gram 逻辑回归分类器（scikit-learn 已有依赖，
  用内置课堂指令说法训练，无模型文件），对单句做六选一分类。
总新增约 24MB（+姿态 s 模型 20MB），远低于 1G 上限。

可选后端 ollama（CLASSROOM_SMALL_BACKEND=ollama）：语义走 Ollama
bge、第三票走 qwen3:0.6b 单句分类，适合已装 Ollama 的机器；
未装/未拉模型时返回 None，上层回退纯规则。

判定在 activity.augment_small_model_events：规则、语义、分类器
三路投票，至少两路一致才新增/加成指令事件，单路命中只记候选。
真实 bge 校准（2026-12-23 本地实测）：变体指令说法相似度
0.60-0.79，普通授课句最高约 0.66 且多被授课原型/分类器挡下，
故语义只负责圈候选，最终新增必须第三票一致。
"""
import json
import math
import os
import re
import urllib.request

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_BGE_DIR = os.path.join(_ROOT, 'models', 'bge-small-zh-v1.5')
_BGE_ONNX = os.path.join(_BGE_DIR, 'model_quantized.onnx')
_BGE_VOCAB = os.path.join(_BGE_DIR, 'vocab.txt')
_BGE_ONNX_URL = ('https://huggingface.co/Xenova/bge-small-zh-v1.5/'
                 'resolve/main/onnx/model_quantized.onnx')
_BGE_VOCAB_URL = ('https://huggingface.co/BAAI/bge-small-zh-v1.5/'
                  'resolve/main/vocab.txt')

# 活动原型句：语义匹配的锚点。含授课原型作负类——“请看黑板”与
# 上台原型相似度不低，有授课原型竞争才能挡下。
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
    'lecture': [
        '请大家看黑板听老师讲解这道题',
        '我们一起来分析这个公式的推导过程',
        '注意看大屏幕上这个图形的变化',
        '刚才讲的这个知识点大家要记住',
        '我再给大家演示一遍这个步骤',
    ],
}
ACT_KEYS = ('stage', 'self', 'discuss', 'test', 'lecture')

# 字符分类器训练说法：每类含口语变体与易混负例。数据量小但任务窄，
# 字符 n-gram 对中文指令短句足够；与语义向量是不同特征来源。
TRAIN_PHRASES = {
    '上台分享': [
        '请一位同学上台讲一讲', '谁来前面展示一下你的做法',
        '请小组代表上来汇报', '到黑板上写出解题过程',
        '哪位同学愿意到前面来分享', '请你当小老师给大家讲讲',
        '上来把你的答案写给大家看', '请第一组派代表到讲台前',
        '谁愿意站到前面说说你的思路', '请同学到前面演示一下',
        'come to the front and present', 'who wants to share with the class',
        'come up and show us your answer',
    ],
    '自主学习': [
        '先自己看书思考几分钟', '独立完成下面的练习',
        '自己先读一遍这段材料', '拿出练习本自己算一算',
        '安静地自己整理刚才的内容', '给大家五分钟自己消化',
        '先别说话自己把这段看完', '自己动手做一做这几道题',
        '默读课文自己体会', '独立思考不要交谈',
        'work on your own quietly', 'read the text by yourselves',
        'think about it on your own',
    ],
    '小组讨论': [
        '前后左右凑一凑碰碰想法', '和同桌互相说说你的看法',
        '四个人一组商量一下', '分组讨论这个问题',
        '两个人互相检查答案', '小组内交流一下意见',
        '和旁边同学商量商量怎么做', '大家凑在一起讨论讨论',
        '同桌之间交流一下思路', '以小组为单位探讨一下',
        'discuss with your partner', 'work in groups and talk',
        'talk to your partner about it',
    ],
    '随堂测试': [
        '现在开始限时答题不许说话', '把试卷发下去闭卷完成',
        '听写几个生词交上来', '小测一下大家掌握情况',
        '安静独立答题时间到停笔', '这几道题限时完成不许交头接耳',
        '把本子合上我报词你们写', '当堂检测一下这节课内容',
        '考试开始不要交流', '默写生词写完交卷',
        'start the quiz now no talking', 'dictation time write the words',
    ],
    '教师授课': [
        '请大家看黑板听我讲', '我们来看这道题的第二步',
        '注意这个公式的变化', '这个知识点大家要记住',
        '我再演示一遍这个步骤', '看大屏幕上这个图形',
        '先把已知条件列出来', '这个符号表示什么意思',
        '去年中考考过这个题型', '我们一起来分析推导过程',
        'look at the blackboard please', 'let me explain this step',
    ],
    '无指令': [
        '下节课我们再讨论这个问题', '考试的时候不能讨论',
        '刚才小组讨论得很好', '课后把作业交上来',
        '明天我们进行小测验', '如果考试遇到这种题要冷静',
        '上次测试大家错得很多', '回家自己复习一下',
        '以后上台分享要注意声音', '刚才的分享很精彩',
    ],
}


def _env(name, default):
    v = os.environ.get(name)
    return v if v not in (None, '') else default


def enabled():
    return _env('CLASSROOM_SMALL_MODELS', '1') == '1'


def backend():
    return _env('CLASSROOM_SMALL_BACKEND', 'local').lower()


# ---------------- 本地 bge ONNX ----------------

_VOCAB = None
_SESSION = None
_BGE_FAILED = False


def _download(url, path, min_size):
    if _env('CLASSROOM_SMALL_DOWNLOAD', '1') != '1':
        return False
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f'[small] 下载 {os.path.basename(path)} …')
        req = urllib.request.Request(url, headers={'User-Agent': 'classroom-observe'})
        tmp = path + '.part'
        with urllib.request.urlopen(req, timeout=180) as resp, \
                open(tmp, 'wb') as f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
        if os.path.getsize(tmp) < min_size:
            os.remove(tmp)
            print(f'[small] {os.path.basename(path)} 下载不完整，已丢弃')
            return False
        os.replace(tmp, path)
        return True
    except Exception as e:
        print(f'[small] {os.path.basename(path)} 下载失败: {e}')
        return False


def _ensure_bge_files():
    ok = True
    if not os.path.isfile(_BGE_ONNX):
        ok = _download(_BGE_ONNX_URL, _BGE_ONNX, 10 * 1024 * 1024) and ok
    if not os.path.isfile(_BGE_VOCAB):
        ok = _download(_BGE_VOCAB_URL, _BGE_VOCAB, 50 * 1024) and ok
    return ok


def _vocab():
    global _VOCAB
    if _VOCAB is None:
        with open(_BGE_VOCAB, encoding='utf-8') as f:
            _VOCAB = {line.strip(): i for i, line in enumerate(f)}
    return _VOCAB


def _basic_tokens(text):
    out = []
    for ch in str(text).lower():
        if ch.isspace():
            out.append(' ')
        elif '\u4e00' <= ch <= '\u9fff' or not ch.isalnum():
            out.extend([' ', ch, ' '])
        else:
            out.append(ch)
    return ''.join(out).split()


def _wordpiece(token, vocab):
    if token in vocab:
        return [token]
    pieces, start = [], 0
    while start < len(token):
        end, cur = len(token), None
        while start < end:
            sub = token[start:end]
            if start > 0:
                sub = '##' + sub
            if sub in vocab:
                cur = sub
                break
            end -= 1
        if cur is None:
            return ['[UNK]']
        pieces.append(cur)
        start = end
    return pieces


def _encode(text, vocab, max_len=128):
    toks = ['[CLS]']
    for tok in _basic_tokens(text):
        toks.extend(_wordpiece(tok, vocab))
    toks = toks[:max_len - 1] + ['[SEP]']
    unk = vocab.get('[UNK]', 100)
    return [vocab.get(t, unk) for t in toks]


def _bge_session():
    global _SESSION, _BGE_FAILED
    if _SESSION is not None:
        return _SESSION
    if _BGE_FAILED:
        return None
    try:
        if not _ensure_bge_files():
            raise FileNotFoundError('bge 模型文件缺失且下载未成功')
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        _SESSION = ort.InferenceSession(
            _BGE_ONNX, sess_options=so, providers=['CPUExecutionProvider'])
        _vocab()
        print('[small] bge 语义模型已加载（本地 ONNX，约24MB）')
    except Exception as e:
        _BGE_FAILED = True
        print(f'[small] bge 语义模型不可用，跳过语义投票: {e}')
        return None
    return _SESSION


def _embed_local(texts):
    sess = _bge_session()
    if sess is None:
        return None
    import numpy as np
    vocab = _vocab()
    input_names = {i.name for i in sess.get_inputs()}
    vecs = []
    for i in range(0, len(texts), 64):
        batch = texts[i:i + 64]
        enc = [_encode(t, vocab) for t in batch]
        width = max(len(e) for e in enc)
        ids = np.zeros((len(enc), width), dtype=np.int64)
        mask = np.zeros_like(ids)
        for j, e in enumerate(enc):
            ids[j, :len(e)] = e
            mask[j, :len(e)] = 1
        feed = {'input_ids': ids, 'attention_mask': mask}
        if 'token_type_ids' in input_names:
            feed['token_type_ids'] = np.zeros_like(ids)
        out = sess.run(None, feed)[0]
        vecs.extend(out[:, 0, :].tolist())  # bge 用 CLS 池化
    return vecs


# ---------------- 可选 Ollama 后端 ----------------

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


def available_models():
    """探测 Ollama 已拉模型；不可达返回 None。不缓存失败结果：
    用户在服务运行期间装好 Ollama，下次分析应能自动用上。"""
    try:
        req = urllib.request.Request(ollama_url() + '/api/tags')
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        return {m.get('name', '') for m in data.get('models', [])}
    except Exception:
        return None


def _model_present(name):
    models = available_models()
    if models is None:
        return False
    return any(m == name or m.startswith(name + '-') or
               m.startswith(name + ':') for m in models)


def _embed_ollama(texts):
    if not _model_present(embed_model()):
        return None
    try:
        data = _post('/api/embed',
                     {'model': embed_model(), 'input': list(texts)},
                     timeout=60)
        vecs = data.get('embeddings')
        return vecs if vecs and len(vecs) == len(texts) else None
    except Exception as e:
        print(f'[small] Ollama 语义调用失败，跳过语义投票: {e}')
        return None


def embed_texts(texts):
    """批量文本 → 向量列表；模型不可用返回 None。"""
    if not texts:
        return None
    if backend() == 'ollama':
        return _embed_ollama(texts)
    try:
        return _embed_local(texts)
    except Exception as e:
        print(f'[small] bge 推理失败，跳过语义投票: {e}')
        return None


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def semantic_votes(texts, embed_fn=None):
    """每条文本 → {act, sim, margin}；模型不可用返回 None。
    act 可为 lecture（负类），调用方只把四类活动当候选。"""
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


# ---------------- 第三票：字符分类器 / Ollama 0.6B ----------------

_CLASSIFIER = None
_LABELS = ('上台分享', '自主学习', '小组讨论', '随堂测试', '教师授课', '无指令')


def _char_classifier():
    global _CLASSIFIER
    if _CLASSIFIER is not None:
        return _CLASSIFIER
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    texts, labels = [], []
    for label, phrases in TRAIN_PHRASES.items():
        texts.extend(phrases)
        labels.extend([label] * len(phrases))
    proto_label = {'stage': '上台分享', 'self': '自主学习',
                   'discuss': '小组讨论', 'test': '随堂测试',
                   'lecture': '教师授课'}
    for key, phrases in PROTOTYPES.items():
        texts.extend(phrases)
        labels.extend([proto_label[key]] * len(phrases))
    vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 4),
                          sublinear_tf=True, min_df=1)
    clf = LogisticRegression(max_iter=1000, C=4.0, class_weight='balanced')
    clf.fit(vec.fit_transform(texts), labels)
    _CLASSIFIER = (vec, clf)
    return _CLASSIFIER


def _classify_local(text):
    try:
        vec, clf = _char_classifier()
        proba = clf.predict_proba(vec.transform([text]))[0]
        idx = int(proba.argmax())
        # 阈值 0.35：实测变体说法最高类概率 0.41-0.68 且标签正确，
        # 且新增还需语义票一致，单票概率不必过半
        if float(proba[idx]) < 0.35:
            return None
        return str(clf.classes_[idx])
    except Exception as e:
        print(f'[small] 字符分类器失败，跳过该候选: {e}')
        return None


_CLASSIFY_SCHEMA = {
    'type': 'object',
    'properties': {
        'activity': {'type': 'string', 'enum': list(_LABELS)},
    },
    'required': ['activity'],
}


def classify_candidate(text, chat_fn=None):
    """单句六选一分类（第三票）；不可用返回 None。
    默认本地字符分类器；backend=ollama 时用 qwen3:0.6b。"""
    if chat_fn is None and backend() != 'ollama':
        return _classify_local(text)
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
    return label if label in _LABELS else None


def _ollama_chat(prompt):
    data = _post('/api/chat', {
        'model': chat_model(),
        'messages': [{'role': 'user', 'content': prompt}],
        'stream': False,
        'think': False,
        'format': _CLASSIFY_SCHEMA,
        'options': {'temperature': 0, 'num_ctx': 2048},
    }, timeout=30)
    return (data.get('message') or {}).get('content', '')


# ---------------- 教学用语标签分类器（bge 嵌入 + 逻辑回归） ----------------
# 规则模式严谨但追不上说法变体（“这个想法太妙了”“差一点就对了”
# 规则弃权）。替代方案不用再加 MacBERT：复用已集成的 bge 嵌入，
# 在其上训一个多分类头（合成课堂说法起步，后续可用报告修订回流
# 样本重训）。实测留出变体说法概率 0.61-0.99 且标签正确。
# fuse 侧组合策略：规则命中优先，规则弃权时模型概率>=0.55 才补标，
# 模型判 -1（无功能）或低概率保持不归类。
TAG_TRAIN = {
    12: ['同学们好', '大家好', '早上好同学们', '上课起立', '请坐',
         '下课了同学们再见', '同学们上午好', '好我们开始上课',
         '下午好大家', '今天的课就到这里再见', '同学们下午好',
         '准备上课了', '起立同学们好', '请坐下我们开始'],
    9: ['真棒', '太棒了', '回答得非常好', '说得很好', '大家给他掌声',
        '这个想法很棒', '表扬一下这位同学', '做得非常出色', '太厉害了',
        '很好继续加油', '讲得真好', '非常聪明', '好极了大家鼓掌',
        '这个思路太妙了'],
    10: ['答对了', '答错了', '回答正确', '完全正确', '说得对',
         '不对哦再想想', '还差一点', '基本正确', '这个答案是对的',
         '判断得不对', '差一点就对了', '答案不完全对', '回答得不对',
         '这个结果是错的'],
    7: ['请看黑板', '注意看这个图形', '想一想这个问题', '试一试这种方法',
        '观察一下数据', '跟我读一遍', '猜一猜结果', '听一听这段录音',
        '看一看这两个式子', '提示一下大家', '跟着我一起读',
        '先观察再思考', '注意这个符号', '试试看能不能'],
    8: ['感觉怎么样', '难不难', '这节课有趣吗', '你们喜欢吗',
        '有什么感受', '学得开心吗', '容易吗大家', '什么感觉',
        '累不累', '有意思吗', '听懂了感觉如何', '这道题难吗'],
    -1: ['把课本翻到第五页', '这个定理分三步证明', '我们来看这道题',
         '公式代进去计算', '下课后交作业', '这个方法很好理解',
         '总结一下今天的内容', '把已知条件列出来', '明天考试',
         '这个函数的定义域是全体实数', '把作业写在练习本上',
         '我们然后把公式代进去', '注意符号的变化', '翻开书本第十页'],
}
_TAG_CLF = None
_TAG_CLF_FAILED = False


def _tag_classifier(embed_fn):
    global _TAG_CLF, _TAG_CLF_FAILED
    if _TAG_CLF is not None:
        return _TAG_CLF
    if _TAG_CLF_FAILED:
        return None
    texts, labels = [], []
    for label, phrases in TAG_TRAIN.items():
        texts.extend(phrases)
        labels.extend([label] * len(phrases))
    vecs = embed_fn(texts)
    if not vecs or len(vecs) != len(texts):
        _TAG_CLF_FAILED = True
        return None
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=1000, C=4.0, class_weight='balanced')
    clf.fit(vecs, labels)
    _TAG_CLF = clf
    return clf


def classify_language_texts(texts, embed_fn=None):
    """批量教师段 → [(标签idx, 概率)]；模型不可用返回 None。"""
    if not texts:
        return []
    embed_fn = embed_fn or embed_texts
    clf = _tag_classifier(embed_fn)
    if clf is None:
        return None
    vecs = embed_fn(list(texts))
    if not vecs or len(vecs) != len(texts):
        return None
    out = []
    for proba in clf.predict_proba(vecs):
        idx = int(proba.argmax())
        out.append((int(clf.classes_[idx]), round(float(proba[idx]), 3)))
    return out


# 多标签+上下文：每类一个二分类头（One-vs-Rest），输入为
# 上一句+本句+下一句拼接嵌入，训练时用通用课堂句做上下文增广，
# 一句话可同时命中多类（如评价+鼓励、问候+引导、感受+问候）。
TAG_MULTI = [
    ('答对了，说得真好', [10, 9]), ('回答正确，非常棒', [10, 9]),
    ('不错，那你再想想还有别的办法吗', [9, 10]),
    ('同学们好，今天我们先观察一下这个图形', [12, 7]),
    ('大家好，请看黑板上的题目', [12, 7]),
    ('这节课学得开心吗，下课了同学们再见', [8, 12]),
    ('感觉难不难，我们再试一试', [8, 7]),
    ('说得很好，大家给他掌声', [9, 10]),
    ('请坐，我们来看这道题想一想', [12, 7]),
    ('太棒了，完全正确', [9, 10]),
]
_TAG_MULTI_CLFS = None
_CTX_POOL = ['我们来看这道题', '把已知条件列出来', '大家注意符号',
             '这个公式代进去', '翻开课本', '',
             # 强功能句也作上下文出现，教模型只给本句打标、
             # 不被上下句的问候/鼓励污染（实测无此增广会串标）
             '同学们好', '真棒', '答对了', '请看黑板', '难不难',
             '下课了同学们再见']


def _combine(cur, prev, nxt):
    # 本句权重 0.7、上下句各 0.15：上下文只作辅助，
    # 拼接文本会让上下句的强功能词串标到本句（实测）
    return [0.7 * c + 0.15 * p + 0.15 * n
            for c, p, n in zip(cur, prev, nxt)]


def _tag_multi_classifiers(embed_fn):
    global _TAG_MULTI_CLFS, _TAG_CLF_FAILED
    if _TAG_MULTI_CLFS is not None:
        return _TAG_MULTI_CLFS
    if _TAG_CLF_FAILED:
        return None
    import random
    rng = random.Random(0)
    examples = []  # (cur_text, set(labels))
    for label, phrases in TAG_TRAIN.items():
        for ph in phrases:
            examples.append((ph, {label} if label != -1 else set()))
    for text, labs in TAG_MULTI:
        examples.extend([(text, set(labs))] * 3)
    pool_vecs = embed_fn(_CTX_POOL)
    cur_vecs = embed_fn([t for t, _ in examples])
    if not pool_vecs or not cur_vecs \
            or len(cur_vecs) != len(examples):
        _TAG_CLF_FAILED = True
        return None
    vecs, label_sets = [], []
    for (text, labs), cv in zip(examples, cur_vecs):
        for _ in range(3):
            vecs.append(_combine(cv, rng.choice(pool_vecs),
                                 rng.choice(pool_vecs)))
            label_sets.append(labs)
    from sklearn.linear_model import LogisticRegression
    clfs = {}
    for label in (7, 8, 9, 10, 12):
        y = [1 if label in labs else 0 for labs in label_sets]
        clfs[label] = LogisticRegression(
            max_iter=1000, C=4.0, class_weight='balanced').fit(vecs, y)
    _TAG_MULTI_CLFS = clfs
    return clfs


def classify_language_multilabel(contexts, embed_fn=None):
    """[(prev,cur,next)] → [[(标签idx,概率),...],...]（未过滤阈值）；
    模型不可用返回 None。"""
    if not contexts:
        return []
    embed_fn = embed_fn or embed_texts
    clfs = _tag_multi_classifiers(embed_fn)
    if clfs is None:
        return None
    flat = [t for ctx in contexts for t in (ctx[1], ctx[0], ctx[2])]
    flat_vecs = embed_fn(flat)
    if not flat_vecs or len(flat_vecs) != len(flat):
        return None
    vecs = [_combine(flat_vecs[i], flat_vecs[i + 1], flat_vecs[i + 2])
            for i in range(0, len(flat), 3)]
    out = []
    for vec in vecs:
        out.append([(label, round(float(
            clf.predict_proba([vec])[0][1]), 3))
            for label, clf in sorted(clfs.items())])
    return out
