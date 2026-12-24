# -*- coding: utf-8 -*-
"""1G 内小模型组合测试：语义投票、0.6B 分类解析、三路投票、降级。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pipeline import activity as A
from pipeline import small_models as SM


def test_semantic_votes_cosine():
    # 假向量：原型按活动给正交基，候选文本给 discuss 方向
    basis = {'stage': [1, 0, 0, 0, 0], 'self': [0, 1, 0, 0, 0],
             'discuss': [0, 0, 1, 0, 0], 'test': [0, 0, 0, 1, 0],
             'lecture': [0, 0, 0, 0, 1]}
    proto_act = {}
    for act, phrases in SM.PROTOTYPES.items():
        for p in phrases:
            proto_act[p] = act

    def fake_embed(texts):
        return [basis[proto_act[t]] if t in proto_act else [0, 0, 0.9, 0.1, 0]
                for t in texts]

    votes = SM.semantic_votes(['凑一起碰碰想法'], embed_fn=fake_embed)
    assert votes[0]['act'] == 'discuss' and votes[0]['sim'] > 0.9, votes
    assert SM.semantic_votes(['x'], embed_fn=lambda t: None) is None
    print('ok semantic_votes')


def test_classify_parse():
    assert SM.classify_candidate(
        'x', chat_fn=lambda p: '{"activity": "小组讨论"}') == '小组讨论'
    assert SM.classify_candidate('x', chat_fn=lambda p: '不是JSON') is None
    assert SM.classify_candidate(
        'x', chat_fn=lambda p: '{"activity": "自由活动"}') is None
    print('ok classify_parse')


def test_local_char_classifier_and_tokenizer():
    # 默认后端免 Ollama：字符分类器直接分类
    assert SM.backend() == 'local'
    assert SM.classify_candidate('前后左右凑一凑碰碰想法') == '小组讨论'
    assert SM.classify_candidate('请大家看黑板听我讲') == '教师授课'
    assert SM.classify_candidate('把试卷发下去闭卷完成') == '随堂测试'
    # WordPiece 分词：中文逐字、英文子词、未知回退
    vocab = {'[CLS]': 0, '[SEP]': 1, '[UNK]': 2, '讨': 3, '论': 4,
             'dis': 5, '##cuss': 6}
    assert SM._encode('讨论', vocab) == [0, 3, 4, 1]
    assert SM._encode('discuss', vocab) == [0, 5, 6, 1]
    print('ok local_classifier_tokenizer')


def _augment(rows, votes, label):
    orig_votes, orig_chat = SM.semantic_votes, SM.classify_candidate
    SM.semantic_votes = lambda texts: votes
    SM.classify_candidate = lambda text: label
    try:
        meta = {}
        rule = A.extract_instruction_events(rows, {}, 'zh')
        events = A.augment_small_model_events(rows, {}, 'zh', rule, meta)
        return events, meta
    finally:
        SM.semantic_votes, SM.classify_candidate = orig_votes, orig_chat


def test_two_votes_add_event():
    # 规则词表没命中的讨论说法：语义+0.6B 一致 → 新增讨论事件
    rows = [[0, 8, '前后左右凑一凑，把你们的想法碰一碰', True, -1, -1],
            [10, 60, '嗯对就是这样', False, -1, -1]]
    votes = [{'act': 'discuss', 'sim': 0.72, 'margin': 0.12}]
    events, meta = _augment(rows, votes, '小组讨论')
    added = [e for e in events if e.get('source') == 'small-models']
    assert len(added) == 1 and added[0]['act'] == A.DISCUSS, events
    assert meta['small_models']['added'] == 1, meta
    print('ok two_votes_add')


def test_single_vote_no_event_and_guard():
    rows = [[0, 8, '前后左右凑一凑，把你们的想法碰一碰', True, -1, -1]]
    votes = [{'act': 'discuss', 'sim': 0.72, 'margin': 0.12}]
    events, meta = _augment(rows, votes, '教师授课')  # 0.6B 不认 → 不新增
    assert not [e for e in events if e.get('source') == 'small-models'], events
    assert meta['small_model_candidates'], meta
    # 将来时语境：两路一致也不新增
    rows2 = [[0, 8, '下节课前后左右凑一凑碰碰想法', True, -1, -1]]
    events2, _ = _augment(rows2, votes, '小组讨论')
    assert not [e for e in events2 if e.get('source') == 'small-models'], events2
    print('ok single_vote_and_guard')


def test_rule_boost_and_degrade():
    rows = [[0, 8, '现在小组讨论三分钟', True, -1, -1]]
    votes = [{'act': 'discuss', 'sim': 0.8, 'margin': 0.2}]
    events, meta = _augment(rows, votes, '小组讨论')
    starts = [e for e in events if e['kind'] == 'start']
    assert len(starts) == 1 and starts[0]['strength'] > 1.5, events
    assert meta['small_models']['boosted'] == 1, meta
    # 语义不可用（Ollama 未装）→ 原样回退规则
    orig = SM.semantic_votes
    SM.semantic_votes = lambda texts: None
    try:
        meta2 = {}
        rule = A.extract_instruction_events(rows, {}, 'zh')
        out = A.augment_small_model_events(rows, {}, 'zh', rule, meta2)
        assert out == rule and meta2['small_models']['added'] == 0, out
    finally:
        SM.semantic_votes = orig
    print('ok boost_and_degrade')


def test_yolo_fallback_to_n():
    import tempfile
    from pipeline import config as C
    from pipeline import vision
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, 'weights'))
        n_path = os.path.join(td, 'weights', 'yolo11n-pose.onnx')
        open(n_path, 'wb').write(b'x')
        old_models, old_model = C.MODELS, C.YOLO_MODEL
        old_env = os.environ.get('CLASSROOM_YOLO_DOWNLOAD')
        C.MODELS, C.YOLO_MODEL = td, 'yolo11s-pose'
        os.environ['CLASSROOM_YOLO_DOWNLOAD'] = '0'
        vision._EFFECTIVE_MODEL = None
        try:
            assert vision.ensure_onnx() == n_path
            assert vision.effective_model() == 'yolo11n-pose'
        finally:
            C.MODELS, C.YOLO_MODEL = old_models, old_model
            vision._EFFECTIVE_MODEL = None
            if old_env is None:
                os.environ.pop('CLASSROOM_YOLO_DOWNLOAD', None)
            else:
                os.environ['CLASSROOM_YOLO_DOWNLOAD'] = old_env
    print('ok yolo_fallback')


if __name__ == '__main__':
    test_semantic_votes_cosine()
    test_classify_parse()
    test_local_char_classifier_and_tokenizer()
    test_two_votes_add_event()
    test_single_vote_no_event_and_guard()
    test_rule_boost_and_degrade()
    test_yolo_fallback_to_n()
    print('ALL PASS')
