"""SenseVoice 中文主引擎：语种探针、标签清理、模型下载/回退（mock sherpa）。"""
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from pipeline import sense_asr
from pipeline import config as C
from pipeline import vad


class FakeStream:
    def __init__(self, rec):
        self.rec = rec
        self.result = SimpleNamespace(text='', lang='')

    def accept_waveform(self, sr, samples):
        self.n = len(samples)


class FakeRec:
    """按创建时的 language 返回预设文本，模拟 sherpa SenseVoice 结果。"""

    def __init__(self, language, script):
        self.language = language
        self.script = script  # [(text, lang), ...] 依次消费
        self.i = 0

    def create_stream(self):
        return FakeStream(self)

    def decode_streams(self, streams):
        for s in streams:
            text, lang = self.script[min(self.i, len(self.script) - 1)]
            self.i += 1
            s.result = SimpleNamespace(text=text, lang=lang)


def _run(script_by_lang, regions=((0, 2), (3, 5), (6, 8))):
    created = []

    def fake_recognizer(language):
        created.append(language)
        return FakeRec(language, script_by_lang[language])

    with patch.object(sense_asr, '_recognizer', side_effect=fake_recognizer), \
         patch.object(sense_asr, '_speech_regions', return_value=list(regions)), \
         patch.object(vad, 'read_wav', return_value=np.zeros(16000 * 10, dtype=np.float32)):
        rows = sense_asr.transcribe('fake.wav')
    return rows, created


def test_zh_primary():
    rows, created = _run({
        'auto': [('请同学们小组讨论三分钟。', 'zh')] * 3,
        'zh': [('<|zh|><|NEUTRAL|>请同学们小组讨论三分钟。', 'zh'),
               ('<|zh|>讨论完请举手。', 'zh'),
               ('', 'zh')],
    })
    assert created == ['auto', 'zh'], created
    assert rows.lang == 'zh' and rows.engine == 'sensevoice'
    # 标签被清理、空段被过滤
    assert [r[2] for r in rows] == ['请同学们小组讨论三分钟。', '讨论完请举手。'], rows


def test_en_probe_hands_back():
    rows, created = _run({
        'auto': [('Now listen to the tape carefully.', 'en')] * 3,
    })
    assert created == ['auto']  # 不全片解码，直接交回 Whisper
    assert rows.lang == 'en' and list(rows) == []


def test_vote_fallback_without_lang_tags():
    assert sense_asr._vote_lang([(0, 1, '这是一节语文课我们来读课文', '')]) == 'zh'
    assert sense_asr._vote_lang([(0, 1, 'hello class', '')]) == 'en'
    # 中英混排以文本量占优为准
    assert sense_asr._vote_lang([(0, 1, '请看这个function的图象', 'zh'),
                                 (1, 2, 'ok', 'en')]) == 'zh'


def test_ensure_model_download_and_offline():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model_dir = root / 'models' / sense_asr.MODEL_NAME
        # 造一个真实 tar.bz2 冒充官方包
        pkg_src = root / 'pkg' / sense_asr.MODEL_NAME
        pkg_src.mkdir(parents=True)
        (pkg_src / 'model.int8.onnx').write_bytes(b'fake')
        (pkg_src / 'tokens.txt').write_text('a 0\n', encoding='utf-8')
        tar_path = root / 'model.tar.bz2'
        with tarfile.open(tar_path, 'w:bz2') as tf:
            tf.add(pkg_src, arcname=sense_asr.MODEL_NAME)

        import io

        class FakeResp(io.BytesIO):
            headers = {'Content-Length': str(tar_path.stat().st_size)}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.close()

        def fake_urlopen(req, timeout=None):
            assert timeout == 30  # 停滞超时，防止下载卡住挂死分析任务
            return FakeResp(tar_path.read_bytes())

        with patch.object(C, 'MODELS', str(root / 'models')), \
             patch.object(C, 'SENSEVOICE_DIR', str(model_dir)), \
             patch.object(C, 'SENSEVOICE_DOWNLOAD', True), \
             patch('urllib.request.urlopen', side_effect=fake_urlopen):
            assert sense_asr.ensure_model() == str(model_dir)
            assert sense_asr.model_ready()
            # 已就绪时不再下载
            with patch('urllib.request.urlopen',
                       side_effect=AssertionError('不应重复下载')):
                assert sense_asr.ensure_model() == str(model_dir)
        # 离线模式模型缺失 → 明确报错（调用方回退 Whisper）
        with patch.object(C, 'SENSEVOICE_DIR', str(root / 'nope')), \
             patch.object(C, 'SENSEVOICE_DOWNLOAD', False):
            try:
                sense_asr.ensure_model()
                raise AssertionError('应抛 RuntimeError')
            except RuntimeError as e:
                assert '自动下载已关闭' in str(e)


def test_norm_lang_and_token_split():
    # sherpa 语种标签是 '<|zh|>' 形式（旧版直接比 'zh' 永不命中）
    assert sense_asr._norm_lang('<|zh|>') == 'zh'
    assert sense_asr._norm_lang('<|en|>') == 'en'
    assert sense_asr._vote_lang([(0, 1, 'hello', 'en'), (1, 2, '你好世界这节课', 'zh')]) in ('zh', 'en')
    # 逐字时间戳切段：句末标点+停顿切、长停顿切
    tokens = list('请同学们小组讨论。') + list('老师我们组好了')
    ts = [i * 0.25 for i in range(9)] + [3.2 + i * 0.25 for i in range(7)]
    sub = sense_asr._split_tokens(tokens, ts, offset=10.0, lo=9.9, hi=15.0)
    assert [t for _a, _b, t in sub] == ['请同学们小组讨论。', '老师我们组好了'], sub
    assert sub[0][0] == 10.0 and sub[1][0] == 13.2
    # 无时间戳不切
    assert sense_asr._split_tokens(tokens, None, 0, 0, 9) is None
    assert sense_asr._split_tokens(tokens, ts[:-1], 0, 0, 9) is None


if __name__ == '__main__':
    test_zh_primary()
    test_en_probe_hands_back()
    test_vote_fallback_without_lang_tags()
    test_ensure_model_download_and_offline()
    test_norm_lang_and_token_split()
    print('ALL PASS')
