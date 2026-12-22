"""Model-free regression tests for ASR language handling and VAD-region segmentation."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import asr

# 默认两个 VAD 语音区间：[0,1]s 与 [3,4]s
_VAD = [{'start': 0, 'end': 16000}, {'start': 48000, 'end': 64000}]


def _mock_model(detected='en'):
    class Model:
        def detect_language(self, audio=None, **kw):
            assert isinstance(audio, np.ndarray), 'detect_language 需要音频数组'
            return detected, 0.99, [(detected, 0.99)]
        def transcribe(self, audio, **kwargs):
            self.kwargs = kwargs
            self.last_len = len(audio)
            # 切片转写：时间戳相对切片起点
            return iter([SimpleNamespace(start=0, end=len(audio) / 16000.0, text=' hello ')]), \
                SimpleNamespace(language=kwargs.get('language', detected),
                                duration=len(audio) / 16000.0, language_probability=0.99)
    return Model()


def _run(m, audio_sec=5, **kw):
    with patch.object(asr, '_load_model', return_value=m), \
         patch('faster_whisper.audio.decode_audio',
               return_value=np.zeros(16000 * audio_sec, np.float32)), \
         patch('faster_whisper.vad.get_speech_timestamps', return_value=_VAD):
        return asr.transcribe('example.wav', **kw)


def test_auto_detect_injects_prompt():
    m = _mock_model('en')
    result = _run(m)
    assert result == [[0, 1, 'hello'], [3, 4, 'hello']]
    assert result.lang == 'en'
    assert m.kwargs['initial_prompt'] == asr.EN_PROMPT
    assert m.kwargs['language'] == 'en'
    assert m.kwargs['vad_filter'] is False


def test_auto_detect_zh_prompt():
    m = _mock_model('zh')
    result = _run(m)
    assert result.lang == 'zh'
    assert m.kwargs['initial_prompt'] == asr.ZH_PROMPT
    assert m.kwargs['language'] == 'zh'


def test_explicit_language_skips_detect():
    m = _mock_model('zh')
    def fail_detect(**kw):
        raise AssertionError('显式语言不应再预检')
    m.detect_language = fail_detect
    result = _run(m, language='en')
    assert result.lang == 'en'
    assert m.kwargs['initial_prompt'] == asr.EN_PROMPT


def test_detect_failure_falls_back():
    m = _mock_model('en')
    def broken(**kw):
        raise RuntimeError('boom')
    m.detect_language = broken
    result = _run(m)
    assert result.lang == 'zh'  # 预检失败默认 zh
    assert m.kwargs['initial_prompt'] is None
    assert m.kwargs['language'] is None


def test_vad_region_segmentation():
    # 每个 VAD 区间只解码自己的切片：时间戳加回偏移、钳制在区间内、不重叠
    class Model:
        def detect_language(self, audio=None, **kw):
            return 'en', 0.99, []
        def transcribe(self, audio, **kw):
            self.seen = getattr(self, 'seen', [])
            self.seen.append(len(audio))
            # 切片内相对时间戳，模拟越界（-0.5 / +0.5）验证钳制
            dur = len(audio) / 16000.0
            return iter([SimpleNamespace(start=-0.5, end=dur + 0.5, text=' utterance ')]), \
                SimpleNamespace(language='en', duration=dur, language_probability=0.99)
    m = Model()
    result = _run(m)
    assert result == [[0, 1, 'utterance'], [3, 4, 'utterance']], result
    # 每个切片长度≈区间+padding，远小于全片（5s），证明未对全片提特征
    assert all(L < 16000 * 2 for L in m.seen), m.seen


def test_short_region_skipped():
    vad = [{'start': 0, 'end': 3200}]  # 0.2s < 0.3s 阈值
    m = _mock_model('en')
    with patch.object(asr, '_load_model', return_value=m), \
         patch('faster_whisper.audio.decode_audio', return_value=np.zeros(16000, np.float32)), \
         patch('faster_whisper.vad.get_speech_timestamps', return_value=vad):
        result = asr.transcribe('example.wav')
    assert result == []


def test_recover_gaps_whisper_absolute_timestamps():
    class Model:
        def transcribe(self, audio, **kw):
            assert kw['vad_filter'] is False
            assert kw['language'] == 'en'
            dur = len(audio) / 16000.0
            return iter([SimpleNamespace(start=0, end=dur / 2, text=' recovered '),
                         SimpleNamespace(start=dur / 2, end=dur + 5, text=' tail ')]), \
                SimpleNamespace(language='en', duration=dur, language_probability=0.99)
    with patch.object(asr, '_load_model', return_value=Model()), \
         patch.object(asr, '_MODEL_CACHE', Model()), \
         patch('pipeline.vad.uncovered_speech', return_value=[(10.0, 14.0)]), \
         patch('pipeline.vad.read_wav', return_value=np.zeros(16000 * 20, np.float32)):
        rows = asr.recover_gaps_whisper('x.wav', [[0, 9, 'a']], lang='en')
    # 缺口[10,14]，切片[9.75,14.25] off=9.75：recovered→[10,12]，tail 钳制→[12,14]
    assert rows == [[10.0, 12.0, 'recovered'], [12.0, 14.0, 'tail']], rows


def test_recover_gaps_whisper_no_gaps():
    with patch('pipeline.vad.uncovered_speech', return_value=[]):
        assert asr.recover_gaps_whisper('x.wav', [[0, 9, 'a']], lang='en') == []


def test_split_words_by_pause():
    W = lambda word, a, b: SimpleNamespace(word=word, start=a, end=b)
    words = [W(' Work', 0.0, 0.4), W(' in', 0.4, 0.6), W(' pairs.', 0.6, 1.0),
             W(' I', 2.2, 2.4), W(' think', 2.4, 2.8), W(' so.', 2.8, 3.1)]
    rows = asr._split_words(words, off=10.0, lo=10.0, hi=14.0)
    assert rows == [[10.0, 11.0, 'Work in pairs.'], [12.2, 13.1, 'I think so.']], rows


if __name__ == '__main__':
    test_auto_detect_injects_prompt()
    test_auto_detect_zh_prompt()
    test_explicit_language_skips_detect()
    test_detect_failure_falls_back()
    test_vad_region_segmentation()
    test_short_region_skipped()
    test_recover_gaps_whisper_absolute_timestamps()
    test_recover_gaps_whisper_no_gaps()
    test_split_words_by_pause()
    print('ALL PASS')