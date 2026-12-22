"""原子落盘 + dual 缓存损坏降级 + SenseVoice 模型缓存。"""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import dual_asr, sense_asr
from pipeline.io_utils import atomic_write_json, atomic_write_text


def test_atomic_write():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'sub' / 'x.json'
        atomic_write_json(str(p), {'a': 1})
        assert json.loads(p.read_text(encoding='utf-8')) == {'a': 1}
        atomic_write_text(str(p), 'hello')
        assert p.read_text(encoding='utf-8') == 'hello'
        # 不留临时文件
        assert [f.name for f in p.parent.iterdir()] == ['x.json']


def test_dual_corrupt_cache_recomputes():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'dual.json'
        out.write_text('{"truncated": ', encoding='utf-8')  # 进程被杀的截断文件
        fake = [{'a': 0, 'b': 1, 'text': '你好'}]
        with patch.object(dual_asr, '_recognizer', return_value=object()), \
             patch.object(dual_asr, '_read_wav', return_value=[0.0] * 16000), \
             patch.object(dual_asr, '_decode_ranges', return_value=fake) as dec:
            # transcribe_segments 不走 _decode_ranges，改测其重算路径：
            # 直接验证损坏缓存不抛 JSONDecodeError 而是进入重算（mock 内部解码）
            import numpy as np
            with patch.object(dual_asr, '_read_wav',
                              return_value=np.zeros(32000, dtype=np.float32)):
                class Rec:
                    def create_stream(self):
                        class S:
                            def accept_waveform(self, sr, y):
                                pass
                            class result:
                                text = '你好'
                        return S()
                    def decode_streams(self, streams):
                        pass
                with patch.object(dual_asr, '_recognizer', return_value=Rec()):
                    got = dual_asr.transcribe_segments('x.wav', [[0, 1, '你好']], str(out))
        assert got[0]['text'] == '你好'
        assert json.loads(out.read_text(encoding='utf-8'))[0]['text'] == '你好'


def test_recognizer_cached():
    sense_asr._REC_CACHE.clear()
    calls = []

    class FakeSherpa:
        class OfflineRecognizer:
            @staticmethod
            def from_sense_voice(**kw):
                calls.append(kw['language'])
                return object()

    with patch.dict(sys.modules, {'sherpa_onnx': FakeSherpa}), \
         patch.object(sense_asr, 'ensure_model', return_value='/tmp/model'):
        a = sense_asr._recognizer('zh')
        b = sense_asr._recognizer('zh')
        c = sense_asr._recognizer('auto')
    assert a is b and a is not c
    assert calls == ['zh', 'auto']
    sense_asr._REC_CACHE.clear()


if __name__ == '__main__':
    test_atomic_write()
    test_dual_corrupt_cache_recomputes()
    test_recognizer_cached()
    print('ALL PASS')
