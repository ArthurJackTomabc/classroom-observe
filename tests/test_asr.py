"""Model-free regression test for the first ASR run."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import asr


def test_transcribe_attaches_language():
    class Model:
        def transcribe(self, path, **kwargs):
            assert kwargs['initial_prompt'] is None
            return iter([SimpleNamespace(start=0, end=1, text=' hello ')]), SimpleNamespace(language='en', duration=1)
    with patch.object(asr, '_load_model', return_value=Model()):
        result = asr.transcribe('example.mp4')
    assert result == [[0, 1, 'hello']]
    assert result.lang == 'en'

if __name__ == '__main__':
    test_transcribe_attaches_language()
    print('ALL PASS')
