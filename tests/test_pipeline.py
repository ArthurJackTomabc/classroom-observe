"""Exercise orchestration and cache invalidation with stub models."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_all
from pipeline import asr, dual_asr, extract, fuse, sense_asr, speaker, vision
import build_report


def test_pipeline_cache():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / 'lesson.mp4'
        source.write_bytes(b'first')
        calls = {'asr': 0, 'vision': 0, 'dual': 0, 'en_recover': 0}
        def transcribe(*args, **kwargs):
            calls['asr'] += 1
            result = asr.Transcript([[0, 2, 'hello class']])
            result.lang = 'en'
            return result
        def frames(path, out, fps):
            Path(out).mkdir(parents=True)
            (Path(out) / 'f000001.jpg').write_bytes(b'frame')
        def analyze(path, dur, out, progress=None):
            calls['vision'] += 1
            result = {'windows': [], 'model': 'fake'}
            Path(out).write_text(json.dumps(result))
            return result
        def no_dual(*args, **kwargs):
            calls['dual'] += 1
            raise AssertionError('English must not use Chinese ASR')
        def en_recover(*args, **kwargs):
            calls['en_recover'] += 1
            return []
        def zh_recover(*args, **kwargs):
            raise AssertionError('English must not use Chinese gap recovery')
        with patch.object(run_all, 'CACHE', str(root / 'cache')), \
             patch.object(run_all, 'REPORTS', str(root / 'reports')), \
             patch.object(run_all, '_duration', return_value=2), \
             patch.object(extract, 'extract_audio'), patch.object(extract, 'extract_frames', side_effect=frames), \
             patch.object(sense_asr, 'transcribe',
                          side_effect=RuntimeError('SenseVoice 模型缺失')), \
             patch.object(asr, 'transcribe', side_effect=transcribe), \
             patch.object(asr, 'recover_gaps_whisper', side_effect=en_recover), \
             patch.object(dual_asr, 'recover_gaps', side_effect=zh_recover), \
             patch.object(dual_asr, 'transcribe_segments', side_effect=no_dual), \
             patch.object(speaker, 'assign_speakers_ex', return_value=([0], 0, {})), \
             patch.object(vision, 'analyze', side_effect=analyze), \
             patch.object(build_report, 'build', return_value='report.html'):
            run_all.run(str(source), attach_media=False)
            run_all.run(str(source), attach_media=False)
            assert calls == {'asr': 1, 'vision': 1, 'dual': 0, 'en_recover': 2}, calls
            source.write_bytes(b'second')
            run_all.run(str(source), attach_media=False)
            assert calls == {'asr': 2, 'vision': 2, 'dual': 0, 'en_recover': 3}, calls
            data = json.loads(next((root / 'reports').glob('*.json')).read_text())
            assert data['lang'] == 'en'


def test_zh_whisper_fallback_not_cached():
    """SenseVoice 不可用回退 Whisper 的中文结果不得写 ASR 缓存，
    否则重新分析永远重试不到 SenseVoice。"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / 'lesson.mp4'
        source.write_bytes(b'zh-lesson')
        calls = {'sense': 0, 'whisper': 0}
        def sense(wav, progress=None):
            calls['sense'] += 1
            if calls['sense'] == 1:
                raise RuntimeError('模型下载失败')
            rows = sense_asr.Transcript([[0, 2, '同学们好']])
            rows.lang = 'zh'
            return rows
        def whisper(*args, **kwargs):
            calls['whisper'] += 1
            rows = asr.Transcript([[0, 2, '同学们好']])
            rows.lang = 'zh'
            return rows
        def frames(path, out, fps):
            Path(out).mkdir(parents=True)
            (Path(out) / 'f000001.jpg').write_bytes(b'frame')
        def analyze(path, dur, out, progress=None):
            result = {'windows': [], 'model': 'fake'}
            Path(out).write_text(json.dumps(result))
            return result
        with patch.object(run_all, 'CACHE', str(root / 'cache')), \
             patch.object(run_all, 'REPORTS', str(root / 'reports')), \
             patch.object(run_all, '_duration', return_value=2), \
             patch.object(extract, 'extract_audio'), patch.object(extract, 'extract_frames', side_effect=frames), \
             patch.object(sense_asr, 'transcribe', side_effect=sense), \
             patch.object(asr, 'transcribe', side_effect=whisper), \
             patch.object(dual_asr, 'recover_gaps', return_value=[]), \
             patch.object(dual_asr, 'transcribe_segments', return_value={}), \
             patch.object(speaker, 'assign_speakers_ex', return_value=([0], 0, {})), \
             patch.object(vision, 'analyze', side_effect=analyze), \
             patch.object(build_report, 'build', return_value='report.html'):
            run_all.run(str(source), attach_media=False)
            run_all.run(str(source), attach_media=False)
            # 第二次必须重试 SenseVoice 并成功，而不是命中 Whisper 回退缓存
            assert calls == {'sense': 2, 'whisper': 1}, calls
            data = json.loads(next((root / 'reports').glob('*.json')).read_text())
            assert data['meta']['asr_engine'] == 'sensevoice', data['meta']

if __name__ == '__main__':
    test_pipeline_cache()
    test_zh_whisper_fallback_not_cached()
    print('ALL PASS')
