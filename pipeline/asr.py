# -*- coding: utf-8 -*-
"""语音转写：faster-whisper（本地模型优先，默认自动挑 turbo-int8 / small）。

v3 改进（转写准确性）：
- 自动语言检测用全片音频（language_detection_segments 调大），不再只看前 30s。
- 解码加幻觉抑制阈值：no_speech_threshold / log_prob / compression_ratio，
  并跳过 whisper 标记 no_speech 的段；温度回退阶梯保留但只在低质量时触发。
- 转写直接用抽好的 16k wav（与声纹/VAD 同源），避免视频容器音轨解码差异。
- VAD 参数放宽（min_silence 400ms），减少短停顿切断句子。
- 语言映射不再把日语/粤语等一律折叠成 zh：非中英文按 whisper 原语言解码，
  报告侧按 zh/en 词表兜底（fuse.detect_lang 按字符构成判定）。
"""
import os
import time

from pipeline.cuda_setup import setup as _cuda_setup
from pipeline import config as C

# 课堂热词：initial_prompt 会引导解码偏向这些词（whisper 原生机制）
ZH_PROMPT = (
    "这是一节数学课堂。关键词：幂函数，单调性，奇偶性，定义域，值域，"
    "解析式，函数图象，指数，对数，三角函数，导数，数列，概率，"
    "立体几何，解析几何，空间向量，坐标法，直线，斜率，倾斜角，方程，"
    "请同学们，举手，讨论一下，练习题，作业本。"
)
EN_PROMPT = (
    "This is an English-taught math class. Key terms: quadratic function, "
    "parabola, vertex, axis of symmetry, coefficient, exponent, logarithm, "
    "please look at the graph, discuss with your partner, well done."
)


_MODEL_CACHE = None


def _get_model():
    """模块级单例：主转写与补段共用同一份 Whisper，不再重复加载。"""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = _load_model()
    return _MODEL_CACHE


def _load_model():
    _cuda_setup()
    from faster_whisper import WhisperModel
    path = C.whisper_model_path()
    device, compute = C.WHISPER_DEVICE, C.WHISPER_COMPUTE
    # 本地 int8 量化模型在 GPU 上用 int8_float16/int8_float32，CPU 上必须 int8
    if device == "cpu" and compute not in ("int8", "int8_float32", "float32"):
        compute = "int8"
    t0 = time.time()
    try:
        model = WhisperModel(path, device=device, compute_type=compute)
    except Exception as e:
        if device == "cuda":
            print(f"[asr] GPU 加载失败（{e}），回退 CPU int8")
            model = WhisperModel(path, device="cpu", compute_type="int8")
            device = "cpu"
        else:
            raise
    print(f"[asr] 模型 {path} 加载 {time.time()-t0:.1f}s ({device}/{compute})")
    return model


class Transcript(list):
    """List-compatible transcript carrying detected language."""
    pass


def _quiet_cut(audio, lo, hi, n):
    """在 [lo,hi] 内找 20ms 能量最低的窗作为切点（静音处），避免切断词。"""
    lo = max(0, lo)
    hi = min(n, hi)
    if hi - lo < 320:
        return max(0, min(n, (lo + hi) // 2))
    import numpy as np
    seg = audio[lo:hi]
    win = 320
    nwin = len(seg) // win
    if nwin < 1:
        return lo
    energy = (seg[:nwin * win].reshape(nwin, win) ** 2).mean(1)
    return lo + int(np.argmin(energy)) * win


def transcribe(video_path, out_json=None, progress=None, language=None):
    """→ rows [[start, end, text], ...]；rows.lang 为检测到的语言（zh/en）。

    language: None=自动检测（推荐）；显式传 'zh'/'en' 可强制。
    video_path 可以是视频或已抽好的 16k wav（faster-whisper 都能解码）。

    自动检测时先独立测语言，再按语言注入对应热词 prompt（英语课也能吃到
    EN_PROMPT 的术语引导；此前 language=None 时 prompt 恒为 None）。
    """
    t0 = time.time()
    model = _get_model()
    # 解码一次音频，语言预检与转写共用（detect_language 只接受 ndarray）
    from faster_whisper.audio import decode_audio
    audio = decode_audio(video_path, sampling_rate=16000)
    if language not in ("zh", "en"):
        try:
            # 只喂前 120s 做预检（远多于默认 30s，抗片头音乐/掌声），
            # 避免 detect_language 对全片重复提取 mel 特征
            det, prob, _all = model.detect_language(
                audio=audio[:16000 * 120], vad_filter=True,
                language_detection_segments=8)
            # 非中英文保留原语言解码（日/韩/法语课不强制中文+数学热词），
            # 报告侧词表按 zh/en 兜底
            language = det if det not in ("zh", "en") else det
            print(f"[asr] 预检语言 {det} (置信 {prob:.2f})")
        except Exception as e:
            print(f"[asr] 语言预检失败（{e}），转写时自动检测")
            language = None
    prompt = EN_PROMPT if language == "en" else ZH_PROMPT if language == "zh" else None
    lang = language if language in ("zh", "en") else "zh"
    total = max(len(audio) / 16000.0, 1e-6)
    # whisper 解码器会把同一 30s 窗口内多个 VAD 段并成跨说话人大段，且中文
    # 词级时间戳不可靠（逐词切分会丢字/重字/重叠）。改为对每个 VAD 语音区间
    # 单独转写：一段=一次连续发声，师生切换处自然切开，时间戳干净不重叠。
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    vad_ts = get_speech_timestamps(
        audio, VadOptions(min_silence_duration_ms=400, speech_pad_ms=200,
                          max_speech_duration_s=15))
    rows = Transcript()
    rows.failed = 0
    skipped = 0
    n_reg = max(len(vad_ts), 1)
    n_samples = len(audio)
    for ri, t in enumerate(vad_ts):
        a, b = t["start"] / 16000.0, t["end"] / 16000.0
        if b - a < 0.3:
            continue
        # 只解码本区间音频切片：避免每个区间都对全片重复提取 mel 特征
        # （此前 clip_timestamps 仍对整段 audio 提特征，O(区间数×全片)）。
        # 切点取 padding 内能量谷（静音处），不切断词；时间戳加回偏移 a0。
        a0 = _quiet_cut(audio, int(t["start"]) - 1600, int(t["start"]) + 1600, n_samples)
        b0 = _quiet_cut(audio, int(t["end"]) - 1600, int(t["end"]) + 1600, n_samples)
        a0 = max(0, min(a0, int(a * 16000)))
        b0 = min(n_samples, max(b0, int(b * 16000)))
        if b0 - a0 < 4800:
            continue
        off = a0 / 16000.0
        try:
            sub_segs, _ = model.transcribe(
                audio[a0:b0], language=language, beam_size=C.WHISPER_BEAM,
                vad_filter=False, condition_on_previous_text=False,
                initial_prompt=prompt, no_speech_threshold=0.6,
                log_prob_threshold=-1.0, compression_ratio_threshold=2.4,
                # 英文词级时间戳可靠，用来按词间停顿切分师生轮替；
                # 中文词级切分会丢字/重字，不启用（中文走 SenseVoice 逐字切段）
                word_timestamps=(language == "en"),
                temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            for s in sub_segs:
                text = s.text.strip()
                if (getattr(s, "no_speech_prob", 0.0) > 0.8
                        and getattr(s, "avg_logprob", 0.0) < -1.0):
                    skipped += 1
                    continue
                if not text:
                    continue
                words = getattr(s, "words", None) or []
                if language == "en" and len(words) >= 2:
                    rows.extend(_split_words(words, off, a, b))
                else:
                    rows.append([round(max(a, off + s.start), 2),
                                 round(min(b, off + s.end), 2), text])
        except Exception as e:
            rows.failed += 1
            print(f"[asr] 区间转写失败 {a:.1f}-{b:.1f}s: {e}")
        if progress:
            progress((ri + 1) / n_reg)
    rows.sort(key=lambda r: r[0])
    # 兼容旧接口：list 子类携带 lang，旧代码按 list 用不受影响
    rows.lang = lang  # type: ignore[attr-defined]
    print(f"[asr] 完成 {len(rows)} 段/{len(vad_ts)} 语音区间(过滤低置信 {skipped}), "
          f"语言 {lang}, 耗时 {time.time()-t0:.1f}s")
    return rows


def _split_words(words, off, lo, hi):
    """英文词级时间戳 → 按词间停顿（≥0.8s）切分的子段，边界夹在 [lo, hi]。"""
    out, cur = [], [words[0]]
    for prev, w in zip(words, words[1:]):
        if w.start - prev.end >= 0.8:
            out.append(cur)
            cur = []
        cur.append(w)
    out.append(cur)
    rows = []
    for grp in out:
        text = "".join(w.word for w in grp).strip()
        if text:
            rows.append([round(max(lo, off + grp[0].start), 2),
                         round(min(hi, off + grp[-1].end), 2), text])
    return rows




def recover_gaps_whisper(wav_path, segs, lang="en", min_gap=1.2):
    """英语课漏段补回：能量 VAD 找缺口 → whisper 对缺口逐段补转写。

    中文课由 dual_asr.recover_gaps（Paraformer）负责；英语课没有第二引擎，
    用主引擎自身补段（关闭内部 VAD，避免缺口再被过滤掉）。
    返回 [[a, b, text], ...]（按时间排序）。
    """
    from pipeline.vad import uncovered_speech
    try:
        gaps = uncovered_speech(wav_path, segs, min_gap=min_gap)
    except Exception as e:
        print(f"[asr] 英文补段 VAD 跳过: {e}")
        return []
    if not gaps:
        return []
    print(f"[asr] VAD 发现 {len(gaps)} 段英文漏转写，whisper 补段")
    model = _get_model()
    from pipeline.vad import read_wav
    y = read_wav(wav_path)
    prompt = EN_PROMPT if lang == "en" else ZH_PROMPT
    rows = []
    n = len(y)
    for a, b in gaps:
        # 只解码缺口切片（加 0.25s 上下文），避免对全片重复提特征
        a0 = max(0, int((a - 0.25) * 16000))
        b0 = min(n, int((b + 0.25) * 16000))
        if b0 - a0 < 1600:
            continue
        off = a0 / 16000.0
        try:
            segments, _info = model.transcribe(
                y[a0:b0], language=lang if lang in ("zh", "en") else None,
                beam_size=C.WHISPER_BEAM, vad_filter=False,
                condition_on_previous_text=False, initial_prompt=prompt,
                no_speech_threshold=0.6, log_prob_threshold=-1.0,
                compression_ratio_threshold=2.4)
            for s in segments:
                text = s.text.strip()
                if (getattr(s, "no_speech_prob", 0.0) > 0.8
                        and getattr(s, "avg_logprob", 0.0) < -1.0):
                    continue
                if text:
                    rows.append([round(max(a, off + s.start), 2),
                                 round(min(b, off + s.end), 2), text])
        except Exception as e:
            print(f"[asr] 补段失败 {a:.1f}-{b:.1f}s: {e}")
    rows.sort(key=lambda r: r[0])
    print(f"[asr] 英文补回 {len(rows)} 段")
    return rows


if __name__ == "__main__":
    import sys, json
    sys.stdout.reconfigure(encoding="utf-8")
    video, out = sys.argv[1], sys.argv[2]
    segs = transcribe(video)
    json.dump(segs, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"segments: {len(segs)}, lang={getattr(segs, 'lang', '?')}")