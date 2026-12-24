# -*- coding: utf-8 -*-
"""中文主转写引擎：阿里 SenseVoiceSmall（sherpa-onnx int8，CPU，模型约 228MB）。

为什么换主引擎：Whisper 是多语种通用模型，中文 CER 明显高于专攻中文的
SenseVoiceSmall（官方基准约 7.8% vs Whisper-large-v3 约 20%），且 CPU 上
约 17 倍实时。活动识别靠教师指令关键词，中文转写错字（随堂测式/自助学习）
直接伤害指令抽取，主引擎换中文模型从源头减少这类错误。

分工：中文课本引擎主转写，Paraformer-zh small 继续做补段+交叉验证；
英文课仍用 faster-whisper（SenseVoice 英文不如 Whisper）。
语言判定：先用 auto 模式探针解码前约 60 秒语音，按文本量投票；
判为英文则返回 lang='en'（调用方丢弃结果改走 Whisper），判为中文
则以 language='zh' 强制解码全片（比 auto 更稳）。

模型缺失时自动下载（约 163MB，k2-fsa 官方 release），下载/解压失败
抛异常，调用方回退 Whisper，不中断分析。CLASSROOM_SENSEVOICE_DOWNLOAD=0
可禁止自动下载（离线部署请预先把模型放进 models/）。
"""
import os
import re
import time

from pipeline import config as C

MODEL_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
             f"asr-models/{MODEL_NAME}.tar.bz2")
_TAG_RE = re.compile(r"<\|[^|]*\|>")


def model_dir():
    return C.SENSEVOICE_DIR


def model_ready():
    d = model_dir()
    return (os.path.isfile(os.path.join(d, "model.int8.onnx"))
            and os.path.isfile(os.path.join(d, "tokens.txt")))


def ensure_model():
    """模型就绪返回目录；缺失则自动下载解压；失败抛 RuntimeError。"""
    if model_ready():
        return model_dir()
    if not C.SENSEVOICE_DOWNLOAD:
        raise RuntimeError(
            f"SenseVoice 模型缺失: {model_dir()}（自动下载已关闭，"
            f"请手动下载 {MODEL_URL} 解压到 models/）")
    import tarfile
    import urllib.request
    import uuid
    parent = os.path.dirname(os.path.abspath(model_dir()))
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(parent, f".{MODEL_NAME}.{uuid.uuid4().hex[:8]}.tar.bz2")
    print(f"[sense-asr] 首次使用，下载 SenseVoiceSmall 模型（约 163MB）…")
    t0 = time.time()
    try:
        # 带停滞超时流式下载：urlretrieve 无超时，网络卡住会让分析任务
        # 无限挂在转写阶段；这里 30 秒无数据即抛错，调用方回退 Whisper。
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "classroom-observe"})
        with urllib.request.urlopen(req, timeout=30) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0 and done % (1024 * 1024 * 8) < len(chunk):
                    print(f"[sense-asr] 下载 {done / total:.0%}")
        staging = os.path.join(parent, f".sense-extract-{uuid.uuid4().hex[:8]}")
        os.makedirs(staging)
        try:
            with tarfile.open(tmp, "r:bz2") as tf:
                tf.extractall(staging, filter="data")
            extracted = os.path.join(staging, MODEL_NAME)
            if not os.path.isdir(extracted):
                raise RuntimeError("模型包结构异常，未找到模型目录")
            if os.path.exists(model_dir()):
                import shutil
                shutil.rmtree(model_dir(), ignore_errors=True)
            os.replace(extracted, model_dir())
        finally:
            import shutil
            shutil.rmtree(staging, ignore_errors=True)
    except Exception as e:
        raise RuntimeError(f"SenseVoice 模型下载失败: {e}") from e
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    if not model_ready():
        raise RuntimeError(f"SenseVoice 模型解压后仍不完整: {model_dir()}")
    print(f"[sense-asr] 模型下载完成，耗时 {time.time() - t0:.0f}s")
    return model_dir()


_REC_CACHE = {}


def _recognizer(language):
    """模块级缓存：一节课探针(auto)+主解码(zh)+补段(zh) 只加载两份模型，
    不再每次调用重载 228MB。"""
    if language in _REC_CACHE:
        return _REC_CACHE[language]
    import sherpa_onnx
    d = ensure_model()
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=os.path.join(d, "model.int8.onnx"),
        tokens=os.path.join(d, "tokens.txt"),
        num_threads=C.SENSEVOICE_THREADS,
        sample_rate=16000,
        feature_dim=80,
        language=language,
        use_itn=True,
    )
    _REC_CACHE[language] = rec
    return rec


def _speech_regions(y):
    """VAD 语音区间 [(a, b), ...] 秒；优先 Silero（与 whisper 路径一致），
    faster-whisper 不可用时回退能量 VAD 并切分过长段。"""
    try:
        from faster_whisper.vad import get_speech_timestamps, VadOptions
        ts = get_speech_timestamps(
            y, VadOptions(min_silence_duration_ms=400, speech_pad_ms=200,
                          max_speech_duration_s=15))
        return [(t["start"] / 16000.0, t["end"] / 16000.0) for t in ts
                if t["end"] - t["start"] >= 4800]
    except Exception as e:
        print(f"[sense-asr] Silero VAD 不可用（{e}），回退能量 VAD，切段质量下降")
        from pipeline.vad import vad_regions
        out = []
        for a, b in vad_regions(y, min_speech=0.3):
            while b - a > 15:
                out.append((a, a + 15))
                a += 15
            if b - a >= 0.3:
                out.append((a, b))
        return out


def _norm_lang(raw):
    """sherpa 结果语种是 '<|zh|>' 形式，归一化为 'zh'（旧版直接比 'zh' 永不命中，
    一直靠汉字数兜底判语种，中英混排课有误判风险）。"""
    m = re.search(r"<\|([^|]*)\|>", raw or "")
    return (m.group(1) if m else (raw or "")).strip().lower()


def _split_tokens(tokens, timestamps, offset, lo, hi):
    """用逐字时间戳把一个 VAD 区间切成句子级子段 → [(a, b, text), ...]。

    VAD 区间最长 15 秒、内部停顿 <400ms 时师生轮替会被并成一段，声纹嵌入
    混入两人声音、指令时刻也糊。按字间停顿切：停顿 ≥0.8s 必切，句末标点
    后停顿 ≥0.4s 切，子段超 10s 在最大停顿处切。无时间戳时返回 None。
    """
    if not tokens or not timestamps or len(tokens) != len(timestamps):
        return None
    cuts = [0]
    for i in range(1, len(tokens)):
        gap = timestamps[i] - timestamps[i - 1]
        prev = tokens[i - 1]
        if gap >= 0.8 or (gap >= 0.4 and prev in "。！？；.!?;"):
            cuts.append(i)
    cuts.append(len(tokens))
    # 超长子段在内部最大字间停顿处再切（递归一层足够：15s 最多切两次）
    refined = []
    for c0, c1 in zip(cuts, cuts[1:]):
        while c1 - c0 > 1 and timestamps[c1 - 1] - timestamps[c0] > 10:
            gaps = [(timestamps[i] - timestamps[i - 1], i)
                    for i in range(c0 + 1, c1)]
            mid = max(gaps)[1]
            refined.append((c0, mid))
            c0 = mid
        refined.append((c0, c1))
    out = []
    for c0, c1 in refined:
        text = _TAG_RE.sub("", "".join(tokens[c0:c1])).strip()
        if not text:
            continue
        a = max(lo, min(offset + timestamps[c0], hi))
        b = max(a + 0.1, min(offset + timestamps[c1 - 1] + 0.35, hi + 0.1))
        out.append((round(a, 2), round(b, 2), text))
    return out or None


def _decode(rec, y, regions):
    """批量解码 → [(a, b, text, lang), ...]，过滤空文本；长区间按字间停顿切子段。"""
    streams = []
    for a, b in regions:
        i0, i1 = max(int((a - 0.1) * 16000), 0), min(int((b + 0.1) * 16000), len(y))
        if i1 - i0 < 1600:
            continue
        s = rec.create_stream()
        s.accept_waveform(16000, y[i0:i1])
        streams.append((a, b, i0 / 16000.0, s))
    out = []
    _decode.failed = 0
    for a, b, offset, s in streams:
        try:
            rec.decode_streams([s])
        except Exception as e:
            _decode.failed += 1
            print(f"[sense-asr] 区间 {a:.1f}-{b:.1f}s 解码失败跳过: {e}")
            continue
        lang = _norm_lang(getattr(s.result, "lang", ""))
        sub = _split_tokens(getattr(s.result, "tokens", None),
                            getattr(s.result, "timestamps", None),
                            offset, a - 0.1, b + 0.1)
        if sub:
            out.extend((x, y2, t, lang) for x, y2, t in sub)
            continue
        text = _TAG_RE.sub("", s.result.text or "").strip()
        if text:
            out.append((round(a, 2), round(b, 2), text, lang))
    return out


def _vote_lang(decoded):
    """按文本长度投票：en 占优判英文，其余（zh/yue/未知）判中文。"""
    en = sum(len(t) for _a, _b, t, lang in decoded if lang == "en")
    zh = sum(len(t) for _a, _b, t, lang in decoded if lang in ("zh", "yue"))
    if en > zh and en > 0:
        return "en"
    if zh > 0:
        return "zh"
    # 模型没给语种标签时按字符构成兜底
    text = "".join(t for _a, _b, t, _l in decoded)
    han = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return "zh" if han >= 10 else "en"


class Transcript(list):
    """与 asr.Transcript 同形：list 子类携带 lang / engine。"""
    pass


def transcribe(wav_path, progress=None):
    """16k mono wav → rows [[a, b, text], ...]，rows.lang 为 zh/en。

    判为英文时只探针解码、不全片解码，rows 为空，调用方改走 Whisper。
    """
    from pipeline.vad import read_wav
    t0 = time.time()
    y = read_wav(wav_path)
    regions = _speech_regions(y)
    if not regions:
        rows = Transcript()
        rows.lang = "zh"
        rows.engine = "sensevoice"
        rows.failed = 0
        return rows
    # 探针：全片均匀抽约 30 段判定语种（只看开头会被片头英文歌/
    # 中文交代事项误导整节课的引擎选择）
    if len(regions) <= 30:
        probe = list(regions)
    else:
        step = len(regions) / 30
        probe = [regions[int(i * step)] for i in range(30)]
    lang = _vote_lang(_decode(_recognizer("auto"), y, probe))
    rows = Transcript()
    rows.lang = lang
    rows.engine = "sensevoice"
    rows.failed = 0
    if lang == "en":
        print("[sense-asr] 探针判定为英文课，交回 Whisper 主转写")
        return rows
    rec = _recognizer("zh")
    done = 0
    for i in range(0, len(regions), 32):
        for a, b, text, _l in _decode(rec, y, regions[i:i + 32]):
            rows.append([a, b, text])
        rows.failed += getattr(_decode, 'failed', 0)
        done += len(regions[i:i + 32])
        if progress:
            progress(done / len(regions))
    rows.sort(key=lambda r: r[0])
    print(f"[sense-asr] 完成 {len(rows)} 段/{len(regions)} 语音区间, "
          f"语言 zh, 耗时 {time.time() - t0:.1f}s")
    return rows


def recover_gaps(wav_path, segs, min_gap=1.2):
    """VAD 找漏段 → SenseVoice 补转写 → [[a, b, text], ...]。

    主引擎是 SenseVoice 时用它补段（文本质量高于 Paraformer-small，
    补回的教师指令更易被指令抽取命中）；失败抛异常，调用方回退 Paraformer。
    """
    from pipeline.vad import read_wav, uncovered_speech
    gaps = uncovered_speech(wav_path, segs, min_gap=min_gap)
    if not gaps:
        return []
    print(f"[sense-asr] VAD 发现 {len(gaps)} 段漏转写，SenseVoice 补转写")
    y = read_wav(wav_path)
    got = _decode(_recognizer("zh"), y, gaps)
    rows = [[a, b, t] for a, b, t, _l in got if t]
    print(f"[sense-asr] 补回 {len(rows)} 段")
    return rows
