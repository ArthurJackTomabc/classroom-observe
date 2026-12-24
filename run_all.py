# -*- coding: utf-8 -*-
"""一键管道：视频 → 抽轨/抽帧 → ASR → 补段 → 声纹 → 画面 → 融合 → 单文件报告页。

用法：python run_all.py <video_path>
中间产物按 video_id 缓存于 data/cache/，可断点续跑。
缓存带版本号（pipeline.config.CACHE_VERSION）：改模型/参数后自动失效重算。

v2 变化：
- ASR 自动检测语言（不再写死中文），课堂热词；VAD 补回 whisper 漏段。
- 声纹优先 CAM++ 嵌入（缺失回退 log-mel），教师簇重映射为 0。
- 画面用比例+平滑；活动段平滑+全片覆盖；payload 新增 meta 质量信息。
"""
import hashlib
import json
import os
import sys
import time

_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, _ROOT)

DATA = os.path.join(_ROOT, "data")
CACHE = os.path.join(DATA, "cache")
REPORTS = os.path.join(DATA, "reports")


def _json_load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _json_dump(obj, p):
    from pipeline.io_utils import atomic_write_json
    atomic_write_json(p, obj)


def _duration(video_path):
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 1
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(fps, 1)
    cap.release()
    if dur <= 0:
        raise RuntimeError(f"视频时长异常（0 秒）: {video_path}")
    return float(dur)


def _cache_ok(path, version):
    """缓存存在且版本匹配才命中（sidecar .ver 文件）。"""
    if not os.path.exists(path):
        return False
    ver = path + ".ver"
    if not os.path.exists(ver):
        return False
    try:
        with open(ver, encoding="utf-8") as f:
            return f.read().strip() == str(version)
    except Exception:
        return False


def _cache_mark(path, version):
    from pipeline.io_utils import atomic_write_text
    atomic_write_text(path + ".ver", str(version))


def run(video_path, attach_media=True, progress=None):
    """progress: 可选回调 progress({'stage': 阶段名, 'pct': 0~100})。返回报告 id。"""
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from pipeline import extract, asr, speaker, vision, fuse, dual_asr, sense_asr
    from pipeline import config as C
    from build_report import build

    def stage(name, base, span):
        def cb(v=0.0):
            if progress:
                progress({'stage': name, 'pct': round(base + span * max(0.0, min(1.0, v)), 1)})
        return cb

    name = os.path.basename(video_path)
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)
    # 报告 id 绑文件名+内容：同名不同课不再互相覆盖报告
    h = hashlib.sha256()
    with open(video_path, "rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    vid = hashlib.sha256((name + h.hexdigest()).encode()).hexdigest()[:32]
    def _stamp(path):
        try:
            st = os.stat(path)
            return (os.path.basename(path), st.st_size, int(st.st_mtime))
        except OSError:
            return (os.path.basename(path), None, None)
    settings = (C.CACHE_VERSION, C.whisper_model_path(), C.WHISPER_DEVICE,
                C.WHISPER_COMPUTE, C.WHISPER_BEAM, C.YOLO_MODEL, C.YOLO_IMGSZ,
                C.YOLO_CONF, C.FRAME_FPS, C.ENHANCE, C.TEACHER_ZONE_Y,
                _stamp(C.CAMPP_MODEL))
    cache_key = hashlib.sha256((h.hexdigest() + repr(settings)).encode()).hexdigest()
    wav = os.path.join(CACHE, f"{vid}.wav")
    frames_dir = os.path.join(CACHE, f"{vid}_frames")
    asr_json = os.path.join(CACHE, f"{vid}.asr.json")
    vis_json = os.path.join(CACHE, f"{vid}.vision.json")
    pay_json = os.path.join(REPORTS, f"{vid}.json")
    dur = _duration(video_path)
    print(f"[run] 视频 {name}, 时长 {dur / 60:.1f} min, id={vid}")

    # 1. 抽轨（16k mono，供声纹/聚类/ASR）
    p1 = stage('抽轨抽帧', 0, 8)
    t = time.time()
    extract.extract_audio(video_path, wav, enhance=C.ENHANCE)
    print(f"[run] 音轨完成, {time.time() - t:.0f}s")
    # 空/静音音频短路：无声轨或全静音时明确报错，不空跑 ASR/声纹/画面
    # 产出一份“成功”的空报告
    from pipeline.vad import read_wav as _read_wav
    import numpy as _np
    _y = _read_wav(wav)
    _rms = float(_np.sqrt(_np.mean(_y * _y))) if _y.size else 0.0
    if _y.size < 16000 or _rms < 1e-4:
        raise ValueError(
            f"音频无声或过短（时长 {_y.size / 16000:.1f}s，RMS {_rms:.5f}），"
            "请检查视频是否包含音轨")
    p1(0.5)

    # 2. ASR（带缓存；用统一 16k wav，与声纹/VAD 同源）
    #    中文课 SenseVoiceSmall 主转写（中文 CER 远低于 Whisper），英文课与
    #    SenseVoice 不可用时用 faster-whisper。ASR 缓存键独立于画面缓存键：
    #    换中文引擎只失效转写/双引擎缓存，不连带抽帧与画面识别重跑。
    asr_engine = "whisper"
    asr_key = hashlib.sha256(
        (cache_key + C.ZH_ASR + os.path.basename(C.SENSEVOICE_DIR)).encode()
    ).hexdigest()
    lang = None
    cached_asr = None
    if _cache_ok(asr_json, asr_key):
        try:
            cached_asr = _json_load(asr_json)
            if not isinstance(cached_asr.get("segments"), list):
                raise ValueError("segments 缺失")
        except Exception as e:
            print(f"[run] ASR 缓存损坏（{e}），删除重算: {asr_json}")
            cached_asr = None
            for p in (asr_json, asr_json + ".ver"):
                try:
                    os.remove(p)
                except OSError:
                    pass
    if cached_asr is not None:
        segs, lang = cached_asr["segments"], cached_asr.get("lang")
        asr_engine = cached_asr.get("engine", "whisper")
        print(f"[run] ASR 缓存 {len(segs)} 段（{asr_engine}）")
    else:
        segs = None
        if C.ZH_ASR == "sensevoice":
            try:
                got = sense_asr.transcribe(wav, progress=stage('语音转写', 8, 47))
                if got.lang == "zh" and got:
                    segs, lang, asr_engine = got, "zh", "sensevoice"
            except Exception as e:
                print(f"[run] SenseVoice 不可用（{e}），回退 Whisper 主转写")
        if segs is None:
            segs = asr.transcribe(wav, asr_json, progress=stage('语音转写', 8, 47))
            lang = getattr(segs, "lang", None)
            asr_engine = "whisper"
        _json_dump({"segments": segs, "lang": lang, "engine": asr_engine}, asr_json)
        if C.ZH_ASR == "sensevoice" and asr_engine == "whisper" and lang == "zh":
            # SenseVoice 本次不可用/探针误判而回退 Whisper：不写缓存标记，
            # 否则这节中文课会被永久钉在 Whisper 结果上，下次重新分析也不重试。
            try:
                os.remove(asr_json + ".ver")
            except OSError:
                pass
            print("[run] 本次为 Whisper 回退结果，未写 ASR 缓存，下次重新分析将重试 SenseVoice")
        else:
            _cache_mark(asr_json, asr_key)
    if lang is None:
        lang = fuse.detect_lang(segs)

    # 3. VAD 补段（主引擎漏段）→ 合并排序
    #    中文课 SenseVoice 主引擎时用 SenseVoice 补（文本质量高于
    #    Paraformer-small），失败回退 Paraformer；英语课用 whisper 自身补
    recovered = 0
    segs_failed = int(getattr(segs, 'failed', 0) or 0)
    try:
        if lang == "zh":
            extra = None
            if asr_engine == "sensevoice":
                try:
                    extra = sense_asr.recover_gaps(wav, segs)
                except Exception as e:
                    print(f"[run] SenseVoice 补段失败（{e}），回退 Paraformer 补段")
            if extra is None:
                extra = dual_asr.recover_gaps(wav, segs, lang=lang)
        else:
            extra = asr.recover_gaps_whisper(wav, segs, lang=lang)
        if extra:
            _failed = int(getattr(segs, 'failed', 0) or 0)
            segs = sorted(list(segs) + extra, key=lambda r: r[0])
            segs_failed = _failed
            recovered = len(extra)
            print(f"[run] 补段 {recovered} 段，合并后 {len(segs)} 段")
    except Exception as e:
        print(f"[run] 补段跳过: {e}")

    # 4. 说话人聚类（CAM++ 优先）→ rows（+ 第二引擎交叉验证）
    dual_json = os.path.join(CACHE, f"{vid}.dual.json")
    stage('声纹聚类', 55, 5)(0.3)
    clusters, _teacher, spk_info = speaker.assign_speakers_ex(wav, segs)
    stage('声纹聚类', 55, 5)(1)
    if lang == "zh":
        # dual 逐段对齐主引擎切段：缓存键必须绑定实际切段，而不只是 asr_key。
        # 否则 SenseVoice 首次失败回退 Whisper 时落盘的 dual（按 Whisper 切段），
        # 会在下次 SenseVoice 成功、切段变化后被复用，交叉验证错位甚至越界。
        dual_key = hashlib.sha256(
            (asr_key + asr_engine + repr([(round(a, 2), round(b, 2)) for a, b, _t in segs])).encode()
        ).hexdigest()
        if not _cache_ok(dual_json, dual_key) and os.path.exists(dual_json):
            os.remove(dual_json)
        try:
            dual = dual_asr.transcribe_segments(wav, segs, dual_json,
                                                progress=stage('二次转写', 60, 8))
            _cache_mark(dual_json, dual_key)
        except Exception as e:
            # dual 只是交叉验证，Paraformer 缺失/损坏不得拖垮整节课
            print(f"[run] 双引擎交叉验证不可用（{e}），跳过")
            dual = None
    else:
        dual = None
    rows, meta = fuse.tag_rows(segs, clusters, dual, lang=lang, speaker_info=spk_info)
    meta['speaker'] = spk_info
    meta['recovered'] = recovered
    meta['asr_engine'] = asr_engine
    meta['asr_failed_segments'] = segs_failed
    print(f"[run] rows {len(rows)} 段, 教师 {sum(1 for r in rows if r[3])}, "
          f"语言 {meta['lang']}, 双引擎一致率 {meta['agree']}")

    # 5. 画面识别（抽帧 → 每 2s 窗口）
    # 画面逻辑版本独立进键：改姿态判定只失效画面缓存，不连带 ASR/抽帧逻辑之外
    vis_key = hashlib.sha256((cache_key + 'vision-v6-tracking').encode()).hexdigest()
    vis = None
    if _cache_ok(vis_json, vis_key):
        try:
            vis = _json_load(vis_json)
            if not isinstance(vis.get("windows"), list):
                raise ValueError("windows 缺失")
            print(f"[run] 画面指标使用缓存 {len(vis['windows'])} 窗口")
        except Exception as e:
            print(f"[run] 画面缓存损坏（{e}），删除重算: {vis_json}")
            vis = None
            for p in (vis_json, vis_json + ".ver"):
                try:
                    os.remove(p)
                except OSError:
                    pass
    if vis is None:
        if not _cache_ok(frames_dir, vis_key):
            import shutil
            shutil.rmtree(frames_dir, ignore_errors=True)
            extract.extract_frames(video_path, frames_dir, fps=C.FRAME_FPS)
            _cache_mark(frames_dir, vis_key)
        try:
            vis = vision.analyze(frames_dir, dur, vis_json,
                                 progress=stage('画面识别', 68, 27))
            _cache_mark(vis_json, vis_key)
        except Exception as e:
            # onnxruntime 环境损坏等画面侧故障不整节报错：活动识别
            # 以转写为主，画面信号缺失只是少一路证据。不写缓存标记，
            # 环境修好后重新分析会自动重算画面。
            print(f'[vision] 画面识别不可用（{e}），跳过画面信号继续分析')
            vis = {'windows': [], 'behavior_events': [],
                   'podium_events': [], 'model': None, 'ep': None}
    windows = vis["windows"]
    meta['vision'] = {"model": vis.get("model"), "imgsz": vis.get("imgsz"),
                      "ep": vis.get("ep"), "windows": len(windows),
                      "behavior_events": vis.get("behavior_events", []),
                      "podium_events": vis.get("podium_events", []),
                      "teacher_zone_y": vis.get("teacher_zone_y"),
                      "zone_auto": vis.get("zone_auto"),
                      "leg_visible_windows": sum(bool(w.get("legs_visible")) for w in windows),
                      "sampled_windows": sum(bool(w.get("sampled_frames")) for w in windows)}

    # 5.5 声学窗口特征（能量/嗡嗡声，区分讨论与静默类活动；失败中性降级）
    try:
        from pipeline import acoustic
        meta['acoustic'] = acoustic.analyze_wav(wav, dur)
    except Exception as e:
        print(f"[run] 声学特征跳过: {e}")
        meta['acoustic'] = None

    # 6. 融合 → payload
    stage('融合报告', 95, 5)(0.5)
    acts = fuse.build_acts(rows, windows, dur, meta)
    from urllib.parse import quote as _quote
    payload = fuse.build_payload(name, dur, rows, acts, vid,
                                 f"media/{_quote(name)}", meta)
    _json_dump(payload, pay_json)
    stat = {}
    for a in acts:
        key = fuse.ACT_NAME[a[2]]
        stat[key] = stat.get(key, 0) + 1
    print(f"[run] acts {len(acts)} 段: {stat}")

    # 7. 报告页
    html = build(payload, video_path if attach_media else None)
    stage('融合报告', 95, 5)(1)
    print(f"[run] 报告 → {html}")
    print(f"[run] 全流程完成，总耗时 {time.time() - t0:.0f}s")
    return vid


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    args = ap.parse_args()
    run(args.video)
