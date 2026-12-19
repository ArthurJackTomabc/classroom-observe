# -*- coding: utf-8 -*-
"""一键管道：视频 → 抽轨/抽帧 → ASR → 声纹 → 画面 → 融合 → 单文件报告页。

用法：python run_all.py <video_path>
中间产物按 video_id 缓存于 data/cache/，可断点续跑。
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
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def _duration(video_path):
    import cv2
    cap = cv2.VideoCapture(video_path)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1)
    cap.release()
    return float(dur)


def run(video_path, attach_media=True, progress=None):
    """progress: 可选回调 progress({'stage': 阶段名, 'pct': 0~100})。返回报告 id。"""
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from pipeline import extract, asr, speaker, vision, fuse, dual_asr
    from build_report import build

    def stage(name, base, span):
        """把子步骤 0~1 回调映射到总进度 base~base+span。"""
        def cb(v=0.0):
            if progress:
                progress({'stage': name, 'pct': round(base + span * max(0.0, min(1.0, v)), 1)})
        return cb

    vid = hashlib.md5(os.path.basename(video_path).encode()).hexdigest()[:32]
    name = os.path.basename(video_path)
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)
    wav = os.path.join(CACHE, f"{vid}.wav")
    frames_dir = os.path.join(CACHE, f"{vid}_frames")
    asr_json = os.path.join(CACHE, f"{vid}.asr.json")
    vis_json = os.path.join(CACHE, f"{vid}.vision.json")
    pay_json = os.path.join(REPORTS, f"{vid}.json")

    dur = _duration(video_path)
    print(f"[run] 视频 {name}, 时长 {dur / 60:.1f} min, id={vid}")

    # 1. 抽轨（16k mono，供声纹/聚类）
    p1 = stage('抽轨抽帧', 0, 8)
    t = time.time()
    extract.extract_audio(video_path, wav)
    print(f"[run] 音轨完成, {time.time() - t:.0f}s")
    p1(0.5)

    # 2. ASR（faster-whisper small int8 GPU，带缓存）
    if os.path.exists(asr_json):
        segs = _json_load(asr_json)
        print(f"[run] ASR 缓存 {len(segs)} 段")
    else:
        segs = asr.transcribe(video_path, asr_json, progress=stage('语音转写', 8, 47))
        _json_dump(segs, asr_json)

    # 3. 说话人聚类 → rows（+ 第二引擎交叉验证）
    dual_json = os.path.join(CACHE, f"{vid}.dual.json")
    stage('声纹聚类', 55, 5)(0.3)
    clusters = speaker.assign_speakers(wav, segs)
    stage('声纹聚类', 55, 5)(1)
    dual = dual_asr.transcribe_segments(wav, segs, dual_json,
                                        progress=stage('二次转写', 60, 8))
    rows, meta = fuse.tag_rows(segs, clusters, dual)
    print(f"[run] rows {len(rows)} 段, 教师 {sum(1 for r in rows if r[3])}, "
          f"语言 {meta['lang']}, 双引擎一致率 {meta['agree']}")

    # 4. 画面识别（1fps → 每 2s 窗口）
    have_frames = os.path.isdir(frames_dir) and len(os.listdir(frames_dir)) > int(dur) - 5
    if not have_frames:
        extract.extract_frames(video_path, frames_dir, fps=1)
    if os.path.exists(vis_json):
        vis = _json_load(vis_json)
        print(f"[run] 画面指标使用缓存 {len(vis['windows'])} 窗口")
    else:
        vis = vision.analyze(frames_dir, dur, vis_json, progress=stage('画面识别', 68, 27))
    windows = vis["windows"]

    # 5. 融合 → payload
    stage('融合报告', 95, 5)(0.5)
    acts = fuse.build_acts(rows, windows, dur, meta)
    payload = fuse.build_payload(name, dur, rows, acts, vid, f"media/{name}", meta)
    _json_dump(payload, pay_json)
    stat = {}
    for a in acts:
        key = fuse.ACT_NAME[a[2]]
        stat[key] = stat.get(key, 0) + 1
    print(f"[run] acts {len(acts)} 段: {stat}")

    # 6. 报告页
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
