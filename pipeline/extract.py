# -*- coding: utf-8 -*-
"""ffmpeg 辅助：抽音轨、按秒抽帧。"""
import os
import subprocess
import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()


def _run(args):
    r = subprocess.run(args, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True, errors='replace')
    if r.returncode != 0:
        tail = (r.stderr or '').strip().splitlines()[-3:]
        raise RuntimeError('ffmpeg 失败: ' + ' | '.join(tail))


def extract_audio(video_path, wav_path, sr=16000, enhance=False):
    """抽 16k 单声道 wav，供 VAD/声纹/ASR 使用。

    enhance=True 时加轻量降噪+高通（CLASSROOM_ENHANCE=1），适合教室混响大场景；
    默认关闭（避免过度处理损伤人声）。
    """
    _d = os.path.dirname(wav_path)
    if _d:
        os.makedirs(_d, exist_ok=True)
    args = [FF, "-hide_banner", "-y", "-i", video_path,
            "-vn", "-ac", "1", "-ar", str(sr)]
    if enhance:
        args += ["-af", "highpass=f=80,afftdn=nf=-25"]
    args += [wav_path]
    _run(args)
    return wav_path


def extract_frames(video_path, out_dir, fps=1):
    """按 fps 抽帧（默认 1fps，与活动边界 ±2s 精度目标匹配）。"""
    from pipeline import config as C
    os.makedirs(out_dir, exist_ok=True)
    width = max(960, C.YOLO_IMGSZ)
    _run([FF, "-hide_banner", "-y", "-i", video_path,
          "-vf", f"fps={fps},scale={width}:-2", "-q:v", "5",
          os.path.join(out_dir, "f%06d.jpg")])
    frames = sorted(f for f in os.listdir(out_dir) if f.endswith(".jpg"))
    return [os.path.join(out_dir, f) for f in frames]
