# -*- coding: utf-8 -*-
"""ffmpeg 辅助：抽音轨、按秒抽帧。"""
import os
import subprocess
import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()


def _run(args):
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def extract_audio(video_path, wav_path, sr=16000):
    """抽 16k 单声道 wav，供 VAD/声纹使用。"""
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
    subprocess.run(
        [FF, "-hide_banner", "-y", "-i", video_path,
         "-vn", "-ac", "1", "-ar", "16000", wav_path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return wav_path


def extract_frames(video_path, out_dir, fps=1):
    """按 1fps 抽帧（与活动边界 ±2s 精度目标匹配）。"""
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(
        [FF, "-hide_banner", "-y", "-i", _win(video_path),
         "-vf", "fps=1,scale=960:-2", "-q:v", "5",
         os.path.join(out_dir, "f%06d.jpg")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    frames = sorted(f for f in os.listdir(out_dir) if f.endswith(".jpg"))
    return [os.path.join(out_dir, f) for f in frames]


def _win(path):
    return path
