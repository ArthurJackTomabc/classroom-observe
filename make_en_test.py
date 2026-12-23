# -*- coding: utf-8 -*-
"""用 edge-tts 合成一段英语课堂测试片（师生双声线 + 静音间隙 → mp4）。"""
import asyncio
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data", "media")
TMP = os.path.join(OUT, "_en_test_tmp")  # 临时文件独立目录，清理不误伤用户文件
os.makedirs(TMP, exist_ok=True)
import imageio_ffmpeg
FF = imageio_ffmpeg.get_ffmpeg_exe()

# (voice, text, gap_after_sec)  Aria=教师, Guy=学生
LINES = [
    ('en-US-AriaNeural', "Good morning, class! Sit down, please.", 1.5),
    ('en-US-AriaNeural', "Today we are going to learn quadratic functions. Please look at this graph.", 2.0),
    ('en-US-AriaNeural', "Why does the parabola open upward? Can anyone explain the reason?", 2.5),
    ('en-US-GuyNeural', "Because the coefficient a is positive.", 1.5),
    ('en-US-AriaNeural', "Excellent! Now work in pairs and discuss with your partner for two minutes.", 2.0),
    ('en-US-GuyNeural', "I think the vertex is at the origin.", 1.2),
    ('en-US-GuyNeural', "Yes, and the axis of symmetry is the y axis.", 1.2),
    ('en-US-GuyNeural', "What about the range?", 1.0),
    ('en-US-GuyNeural', "The range is all non negative numbers.", 1.5),
    ('en-US-AriaNeural', "Let's review together. Pay attention to the vertex form. It helps us find the axis quickly.", 2.0),
    ('en-US-AriaNeural', "Now practice on your own. Complete exercise five and write down your answers.", 3.0),
    ('SIL', "", 18),
    ('en-US-AriaNeural', "Who can come to the front and write your answer on the blackboard?", 2.5),
    ('en-US-GuyNeural', "The standard form is y equals a x squared plus b x plus c. To convert it into vertex form, we complete the square. First we factor out the coefficient a, then we add and subtract the square of half of b.", 2.5),
    ('en-US-AriaNeural', "Well done! See you next class, goodbye!", 1.0),
]


async def synth(text, voice, path):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate="-8%").save(path)


async def main():
    tasks = []
    for i, (voice, text, gap) in enumerate(LINES):
        if voice == 'SIL':
            continue
        tasks.append(synth(text, voice, os.path.join(TMP, f"seg{i:02d}.mp3")))
    await asyncio.gather(*tasks)


asyncio.run(main())
print("TTS 段合成完成")

concat = []
for i, (voice, text, gap) in enumerate(LINES):
    wav = os.path.join(TMP, f"seg{i:02d}.wav")
    if voice == 'SIL':
        subprocess.run([FF, "-y", "-loglevel", "error", "-f", "lavfi",
                        "-i", "anullsrc=r=16000:cl=mono", "-t", str(gap), wav], check=True)
    else:
        subprocess.run([FF, "-y", "-loglevel", "error", "-i", os.path.join(TMP, f"seg{i:02d}.mp3"),
                        "-ar", "16000", "-ac", "1", wav], check=True)
    if gap > 0 and voice != 'SIL':  # SIL 段本身就是 gap 秒静音，不再翻倍
        sil = os.path.join(TMP, f"sil{i:02d}.wav")
        subprocess.run([FF, "-y", "-loglevel", "error", "-f", "lavfi",
                        "-i", "anullsrc=r=16000:cl=mono", "-t", str(gap), sil], check=True)
        concat += [wav, sil]
    else:
        concat.append(wav)

lst = os.path.join(TMP, "_en_list.txt")
with open(lst, "w") as f:
    for w in concat:
        f.write(f"file '{w.replace(chr(92), '/')}'\n")
raw = os.path.join(TMP, "en_test_raw.wav")
subprocess.run([FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                "-i", lst, "-ar", "16000", "-ac", "1", raw], check=True)
mp4 = os.path.join(OUT, "en_test.mp4")
subprocess.run([FF, "-y", "-loglevel", "error", "-f", "lavfi",
                "-i", "color=c=steelblue:s=640x360:r=1", "-i", raw,
                "-shortest", "-c:v", "libx264", "-c:a", "aac", mp4], check=True)
import shutil
shutil.rmtree(TMP, ignore_errors=True)
print("英语测试片 →", mp4)
