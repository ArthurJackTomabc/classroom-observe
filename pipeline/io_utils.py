# -*- coding: utf-8 -*-
"""原子落盘工具：写临时文件后 os.replace，避免进程异常退出留下截断的坏文件。

缓存 JSON / tasks.json 若原地截断写，进程被杀（断电、崩溃）后文件损坏：
dual 缓存损坏会让任务 JSONDecodeError 直接失败，tasks.json 损坏会让
全部任务记录凭空消失。原子替换保证读者要么看到旧文件、要么看到新文件。
"""
import json
import os
import uuid


def atomic_write_text(path, text):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".{os.path.basename(path)}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, allow_nan=False))
