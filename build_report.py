# -*- coding: utf-8 -*-
"""报告页生成：把 payload 塞进单文件报告模板（codex 同款页面结构）。

离线版：payload.src 指向相对路径 media/<name>，视频复制到同目录 media/，
双击 HTML 即可回放；在线版由 server.py 提供接口。
"""
import os
import re
import shutil

_ROOT = os.path.abspath(os.path.dirname(__file__))
TEMPLATE = os.path.join(_ROOT, "web", "report_template.html")
REPORTS = os.path.join(_ROOT, "data", "reports")

_TEMPLATE_CACHE = None


def _load_template():
    """加载模板（首次从 codex 原版页面复制为 web/report_template.html）。"""
    global _TEMPLATE_CACHE
    if _TEMPLATE_CACHE is not None:
        return _TEMPLATE_CACHE
    if not os.path.exists(TEMPLATE):
        src = r"D:/DEMO/classroom-report-analysis/report.html"
        assert os.path.exists(src), "找不到报告页模板"
        shutil.copyfile(src, TEMPLATE)
    with open(TEMPLATE, encoding="utf-8") as f:
        _TEMPLATE_CACHE = f.read()
    return _TEMPLATE_CACHE


def build(payload, video_path=None):
    """payload → data/reports/<id>.html；video_path 提供时复制媒体到 media/。"""
    vid = payload["online_id"]
    tpl = _load_template()
    js = json_text(payload)
    html = re.sub(
        r'(<script id=payload type=application/json>).*?(</script>)',
        lambda m: m.group(1) + js + m.group(2),
        tpl, count=1, flags=re.S)
    out = os.path.join(REPORTS, f"{vid}.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    if video_path and os.path.exists(video_path):
        media_dir = os.path.join(REPORTS, "media")
        os.makedirs(media_dir, exist_ok=True)
        dst = os.path.join(media_dir, os.path.basename(video_path))
        if not os.path.exists(dst):
            shutil.copyfile(video_path, dst)
    return out


def json_text(payload):
    """payload → 嵌入 HTML 的 JSON（转义 < 防止脚本注入闭合）。"""
    import json
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


if __name__ == "__main__":
    pass
