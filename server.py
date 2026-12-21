# -*- coding: utf-8 -*-
"""课堂观察在线服务：上传视频 → 自动解析 → 报告列表 / 修订 / 媒体回放。

启动：python server.py  →  http://127.0.0.1:8080/video
接口（与 codex 版入口页对齐）：
  GET  /video                        上传+任务+报告列表页
  POST /video/api/uploads?filename=  上传视频（octet-stream 流），返回 {id}
  GET  /video/api/jobs               任务状态（filename/status/percent/report_id）
  POST /video/api/jobs/{id}/retry    失败重试
  DELETE /video/api/jobs/{id}        删除任务（运行中不可删；已完成连带报告/缓存）
  GET  /video/api/reports            报告列表（title/duration/has_video）
  GET  /video/api/reports/{id}       报告 payload
  PUT  /video/api/reports/{id}       保存修订
  DELETE /video/api/reports/{id}     删除报告+缓存（?delete_media=false 保留原片）
  GET  /video/report/{id}            报告页（媒体走 /video/media/）
  GET  /video/media/{name}           视频流（Range，FileResponse 流式）
  GET  /video/api/health             健康检查

v2 变化：媒体流式（不再整文件读内存）、上传大小/时长上限、任务落盘持久化。
"""
import json
import os
import queue
import threading
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

_ROOT = os.path.abspath(os.path.dirname(__file__))
REPORTS = os.path.join(_ROOT, "data", "reports")
MEDIA = os.path.join(_ROOT, "data", "media")
TASKS_FILE = os.path.join(_ROOT, "data", "tasks.json")
ALLOWED_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".flv", ".webm", ".ts"}
MAX_UPLOAD = 2 * 1024 ** 3  # 2GB（与前端一致）
MAX_DURATION = 3 * 3600     # 3 小时

app = FastAPI(title="课堂智能分析")

# ---------------- 任务队列（单 worker 串行，避免多视频争抢 GPU） ----------------

TASKS = {}
_QUEUE = queue.Queue()


def _save_tasks():
    try:
        os.makedirs(os.path.dirname(TASKS_FILE), exist_ok=True)
        with open(TASKS_FILE, "w", encoding="utf-8") as f:
            json.dump(list(TASKS.values())[-200:], f, ensure_ascii=False)
    except Exception:
        pass


def _load_tasks():
    if not os.path.exists(TASKS_FILE):
        return
    try:
        with open(TASKS_FILE, encoding="utf-8") as f:
            for t in json.load(f):
                if t.get("status") in ("queued", "running"):
                    t["status"] = "error"
                    t["error"] = "服务重启中断，请重试"
                TASKS[t["id"]] = t
    except Exception:
        pass


def _worker():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    from run_all import run as run_pipeline
    while True:
        tid = _QUEUE.get()
        t = TASKS.get(tid)
        if t is None:
            continue
        t.update(status="running", percent=0)
        _save_tasks()

        def cb(d):
            t.update(percent=int(d.get("pct") or 0))

        try:
            vid = run_pipeline(t["path"], progress=cb)
            t.update(status="done", percent=100, report_id=vid)
        except Exception as e:
            t.update(status="error", error=str(e)[:300])
            print(f"[task {tid}] 失败: {e}")
        _save_tasks()
        _QUEUE.task_done()


threading.Thread(target=_worker, daemon=True).start()
_load_tasks()


# ---------------- 上传与任务接口 ----------------

def _save_name(filename):
    name = os.path.basename(filename or "video.mp4").replace("\\", "_").replace("/", "_")
    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED_EXT:
        return None
    return name


@app.post("/video/api/uploads")
async def uploads(request: Request, filename: str = "", attach_to: str = ""):
    """octet-stream 直传（XHR 方式，与 codex 页面一致）。"""
    name = _save_name(filename)
    if name is None:
        return JSONResponse({"detail": "不支持的文件格式"}, status_code=400)
    ext = os.path.splitext(name)[1].lower()
    clen = request.headers.get("content-length")
    if clen and (not clen.isdecimal() or int(clen) > MAX_UPLOAD):
        return JSONResponse({"detail": "单个视频不能超过 2GB"}, status_code=413)
    dst = os.path.join(MEDIA, name)
    os.makedirs(MEDIA, exist_ok=True)
    # 流式写入临时文件，同时计算内容 sha256（同内容 → 稳定指纹 → 幂等）
    import hashlib as _hl
    tmp = os.path.join(MEDIA, f"_tmp_{uuid.uuid4().hex[:8]}{ext}")
    sha = _hl.sha256()
    size = 0
    with open(tmp, "wb") as w:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD:
                w.close()
                os.remove(tmp)
                return JSONResponse({"detail": "单个视频不能超过 2GB"}, status_code=413)
            sha.update(chunk)
            w.write(chunk)
    if size == 0:
        os.remove(tmp)
        return JSONResponse({"detail": "上传内容为空"}, status_code=400)
    stem = os.path.splitext(name)[0]
    dst = os.path.join(MEDIA, f"{stem}_{sha.hexdigest()[:8]}{ext}")
    # 时长上限校验（过长直接拒绝，避免占满 GPU 队列）
    try:
        from run_all import _duration
        dur = _duration(tmp)
        if dur > MAX_DURATION:
            os.remove(tmp)
            return JSONResponse({"detail": "视频超过 3 小时上限"}, status_code=400)
    except Exception:
        os.remove(tmp)
        return JSONResponse({"detail": "无法读取视频"}, status_code=400)
    if attach_to:
        os.replace(tmp, dst)
        p = _report_json(attach_to)
        if p is None:
            os.remove(dst)
            return JSONResponse({"detail": "报告不存在"}, status_code=404)
        from run_all import _duration as _dur2
        dur = _dur2(dst)
        if abs(dur - (p.get("dur") or 0)) > 3:
            os.remove(dst)
            return JSONResponse({"detail": f"视频时长不符（{int(dur // 60)}分{int(dur % 60)}秒，报告为 {int((p.get('dur') or 0) // 60)}分{int((p.get('dur') or 0) % 60)}秒），请确认是同一节课原片。"}, status_code=400)
        p["name"] = name
        p["src"] = f"media/{name}"
        with open(os.path.join(REPORTS, f"{attach_to}.json"), "w", encoding="utf-8") as f:
            json.dump(p, f, ensure_ascii=False)
        from build_report import build
        build(p, dst)
        return {"report_id": attach_to}
    # 内容指纹幂等：同内容视频已出报告 → 直接返回，不重复解析
    vid = __import__("hashlib").md5(os.path.basename(dst).encode()).hexdigest()[:32]
    if os.path.exists(os.path.join(REPORTS, f"{vid}.json")):
        os.remove(tmp)
        return {"report_id": vid, "cached": True}
    if not os.path.exists(dst):
        os.replace(tmp, dst)
    else:
        os.remove(tmp)          # 同内容文件已在（解析中/上次未出报告），复用现有文件
    tid = uuid.uuid4().hex[:32]
    TASKS[tid] = {"id": tid, "path": dst, "filename": os.path.basename(dst), "status": "queued",
                  "percent": 0, "error": "", "report_id": None, "ts": time.time()}
    _save_tasks()
    _QUEUE.put(tid)
    return {"id": tid}


@app.get("/video/api/jobs")
def api_jobs():
    lst = sorted(TASKS.values(), key=lambda t: t["ts"], reverse=True)[:50]
    return [{"id": t["id"], "filename": t["filename"], "status": t["status"],
             "percent": int(t.get("percent") or 0), "error": t.get("error") or "",
             "report_id": t.get("report_id")} for t in lst]


@app.post("/video/api/jobs/{tid}/retry")
def retry_job(tid: str):
    t = TASKS.get(tid)
    if t is None:
        return JSONResponse({"detail": "任务不存在"}, status_code=404)
    if t["status"] not in ("error", "done"):
        return JSONResponse({"detail": "任务进行中，无法重试"}, status_code=400)
    t.update(status="queued", percent=0, error="", report_id=None)
    _save_tasks()
    _QUEUE.put(tid)
    return {"ok": True}


@app.get("/video/api/health")
def api_health():
    return {"ok": True, "tasks": len(TASKS), "reports": len(_list_reports())}


# ---------------- 删除接口 ----------------

def _safe_id(v):
    """id 只允许 hex（uuid/md5 产物），防止路径穿越。"""
    return bool(v) and len(v) <= 64 and all(c in "0123456789abcdef" for c in v)


@app.delete("/video/api/jobs/{tid}")
def delete_job(tid: str):
    """删除任务记录；运行中不可删；已完成任务默认同时删除其报告与缓存。"""
    t = TASKS.get(tid)
    if t is None:
        return JSONResponse({"detail": "任务不存在"}, status_code=404)
    if t["status"] == "running":
        return JSONResponse({"detail": "任务正在分析，无法删除"}, status_code=409)
    report_deleted = False
    if t["status"] == "done" and t.get("report_id"):
        _delete_report_files(t["report_id"], delete_media=True,
                             media_path=t.get("path"))
        report_deleted = True
    TASKS.pop(tid, None)
    _save_tasks()
    return {"ok": True, "report_deleted": report_deleted}


def _delete_report_files(rid, delete_media=True, media_path=None):
    """删除报告 json/html、中间缓存，可选删除上传原片。返回删除的文件数。

    media_path: 任务记录里的实际上传文件路径（带内容指纹后缀），优先用它删原片。
    """
    import shutil
    n = 0
    p = _report_json(rid)
    name = os.path.basename((p or {}).get("name") or "")
    for path in (os.path.join(REPORTS, f"{rid}.json"),
                 os.path.join(REPORTS, f"{rid}.html")):
        if os.path.exists(path):
            os.remove(path)
            n += 1
    try:
        import run_all
        cache = run_all.CACHE
        for suf in (".wav", ".asr.json", ".asr.json.ver", ".vision.json",
                    ".vision.json.ver", ".dual.json", ".dual.json.ver",
                    ".rows.json", "_frames.ver"):
            path = os.path.join(cache, rid + suf)
            if os.path.exists(path):
                os.remove(path)
                n += 1
        frames = os.path.join(cache, f"{rid}_frames")
        if os.path.isdir(frames):
            shutil.rmtree(frames, ignore_errors=True)
            n += 1
    except Exception:
        pass
    if delete_media:
        cands = []
        if media_path:
            cands.append(media_path)
        if name:
            cands += [os.path.join(MEDIA, name), os.path.join(REPORTS, "media", name)]
        for path in cands:
            if path and os.path.exists(path):
                os.remove(path)
                n += 1
    return n


@app.delete("/video/api/reports/{rid}")
def delete_report(rid: str, delete_media: bool = True):
    """删除历史报告及其缓存；delete_media=1（默认）同时删除上传原片。"""
    if not _safe_id(rid):
        return JSONResponse({"detail": "报告标识无效"}, status_code=400)
    if _report_json(rid) is None and not os.path.exists(os.path.join(REPORTS, f"{rid}.html")):
        return JSONResponse({"detail": "报告不存在"}, status_code=404)
    removed = _delete_report_files(rid, delete_media=delete_media,
                                   media_path=next((t.get("path") for t in TASKS.values()
                                                    if t.get("report_id") == rid), None))
    # 清理指向该报告的任务记录，避免列表残留“查看报告”死链
    for tid in [t["id"] for t in TASKS.values() if t.get("report_id") == rid]:
        TASKS.pop(tid, None)
    _save_tasks()
    return {"ok": True, "removed": removed}


# ---------------- 报告接口 ----------------

def _report_json(rid):
    path = os.path.join(REPORTS, f"{rid}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _list_reports():
    out = []
    if not os.path.isdir(REPORTS):
        return out
    for f in sorted(os.listdir(REPORTS)):
        if f.endswith(".json"):
            try:
                with open(os.path.join(REPORTS, f), encoding="utf-8") as fh:
                    p = json.load(fh)
                name = p.get("name") or ""
                has_video = (os.path.exists(os.path.join(REPORTS, "media", name))
                             or os.path.exists(os.path.join(MEDIA, name)))
                out.append({"id": p["online_id"], "title": p["title"],
                            "duration": p.get("dur", 0), "has_video": has_video})
            except Exception:
                continue
    return out


@app.get("/video/api/reports")
def api_reports():
    return _list_reports()


@app.get("/video/api/reports/{rid}")
def api_report(rid: str):
    p = _report_json(rid)
    if p is None:
        return JSONResponse({"detail": "报告不存在"}, status_code=404)
    return p


@app.put("/video/api/reports/{rid}")
async def save_report(rid: str, req: Request):
    current = _report_json(rid)
    if current is None:
        return JSONResponse({"detail": "报告不存在"}, status_code=404)
    data = await req.json()
    if not isinstance(data, dict) or data.get("online_id") != rid:
        return JSONResponse({"detail": "报告标识不匹配"}, status_code=400)
    if data.get("online_version", 0) != current.get("online_version", 0):
        return JSONResponse({"detail": "报告已被其他人修改，请刷新后重试"}, status_code=409)
    data["online_version"] = current.get("online_version", 0) + 1
    # Regenerate HTML too: opening a saved report must show the saved revisions.
    from build_report import build
    build(data)
    with open(os.path.join(REPORTS, f"{rid}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return {"version": data["online_version"]}


@app.get("/video/report/{rid}", response_class=HTMLResponse)
def report_page(rid: str):
    path = os.path.join(REPORTS, f"{rid}.html")
    if not os.path.exists(path):
        return HTMLResponse("<h3>报告不存在</h3>", status_code=404)
    with open(path, encoding="utf-8") as f:
        html = f.read()
    html = html.replace('"src":"media/', '"src":"/video/media/')
    return HTMLResponse(html)


@app.get("/video/media/{name}")
def media(name: str):
    """视频流：FileResponse 流式 + Range（大文件不读内存）。"""
    path = os.path.join(MEDIA, os.path.basename(name))
    if not os.path.exists(path):
        # 兼容离线报告复制到 reports/media 的情况
        alt = os.path.join(REPORTS, "media", os.path.basename(name))
        if os.path.exists(alt):
            path = alt
        else:
            return JSONResponse({"detail": "not found"}, status_code=404)
    return FileResponse(path, media_type="video/mp4", filename=os.path.basename(name))


_UPLOAD_HTML = os.path.join(_ROOT, "web", "upload.html")


@app.get("/video")
def home():
    with open(_UPLOAD_HTML, encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/")
def root():
    return HTMLResponse(
        "<!doctype html><html lang=zh-CN><meta charset=utf-8><title>智慧校园</title>"
        "<body style='font-family:Microsoft YaHei,sans-serif;padding:40px'>"
        "<h2>智慧校园（演示占位）</h2><p><a href='/video'>课堂智能分析</a></p></body>")


if __name__ == "__main__":
    import sys
    import uvicorn
    sys.stdout.reconfigure(encoding="utf-8")
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="warning")
