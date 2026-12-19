# -*- coding: utf-8 -*-
"""课堂观察在线服务：上传视频 → 自动解析 → 报告列表 / 修订 / 媒体回放。

启动：python server.py  →  http://127.0.0.1:8080/video
接口（与 codex 版入口页对齐）：
  GET  /video                        上传+任务+报告列表页
  POST /video/api/uploads?filename=  上传视频（octet-stream 流），返回 {id}
  GET  /video/api/jobs               任务状态（filename/status/percent/report_id）
  POST /video/api/jobs/{id}/retry    失败重试
  GET  /video/api/reports            报告列表（title/duration/has_video）
  GET  /video/api/reports/{id}       报告 payload
  PUT  /video/api/reports/{id}       保存修订
  GET  /video/report/{id}            报告页（媒体走 /video/media/）
  GET  /video/media/{name}           视频流（Range）
"""
import json
import os
import queue
import re
import threading
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

_ROOT = os.path.abspath(os.path.dirname(__file__))
REPORTS = os.path.join(_ROOT, "data", "reports")
MEDIA = os.path.join(_ROOT, "data", "media")
ALLOWED_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".flv", ".webm", ".ts"}

app = FastAPI(title="课堂智能分析")

# ---------------- 任务队列（单 worker 串行，避免多视频争抢 GPU） ----------------

TASKS = {}
_QUEUE = queue.Queue()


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

        def cb(d):
            t.update(percent=int(d.get("pct") or 0))

        try:
            vid = run_pipeline(t["path"], progress=cb)
            t.update(status="done", percent=100, report_id=vid)
        except Exception as e:
            t.update(status="error", error=str(e)[:300])
            print(f"[task {tid}] 失败: {e}")
        _QUEUE.task_done()


threading.Thread(target=_worker, daemon=True).start()


# ---------------- 上传与任务接口 ----------------

def _save_name(filename):
    name = os.path.basename(filename or "video.mp4").replace("\\", "_").replace("/", "_")
    ext = os.path.splitext(name)[1].lower()
    if ext not in {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".flv", ".webm", ".ts"}:
        return None
    return name


@app.post("/video/api/uploads")
async def uploads(request: Request, filename: str = "", attach_to: str = ""):
    """octet-stream 直传（XHR 方式，与 codex 页面一致）。"""
    name = _save_name(filename)
    if name is None:
        return JSONResponse({"detail": "不支持的文件格式"}, status_code=400)
    dst = os.path.join(MEDIA, name)
    os.makedirs(MEDIA, exist_ok=True)
    with open(dst, "wb") as w:
        async for chunk in request.stream():
            w.write(chunk)
    if attach_to:
        # 关联原片：校验时长一致后更新报告 payload 的 name/src
        p = _report_json(attach_to)
        if p is None:
            return JSONResponse({"detail": "报告不存在"}, status_code=404)
        from run_all import _duration
        dur = _duration(dst)
        if abs(dur - (p.get("dur") or 0)) > 3:
            return JSONResponse({"detail": f"视频时长不符（{int(dur // 60)}分{int(dur % 60)}秒，报告为 {int((p.get('dur') or 0) // 60)}分{int((p.get('dur') or 0) % 60)}秒），请确认是同一节课原片。"}, status_code=400)
        p["name"] = name
        p["src"] = f"media/{name}"
        with open(os.path.join(REPORTS, f"{attach_to}.json"), "w", encoding="utf-8") as f:
            json.dump(p, f, ensure_ascii=False)
        from build_report import build
        build(p, dst)
        return {"report_id": attach_to}
    # 同名视频已有报告 → 直接返回报告（指纹缓存幂等）
    vid = __import__("hashlib").md5(name.encode()).hexdigest()[:32]
    if os.path.exists(os.path.join(REPORTS, f"{vid}.json")):
        return {"id": vid, "report_id": vid, "cached": True}
    tid = uuid.uuid4().hex[:32]
    TASKS[tid] = {"id": tid, "path": dst, "filename": name, "status": "queued",
                  "percent": 0, "error": "", "report_id": None, "ts": time.time()}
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
    _QUEUE.put(tid)
    return {"ok": True}


# ---------------- 报告接口 ----------------

def _report_json(rid):
    path = os.path.join(REPORTS, f"{rid}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _list_reports():
    out = []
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
    data = await req.json()
    data["online_version"] = (data.get("online_version") or 0) + 1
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
def media(name: str, request: Request):
    path = os.path.join(MEDIA, os.path.basename(name))
    if not os.path.exists(path):
        return Response("not found", status_code=404)
    size = os.path.getsize(path)
    rng = request.headers.get("range", "")
    m = re.match(r"bytes=(\d+)-(\d*)", rng)
    if m:
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else size - 1
        end = min(end, size - 1)
        with open(path, "rb") as fh:
            fh.seek(start)
            chunk = fh.read(end - start + 1)
        return Response(chunk, status_code=206, media_type="video/mp4", headers={
            "Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes"})
    with open(path, "rb") as fh:
        data = fh.read()
    return Response(data, media_type="video/mp4",
                    headers={"Accept-Ranges": "bytes", "Content-Length": str(size)})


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
