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
_LOCK = threading.RLock()  # 保护 TASKS 状态迁移与快照（请求线程 vs worker）


def _save_tasks():
    try:
        from pipeline.io_utils import atomic_write_json
        with _LOCK:
            snapshot = [dict(t) for t in TASKS.values()][-200:]
        atomic_write_json(TASKS_FILE, snapshot)
    except Exception as e:
        print(f"[server] 任务记录保存失败: {e}")


def _load_tasks():
    if not os.path.exists(TASKS_FILE):
        return
    try:
        with open(TASKS_FILE, encoding="utf-8") as f:
            records = json.load(f)
        skipped = 0
        for t in records if isinstance(records, list) else []:
            # 逐条校验：一条坏记录不拖垮全部任务列表
            if not isinstance(t, dict) or not t.get("id") or not t.get("path"):
                skipped += 1
                continue
            t.setdefault("filename", os.path.basename(t["path"]))
            t.setdefault("ts", 0)
            t.setdefault("percent", 0)
            t.setdefault("error", "")
            t.setdefault("report_id", None)
            if t.get("status") in ("queued", "running"):
                t["status"] = "error"
                t["error"] = "服务重启中断，请重试"
            TASKS[t["id"]] = t
        if skipped:
            print(f"[server] tasks.json 跳过 {skipped} 条坏记录")
    except Exception as e:
        # 损坏文件备份保留供人工恢复，不静默吞掉让任务记录凭空消失
        backup = TASKS_FILE + f".corrupt-{int(time.time())}"
        try:
            os.replace(TASKS_FILE, backup)
        except OSError:
            backup = "(备份失败)"
        print(f"[server] tasks.json 损坏（{e}），已备份到 {backup}，任务列表从空开始")


def _worker():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    while True:
        tid = _QUEUE.get()
        try:
            with _LOCK:
                t = TASKS.get(tid)
                if t is None or t.get("status") != "queued":
                    continue  # 已被删除/状态已变，不拿旧引用开跑
                t.update(status="running", percent=0)
            _save_tasks()

            def cb(d):
                try:
                    pct = int(float(d.get("pct") or 0))
                except (TypeError, ValueError):
                    return
                with _LOCK:
                    if tid in TASKS:
                        TASKS[tid]["percent"] = max(0, min(100, pct))

            try:
                from run_all import run as run_pipeline
                vid = run_pipeline(t["path"], progress=cb)
                with _LOCK:
                    if tid in TASKS:
                        TASKS[tid].update(status="done", percent=100, report_id=vid)
            except Exception as e:
                with _LOCK:
                    if tid in TASKS:
                        TASKS[tid].update(status="error", error=str(e)[:300])
                print(f"[task {tid}] 失败: {e}")
            _save_tasks()
        except Exception as e:
            # worker 永不退出：任何意外只影响当前任务，队列继续
            print(f"[worker] 意外异常（任务 {tid}）: {e}")
        finally:
            _QUEUE.task_done()


threading.Thread(target=_worker, daemon=True).start()
_load_tasks()


# ---------------- 上传与任务接口 ----------------

def _save_name(filename):
    name = os.path.basename(filename or "video.mp4").replace("\\", "_").replace("/", "_")
    stem, ext = os.path.splitext(name)
    ext = ext.lower()
    if ext not in ALLOWED_EXT:
        return None
    stem = stem.strip(" .")[:100] or "video"  # 超长名/Windows 保留名防护
    if stem.upper() in ("CON", "PRN", "AUX", "NUL") or \
            (len(stem) == 4 and stem[:3].upper() in ("COM", "LPT") and stem[3].isdigit()):
        stem = "_" + stem
    return stem + ext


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
    try:
        with open(tmp, "wb") as w:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    return JSONResponse({"detail": "单个视频不能超过 2GB"},
                                        status_code=413)
                sha.update(chunk)
                w.write(chunk)
    except Exception:
        # 客户端断开/取消/磁盘满：不留 _tmp_ 残骸填盘
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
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
        # 校验全部通过后才落盘：校验失败绝不删已存在的同内容原片
        if not _safe_id(attach_to):
            os.remove(tmp)
            return JSONResponse({"detail": "报告标识无效"}, status_code=400)
        p = _report_json(attach_to)
        if p is None:
            os.remove(tmp)
            return JSONResponse({"detail": "报告不存在"}, status_code=404)
        if abs(dur - (p.get("dur") or 0)) > 3:
            os.remove(tmp)
            return JSONResponse({"detail": f"视频时长不符（{int(dur // 60)}分{int(dur % 60)}秒，报告为 {int((p.get('dur') or 0) // 60)}分{int((p.get('dur') or 0) % 60)}秒），请确认是同一节课原片。"}, status_code=400)
        if not os.path.exists(dst):
            os.replace(tmp, dst)
        else:
            os.remove(tmp)
        from urllib.parse import quote as _quote
        p["name"] = os.path.basename(dst)
        p["src"] = f"media/{_quote(os.path.basename(dst))}"
        from build_report import build
        build(p, dst)  # build 失败则 JSON 不动，不留半更新状态
        from pipeline.io_utils import atomic_write_json
        atomic_write_json(os.path.join(REPORTS, f"{attach_to}.json"), p)
        return {"report_id": attach_to}
    # 内容指纹幂等：同内容视频已出报告 → 直接返回，不重复解析
    # 与 run_all 的 vid 算法一致：sha256(文件名+内容哈希)
    vid = _hl.sha256((os.path.basename(dst) + sha.hexdigest()).encode()).hexdigest()[:32]
    if os.path.exists(os.path.join(REPORTS, f"{vid}.json")):
        os.remove(tmp)
        return {"report_id": vid, "cached": True}
    if not os.path.exists(dst):
        os.replace(tmp, dst)
    else:
        os.remove(tmp)          # 同内容文件已在（解析中/上次未出报告），复用现有文件
    tid = uuid.uuid4().hex[:32]
    with _LOCK:
        TASKS[tid] = {"id": tid, "path": dst, "filename": os.path.basename(dst),
                      "status": "queued", "percent": 0, "error": "",
                      "report_id": None, "ts": time.time()}
        # 内存里也裁剪（落盘只存 200 条，字典本身此前无上限增长）
        if len(TASKS) > 500:
            done = sorted((t for t in TASKS.values()
                           if t["status"] in ("done", "error")),
                          key=lambda t: t.get("ts") or 0)
            for t in done[:len(TASKS) - 500]:
                TASKS.pop(t["id"], None)
    _save_tasks()
    _QUEUE.put(tid)
    return {"id": tid}


@app.get("/video/api/jobs")
def api_jobs():
    with _LOCK:
        snapshot = [dict(t) for t in TASKS.values()]
    lst = sorted(snapshot, key=lambda t: t.get("ts") or 0, reverse=True)[:50]
    return [{"id": t["id"], "filename": t.get("filename") or "", "status": t["status"],
             "percent": int(t.get("percent") or 0), "error": t.get("error") or "",
             "report_id": t.get("report_id")} for t in lst]


@app.post("/video/api/jobs/{tid}/retry")
def retry_job(tid: str):
    with _LOCK:
        t = TASKS.get(tid)
        if t is None:
            return JSONResponse({"detail": "任务不存在"}, status_code=404)
        if t["status"] not in ("error", "done"):
            return JSONResponse({"detail": "任务进行中，无法重试"}, status_code=400)
        if not t.get("path") or not os.path.exists(t["path"]):
            return JSONResponse({"detail": "原片已不存在，无法重新分析，请重新上传"},
                                status_code=400)
        # 不清 report_id：重跑失败时旧报告仍可达，不成孤儿
        t.update(status="queued", percent=0, error="")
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


# 文件清理放后台：帧目录有数千张图、原片可达 GB 级，同步删除会让接口
# 卡数秒到数十秒（分析任务占满 CPU 时更明显），前端行也迟迟不消失。
# 策略：先把文件改名为 .deleting-*（同盘改名是瞬时的，列表立刻干净，
# 也避免误删之后同名重新上传的文件），再由后台线程慢慢真删；
# 改名失败（Windows 下文件被浏览器流式播放锁定）则带 mtime 校验重试，
# 校验可防止误删锁定解除前同名重传的新文件。
_PURGE_THREADS = []
_PURGE_LOCK = threading.Lock()


def _purge_async(paths):
    """paths: 文件/目录路径列表。改名后后台删除，返回纳入清理的数量。"""
    items = []
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        try:
            st = os.stat(path)
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            stamp = None
        trash = f"{path}.deleting-{uuid.uuid4().hex[:8]}"
        try:
            os.replace(path, trash)
            items.append((trash, None))
        except OSError:
            items.append((path, stamp))  # 被锁定：原地重试，删前校验 mtime
    if not items:
        return 0

    def _work():
        import shutil
        pending = list(items)
        for _ in range(30):  # 最长重试约 1 分钟，等浏览器释放文件锁
            rest = []
            for path, stamp in pending:
                try:
                    if stamp is not None:
                        st = os.stat(path)
                        if (st.st_mtime_ns, st.st_size) != stamp:
                            continue  # 已是同名新文件，不动它
                    if os.path.isdir(path):
                        shutil.rmtree(path)
                    elif os.path.exists(path):
                        os.remove(path)
                except FileNotFoundError:
                    pass
                except OSError:
                    rest.append((path, stamp))
            pending = rest
            if not pending:
                break
            time.sleep(2)
        if pending:
            print(f"[purge] 仍有文件删不掉（下次启动清扫）: {[p for p, _ in pending]}")

    th = threading.Thread(target=_work, daemon=True)
    with _PURGE_LOCK:
        _PURGE_THREADS[:] = [t for t in _PURGE_THREADS if t.is_alive()]
        _PURGE_THREADS.append(th)
    th.start()
    return len(items)


def _wait_purges(timeout=10):
    """等后台清理完成（测试用）。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        with _PURGE_LOCK:
            alive = [t for t in _PURGE_THREADS if t.is_alive()]
        if not alive:
            return True
        for t in alive:
            t.join(max(0.05, deadline - time.time()))
    return False


def _sweep_leftovers():
    """启动清扫：上次没删完的 .deleting-* 与中断上传的 _tmp_* 临时文件。"""
    leftovers = []
    for d in (MEDIA, REPORTS, os.path.join(REPORTS, "media")):
        if os.path.isdir(d):
            leftovers += [os.path.join(d, f) for f in os.listdir(d)
                          if ".deleting-" in f or f.startswith("_tmp_")]
    try:
        import run_all
        if os.path.isdir(run_all.CACHE):
            leftovers += [os.path.join(run_all.CACHE, f)
                          for f in os.listdir(run_all.CACHE)
                          if ".deleting-" in f]
    except Exception:
        pass
    if leftovers:
        _purge_async(leftovers)


@app.delete("/video/api/jobs/{tid}")
def delete_job(tid: str):
    """删除任务记录；运行中不可删；已完成连带报告/缓存，排队/失败连带原片。"""
    with _LOCK:
        t = TASKS.get(tid)
        if t is None:
            return JSONResponse({"detail": "任务不存在"}, status_code=404)
        if t["status"] == "running":
            return JSONResponse({"detail": "任务正在分析，无法删除"}, status_code=409)
        TASKS.pop(tid, None)
        # 同 report_id 的兄弟任务一并清理，不留指向已删报告的死链
        siblings = []
        if t.get("report_id"):
            siblings = [x["id"] for x in TASKS.values()
                        if x.get("report_id") == t["report_id"]]
            for sid in siblings:
                TASKS.pop(sid, None)
        shared = bool(t.get("path")) and any(
            x.get("path") == t["path"] for x in TASKS.values())
    _save_tasks()
    report_deleted = False
    if t["status"] == "done" and t.get("report_id"):
        _delete_report_files(t["report_id"], delete_media=not shared,
                             media_path=None if shared else t.get("path"))
        report_deleted = True
    elif t.get("path") and not shared:
        # 排队/失败任务此前只删记录，原片留在 data/media 成孤儿；
        # 但同内容多任务共享原片时不删，免得弄坏另一个任务
        _purge_async([t["path"]])
    return {"ok": True, "report_deleted": report_deleted}


def _media_candidates(name, media_path=None):
    """原片的全部可能位置：任务 path、data/media、data/reports/media
    三处的同名确切文件。"""
    # 只删确切文件：按 base 扫全部指纹变体会误删同名不同内容的其他课原片
    # （lesson_aaaaaaaa 与 lesson_bbbbbbbb 是两节不同的课）
    cands = [media_path] if media_path else []
    if name:
        for d in (MEDIA, os.path.join(REPORTS, "media")):
            cands.append(os.path.join(d, name))
    return list(dict.fromkeys(cands))


def _delete_report_files(rid, delete_media=True, media_path=None):
    """删除报告 json/html、全部中间缓存，可选删除上传原片。

    记录类文件改名后立即从列表消失，大文件后台清理（见 _purge_async）。
    返回纳入清理的文件数。
    """
    p = _report_json(rid)
    name = os.path.basename((p or {}).get("name") or "")
    paths = [os.path.join(REPORTS, f"{rid}.json"),
             os.path.join(REPORTS, f"{rid}.html")]
    try:
        import run_all
        cache = run_all.CACHE
        if os.path.isdir(cache):
            # 按 id 前缀全扫：wav/asr/vision/dual/rows/各 .ver/帧目录，
            # 以及将来新增的缓存类型，都不会漏
            paths += [os.path.join(cache, f) for f in os.listdir(cache)
                      if f.startswith(rid + ".") or f.startswith(rid + "_frames")]
    except Exception:
        pass
    if delete_media:
        paths += _media_candidates(name, media_path)
    return _purge_async(paths)


@app.delete("/video/api/reports/{rid}")
def delete_report(rid: str, delete_media: bool = True):
    """删除历史报告及其缓存；delete_media=1（默认）同时删除上传原片。"""
    if not _safe_id(rid):
        return JSONResponse({"detail": "报告标识无效"}, status_code=400)
    # 坏 JSON 报告也要能删（此前 _report_json 抛错/返回 None 时删不掉）
    if not (os.path.exists(os.path.join(REPORTS, f"{rid}.json"))
            or os.path.exists(os.path.join(REPORTS, f"{rid}.html"))):
        return JSONResponse({"detail": "报告不存在"}, status_code=404)
    with _LOCK:
        media_paths = [t.get("path") for t in TASKS.values()
                       if t.get("report_id") == rid and t.get("path")]
        for tid in [t["id"] for t in TASKS.values() if t.get("report_id") == rid]:
            TASKS.pop(tid, None)
        shared = any(t.get("path") in media_paths for t in TASKS.values())
    _save_tasks()
    removed = _delete_report_files(
        rid, delete_media=delete_media and not shared,
        media_path=media_paths[0] if media_paths and not shared else None)
    if delete_media and not shared and len(media_paths) > 1:
        removed += _purge_async(media_paths[1:])
    return {"ok": True, "removed": removed}


_sweep_leftovers()


# ---------------- 报告接口 ----------------

def _report_json(rid):
    if not _safe_id(rid):
        return None  # 路径穿越防护：所有报告入口统一校验
    path = os.path.join(REPORTS, f"{rid}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[server] 报告 JSON 损坏 {rid}: {e}")
        return None


_REPORT_CACHE = {}  # path -> (mtime_ns, size, entry)；轮询刷新不再全量解析


def _list_reports():
    out = []
    if not os.path.isdir(REPORTS):
        return out
    seen = set()
    for f in sorted(os.listdir(REPORTS)):
        if not f.endswith(".json"):
            continue
        path = os.path.join(REPORTS, f)
        seen.add(path)
        try:
            st = os.stat(path)
            cached = _REPORT_CACHE.get(path)
            if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                entry = dict(cached[2])
            else:
                with open(path, encoding="utf-8") as fh:
                    p = json.load(fh)
                entry = {"id": p["online_id"], "title": p["title"],
                         "duration": p.get("dur", 0), "_name": p.get("name") or ""}
                _REPORT_CACHE[path] = (st.st_mtime_ns, st.st_size, entry)
                entry = dict(entry)
            name = entry.pop("_name")
            entry["has_video"] = (os.path.exists(os.path.join(REPORTS, "media", name))
                                  or os.path.exists(os.path.join(MEDIA, name)))
            out.append(entry)
        except Exception:
            continue
    for path in list(_REPORT_CACHE):
        if path not in seen:
            del _REPORT_CACHE[path]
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
    if not _safe_id(rid):
        return JSONResponse({"detail": "报告标识无效"}, status_code=400)
    clen = req.headers.get("content-length")
    if clen and clen.isdecimal() and int(clen) > 20 * 1024 * 1024:
        return JSONResponse({"detail": "修订内容过大"}, status_code=413)
    try:
        data = await req.json()
    except Exception:
        return JSONResponse({"detail": "请求不是合法 JSON"}, status_code=400)
    if not isinstance(data, dict) or data.get("online_id") != rid:
        return JSONResponse({"detail": "报告标识不匹配"}, status_code=400)
    with _LOCK:  # 读版本-校验-写在锁内，乐观锁才有效
        current = _report_json(rid)
        if current is None:
            return JSONResponse({"detail": "报告不存在"}, status_code=404)
        if data.get("online_version", 0) != current.get("online_version", 0):
            return JSONResponse({"detail": "报告已被其他人修改，请刷新后重试"},
                                status_code=409)
        data["online_version"] = current.get("online_version", 0) + 1
        # 标注闭环：原始预测以库中版本为准留存，客户端提交的
        # acts_original 一律忽略（防改写标注基准）。旧报告没有
        # acts_original 且从未修订过（version=0）时，当前 acts
        # 即原始预测；已修订过的旧报告原始预测已丢失，标 None，
        # 不拿修订版冒充原始预测污染评估。
        original = current.get("acts_original")
        if not original and not current.get("online_version"):
            original = current.get("acts")
        data["acts_original"] = original
        prev_revision = current.get("revision") or {}
        revision = {"count": int(prev_revision.get("count") or 0) + 1,
                    "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if original:
            from pipeline.evaluate import act_diff
            revision["diff"] = act_diff(original, data.get("acts") or [],
                                        float(data.get("dur") or 0))
        data["revision"] = revision
        from build_report import build
        build(data)
        from pipeline.io_utils import atomic_write_json
        atomic_write_json(os.path.join(REPORTS, f"{rid}.json"), data)
    return {"version": data["online_version"]}


@app.get("/video/report/{rid}", response_class=HTMLResponse)
def report_page(rid: str):
    if not _safe_id(rid):
        return HTMLResponse("<h3>报告不存在</h3>", status_code=404)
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
    _types = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
              ".webm": "video/webm", ".mkv": "video/x-matroska",
              ".avi": "video/x-msvideo", ".flv": "video/x-flv", ".ts": "video/mp2t"}
    ext = os.path.splitext(path)[1].lower()
    return FileResponse(path, media_type=_types.get(ext, "video/mp4"),
                        filename=os.path.basename(name),
                        content_disposition_type="inline")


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
