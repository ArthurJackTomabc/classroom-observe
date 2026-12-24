# -*- coding: utf-8 -*-
"""画面识别：YOLO11-pose 逐秒推理 + 姿态规则 → 每 2s 画面指标。

v3 改进（举手/站立/伏案误报的主因是“教师手势被当成全班行为”）：
- 讲台区分离：教师在画面上部讲台做手势（指点板书、抬手讲解）会被 v2
  当成学生举手/站立。v3 自动估计讲台区（帧上部持续存在的大目标），
  行为计数只统计学生区；讲台区人数单独输出。可用 CLASSROOM_TEACHER_ZONE
  显式指定 y 边界（画面高度比例）。
- 举手阈值收紧：腕需高于肩 0.35 倍肩髋距（v2 为 0.15，教师板书手势大量误报），
  且腕需高于鼻或肘部上抬佐证；窗口内需 ≥2/3 采样帧持续才计数（去单帧抖动）。
- 伏案（write）需鼻明显低于肩线（0.25 倍尺度，v2 为 0.05）且双腕在桌面高度带。
- 行为事件需 ≥2 个连续窗口（约 4s）才输出，单窗口毛刺不再进候选列表。
- 窗口统计输出中位数为主（max 易被单帧误检拉爆），raw 峰值单独保留供复核。

推理：onnxruntime（DML/CUDA 优先，CPU 兜底），输出 [1, 56, 8400]。
姿态规则（COCO17：0鼻 5/6肩 9/10腕 7/8肘 11/12髋）。
"""
import json
import os
import time

import numpy as np

from pipeline import config as C

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WIN = 2.0
# 讲台区自动估计的兜底边界（画面高度比例）：上部 32% 视为讲台候选区
_ZONE_FALLBACK = 0.32


_EFFECTIVE_MODEL = None


def effective_model():
    return _EFFECTIVE_MODEL or C.YOLO_MODEL


def _fallback_n():
    """默认 s 模型文件缺失但旧 n 模型在时回退 n，不让升级默认值
    把已有部署打挂；报告 meta 会如实记录实际用的模型。"""
    global _EFFECTIVE_MODEL
    if C.YOLO_MODEL == "yolo11n-pose":
        return None
    n_onnx = os.path.join(C.MODELS, "weights", "yolo11n-pose.onnx")
    if os.path.exists(n_onnx):
        print(f"[vision] {C.YOLO_MODEL} 模型文件缺失，回退 yolo11n-pose；"
              "按 README 下载 s 模型可获得更好检出")
        _EFFECTIVE_MODEL = "yolo11n-pose"
        return n_onnx
    return None


def _download_pt(pt):
    """从 Ultralytics 官方发布下载 pt 权重（s 约 20MB）。"""
    if os.environ.get("CLASSROOM_YOLO_DOWNLOAD", "1") != "1":
        return False
    import urllib.request
    url = ("https://github.com/ultralytics/assets/releases/download/"
           f"v8.3.0/{C.YOLO_MODEL}.pt")
    try:
        os.makedirs(os.path.dirname(pt), exist_ok=True)
        print(f"[vision] 下载 {C.YOLO_MODEL}.pt …")
        tmp = pt + ".part"
        req = urllib.request.Request(
            url, headers={"User-Agent": "classroom-observe"})
        with urllib.request.urlopen(req, timeout=180) as resp, \
                open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
        if os.path.getsize(tmp) < 1024 * 1024:
            os.remove(tmp)
            print(f"[vision] {C.YOLO_MODEL}.pt 下载不完整，已丢弃")
            return False
        os.replace(tmp, pt)
        return True
    except Exception as e:
        print(f"[vision] {C.YOLO_MODEL}.pt 下载失败: {e}")
        return False


def ensure_onnx():
    """pt → onnx 导出（torch 仅在此使用）。onnx 输入尺寸与配置不一致时
    自动重导出，不让改 CLASSROOM_YOLO_IMGSZ 的用户陷入手动删文件死胡同。
    默认 s 模型缺失时先尝试官方下载+导出，仍不可用则回退已有 n 模型。"""
    global _EFFECTIVE_MODEL
    onnx = C.yolo_onnx_path()
    if os.path.exists(onnx):
        try:
            import onnxruntime as ort
            shape = ort.InferenceSession(
                onnx, providers=["CPUExecutionProvider"]).get_inputs()[0].shape
            if len(shape) == 4 and isinstance(shape[2], int) and shape[2] != C.YOLO_IMGSZ:
                print(f"[vision] onnx 输入 {shape[2]} 与配置 imgsz={C.YOLO_IMGSZ} "
                      "不一致，重新导出")
                os.remove(onnx)
            else:
                _EFFECTIVE_MODEL = C.YOLO_MODEL
                return onnx
        except Exception:
            _EFFECTIVE_MODEL = C.YOLO_MODEL
            return onnx
    pt = C.yolo_pt_path()
    if not os.path.exists(pt):
        _download_pt(pt)
    if os.path.exists(pt):
        try:
            from ultralytics import YOLO
            exported = YOLO(pt).export(format="onnx", imgsz=C.YOLO_IMGSZ,
                                       opset=13, simplify=True)
            # 导出文件位置随 ultralytics 版本而异，以返回值准并归位
            if exported and os.path.isfile(str(exported)) \
                    and os.path.abspath(str(exported)) != os.path.abspath(onnx):
                os.replace(str(exported), onnx)
            if not os.path.isfile(onnx):
                raise FileNotFoundError(f"导出未生成 {onnx}")
            _EFFECTIVE_MODEL = C.YOLO_MODEL
            return onnx
        except Exception as e:
            print(f"[vision] {C.YOLO_MODEL} 导出 onnx 失败（{e}），"
                  "可 pip install ultralytics 后重试")
    fallback = _fallback_n()
    if fallback:
        return fallback
    raise FileNotFoundError(
        f"YOLO 模型缺失：{pt}\n请按 README 下载 {C.YOLO_MODEL}.pt 并导出 onnx，"
        f"或用 CLASSROOM_YOLO_MODEL 指向已有模型（如 yolo11n-pose）。")


_SESSION_CACHE = {}


def _session():
    """模块级缓存 session（连续分析多节不重载模型）；GPU provider
    创建失败逐级降级 CPU，不整节报错。"""
    key = (ensure_onnx(), C.YOLO_IMGSZ)
    if key in _SESSION_CACHE:
        return _SESSION_CACHE[key]
    from pipeline.cuda_setup import setup as _cuda_setup
    _cuda_setup()
    import onnxruntime as ort
    avail = ort.get_available_providers()
    prefer = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in avail]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    last_err = None
    for providers in ([[p, "CPUExecutionProvider"] for p in prefer]
                      + [["CPUExecutionProvider"]]):
        try:
            sess = ort.InferenceSession(key[0], sess_options=so, providers=providers)
            result = (sess, sess.get_providers()[0])
            _SESSION_CACHE[key] = result
            return result
        except Exception as e:
            last_err = e
            print(f"[vision] provider {providers} 初始化失败（{e}），降级")
    raise RuntimeError(f"YOLO 推理后端初始化失败: {last_err}")


def _letterbox(im, size):
    import cv2
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    im2 = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[y0:y0 + nh, x0:x0 + nw] = im2
    x = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(x[None]), x0, y0, r


def _nms(boxes, scores, iou_thr=0.55):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou < iou_thr]
    return keep


def _standing_candidate(k):
    """Return (standing candidate, legs observable); never infer from a hidden leg.

    At least one hip-knee-ankle chain must be confidently visible. A near-straight
    downward leg is a heuristic for standing, not evidence of a sit-to-stand action.
    """
    observable = False
    for hip_i, knee_i, ankle_i in ((11, 13, 15), (12, 14, 16)):
        hip, knee, ankle = k[hip_i], k[knee_i], k[ankle_i]
        if min(hip[2], knee[2], ankle[2]) <= .4:
            continue
        upper, lower = hip[:2] - knee[:2], ankle[:2] - knee[:2]
        lu, ll = float(np.linalg.norm(upper)), float(np.linalg.norm(lower))
        if min(lu, ll) < 8:
            continue
        observable = True
        cosine = float(np.dot(upper, lower) / (lu * ll))
        if knee[1] > hip[1] + 0.3 * lu and ankle[1] > knee[1] + 0.3 * ll and cosine < -0.85:
            return True, True
    return False, observable


def behavior_events(windows, dur, win=WIN, min_windows=2):
    """Merge adjacent positive sampled windows into reviewable candidate intervals.

    v3: 至少 min_windows 个连续正窗口才成为候选事件（过滤单窗口毛刺）。
    站立要求 ≥2 人同时站立：单人站立几乎总是讲台上的教师，
    学生起立回答问题表现为“教师+学生”，全班起立表现为多人。
    """
    events = []
    for kind, key, label, min_count in (("handup", "handup_raw", "疑似举手", 1),
                                        ("standing", "standing_raw", "疑似站立", 2)):
        current = None
        nwin = 0
        for w in windows:
            count = w.get(key, 0)
            start, end = w['t0'], min(dur, w['t0'] + win)
            if count >= min_count:
                if current is not None and abs(current['end'] - start) < 0.01:
                    current['end'] = end
                    current['peak'] = max(current['peak'], count)
                    nwin += 1
                    current['_nwin'] = nwin
                else:
                    current = {'kind': kind, 'label': label, 'start': start,
                               'end': end, 'peak': count, '_nwin': 1}
                    nwin = 1
                    events.append(current)
            else:
                current = None
                nwin = 0
    events = [e for e in events if e.pop('_nwin', min_windows) >= min_windows]
    return sorted(events, key=lambda e: (e['start'], e['kind']))


def _person_flags(k):
    """单人关键点 → (handup, write_pose, standing, legs_visible, hip_y, head_y, torso, top_y)。

    尺度归一化：以同人肩-髋垂直距离为尺度。阈值收紧（见模块注释）。
    top_y 为人体上沿（鼻/肩/腕/髋中可见的最小 y），用于讲台区判定，
    比单用鼻部更稳健（教师低头板书时鼻部可能低于学生）。
    """
    nose = k[0]
    l_w, r_w = k[9], k[10]
    l_e, r_e = k[7], k[8]
    l_sh, r_sh = k[5], k[6]
    hip = k[11] if k[11][2] > .3 else k[12]
    scale = abs(hip[1] - l_sh[1]) if (hip[2] > .3 and l_sh[2] > .3) else 50.0
    scale = max(scale, 20.0)
    # 举手：腕高于同侧肩 0.35 倍尺度，且（高于鼻 或 同侧肘也抬到肩线以上）
    margin = 0.35 * scale
    def _raised(w, sh, e):
        if not (w[2] > .4 and sh[2] > .4 and w[1] < sh[1] - margin):
            return False
        above_head = nose[2] > .3 and w[1] < nose[1]
        elbow_up = e[2] > .3 and e[1] < sh[1] + 0.1 * scale
        # 鼻/肘都不可见时无法佐证，退回腕部高度判据
        no_corroboration = nose[2] <= .3 and e[2] <= .3
        return above_head or elbow_up or no_corroboration
    raised = _raised(l_w, l_sh, l_e) or _raised(r_w, r_sh, r_e)
    # 伏案：低头 + 腕在桌面高度带。远景学生关键点噪声大，单一硬阈值
    # 会让 write_ratio 常年为 0（真实英语课实测）；改为两档证据：
    # 明显低头（0.22）+ 任一腕在桌面带，或轻微低头（0.12）+ 双腕都在桌面带。
    def _wrist_desk(w):
        return (w[2] > .3 and l_sh[2] > .3 and hip[2] > .3
                and l_sh[1] + 0.2 * scale < w[1] < hip[1])
    head_drop = (nose[1] - l_sh[1]) / scale if (nose[2] > .3 and l_sh[2] > .3) else -1
    desk_l, desk_r = _wrist_desk(l_w), _wrist_desk(r_w)
    write_pose = ((head_drop > 0.22 and (desk_l or desk_r))
                  or (head_drop > 0.12 and desk_l and desk_r))
    stand, visible = _standing_candidate(k)
    hip_y = float(hip[1]) if hip[2] > .3 else None
    head_y = float(nose[1]) if nose[2] > .3 else (float(min(l_sh[1], r_sh[1]))
                                                if min(l_sh[2], r_sh[2]) > .3 else None)
    torso = float(scale)
    # top_y 不含腕：举手学生腕部远高于头部，含腕会把举手学生划进讲台区、
    # 举手计数被自己吃掉
    vis_y = [float(k[i][1]) for i in (0, 5, 6, 11, 12) if k[i][2] > .3]
    top_y = min(vis_y) if vis_y else None
    return int(raised), int(write_pose), int(stand), int(visible), hip_y, head_y, torso, top_y


def _frame_stats(kpts, zone_y=None, box_h=None, img_h=None):
    """一帧关键点 (n,17,3) → 统计 dict。zone_y: 讲台区 y 边界（像素），None=不分区。

    学生行为（举手/伏案/站立）只统计 zone_y 以下的目标；讲台区目标只计人数。
    box_h: 每人检测框高度（像素）；超过半屏的近景大目标视为上台呈现者，
    其指屏幕/板书手势不计入学生举手。
    """
    n = kpts.shape[0]
    out = dict(n=n, n_student=0, n_teacher_zone=0, handup=0, write=0,
               standing=0, legs_visible=0, hips=[], heads=[], torsos=[])
    if n == 0:
        out["hip_med"] = None
        return out
    for pi, k in enumerate(kpts):
        raised, write_pose, stand, visible, hip_y, head_y, torso, top_y = _person_flags(k)
        # 用人体上沿（top_y）判定讲台区：站立教师躯干上沿在画面上部，
        # 若用髋部会把站立教师（髋在画面中部）误判为学生。
        cy = top_y if top_y is not None else (head_y if head_y is not None else hip_y)
        in_zone = zone_y is not None and cy is not None and cy < zone_y
        # 近景大目标（上台呈现者/教师特写）：手势不计学生行为
        if (box_h is not None and img_h and pi < len(box_h)
                and box_h[pi] > 0.5 * img_h):
            in_zone = True
        if in_zone:
            out["n_teacher_zone"] += 1
            continue
        out["n_student"] += 1
        out["handup"] += raised
        out["write"] += write_pose
        out["standing"] += stand
        out["legs_visible"] += visible
        if hip_y is not None:
            out["hips"].append(hip_y)
        if head_y is not None:
            # heads/torsos 成对 append：_estimate_zone 用同一人的头+躯干，
            # 错位会把 zone 估偏
            out["heads"].append(head_y)
            out["torsos"].append(torso)
    out["hip_med"] = float(np.median(out["hips"])) if out["hips"] else None
    return out


def _person_descriptor(k, zone_y, box_h=None, img_h=None):
    """单人关键点 → 追踪用描述子（中心/上沿/身高/站立/是否讲台区）。"""
    _raised, _write, stand, _vis, hip_y, head_y, _torso, top_y = _person_flags(k)
    visible = k[k[:, 2] > 0.3]
    if visible.shape[0] < 3:
        return None
    cx = float(np.median(visible[:, 0]))
    cy = float(np.median(visible[:, 1]))
    bottom = float(np.max(visible[:, 1]))
    top = top_y if top_y is not None else float(np.min(visible[:, 1]))
    in_zone = zone_y is not None and top < zone_y
    if box_h is not None and img_h and box_h > 0.5 * img_h:
        in_zone = True
    return {'cx': cx, 'cy': cy, 'top_y': top,
            'height': max(bottom - top, 1.0),
            'standing': int(stand), 'in_zone': bool(in_zone)}


def track_persons(per_frame_persons, fps, zone_y, img_h, dur, win=WIN):
    """跨帧人物追踪 → (每窗口讲台迁移特征, 疑似学生上台事件列表)。

    只认一种强信号：轨迹出生在学生区、持续存在，随后中心明显上移
    （或身高明显变大，即走向讲台/镜头）并进入讲台区停留。出生在
    讲台区的轨迹视为教师（巡视后返回讲台也不会误报学生上台）；
    前排学生站起来 top_y 擦过边界但中心没上移，不计数。
    1fps 下座位区身份互换不可避免，但不影响“有人从学生区走到
    讲台区”这一迁移事件本身。信号缺失时全零，活动打分保持中性。
    """
    n_win = max(1, int(np.ceil(dur / win)))
    win_feats = [{'podium_student': 0, 'podium_arrival': 0,
                  'podium_standing': 0} for _ in range(n_win)]
    events = []
    tracks = []
    next_id = 1
    frame_dt = 1.0 / max(fps, 1e-6)
    for fi, persons in enumerate(per_frame_persons):
        t = fi * frame_dt
        wi = min(int(t // win), n_win - 1)
        # 贪心匹配：距离（按画面高归一）+ 身高比变化
        pairs = []
        for ti, tr in enumerate(tracks):
            if t - tr['last_t'] > 3.5:
                continue
            for pi, p in enumerate(persons):
                dist = float(np.hypot(p['cx'] - tr['cx'],
                                      p['cy'] - tr['cy'])) / max(img_h, 1)
                if dist > 0.22:
                    continue
                size_cost = abs(np.log(max(p['height'], 1.0)
                                       / max(tr['height'], 1.0)))
                pairs.append((dist + 0.3 * size_cost, ti, pi))
        pairs.sort()
        matched_t, matched_p = set(), set()
        assignments = []
        for _cost, ti, pi in pairs:
            if ti in matched_t or pi in matched_p:
                continue
            matched_t.add(ti)
            matched_p.add(pi)
            assignments.append((ti, pi))
        for ti, pi in assignments:
            tr, p = tracks[ti], persons[pi]
            tr.update(cx=p['cx'], cy=p['cy'], height=p['height'],
                      last_t=t, standing=p['standing'])
            if not p['in_zone']:
                tr['zone_consec'] = 0
                tr['student_frames'] += 1
                if not tr['podium']:
                    # 起源位置只在上台前累计，避免回座后污染下一次判定
                    tr['origin_cy_sum'] += p['cy']
                    tr['origin_h_sum'] += p['height']
                    tr['origin_n'] += 1
                elif tr.get('return_since') is None:
                    tr['return_since'] = t
                elif t - tr['return_since'] >= frame_dt:
                    # 回到学生区并停留 → 上台事件结束
                    if tr.get('event') is not None:
                        tr['event']['end'] = round(tr['return_since'], 1)
                    tr['podium'] = False
                    tr['event'] = None
                    tr['return_since'] = None
                    tr['student_frames'] = 1
                    # 回座后起源位置重新累计（可能换了座位）
                    tr['origin_cy_sum'] = p['cy']
                    tr['origin_h_sum'] = p['height']
                    tr['origin_n'] = 1
            else:
                tr['return_since'] = None
                tr['zone_consec'] += 1
                if tr['podium']:
                    if tr.get('event') is not None:
                        tr['event']['end'] = round(t + frame_dt, 1)
                elif (not tr['teacher_like'] and tr['student_frames'] >= 3
                      and tr['origin_n'] >= 3):
                    origin_cy = tr['origin_cy_sum'] / tr['origin_n']
                    origin_h = tr['origin_h_sum'] / tr['origin_n']
                    moved_up = (origin_cy - p['cy'] > 0.08 * img_h
                                or p['height'] > 1.3 * origin_h)
                    if tr['zone_consec'] >= 2 and moved_up:
                        tr['podium'] = True
                        ev = {'kind': 'podium', 'label': '疑似学生上台',
                              'start': round(t - frame_dt, 1),
                              'end': round(t + frame_dt, 1), 'peak': 1}
                        tr['event'] = ev
                        events.append(ev)
                        win_feats[wi]['podium_arrival'] = 1
            if tr['podium'] and p['in_zone']:
                win_feats[wi]['podium_student'] = 1
                if p['standing']:
                    win_feats[wi]['podium_standing'] = 1
        for pi, p in enumerate(persons):
            if pi in matched_p:
                continue
            tracks.append({
                'id': next_id, 'cx': p['cx'], 'cy': p['cy'],
                'height': p['height'], 'last_t': t,
                'standing': p['standing'],
                'teacher_like': bool(p['in_zone']),
                'student_frames': 0 if p['in_zone'] else 1,
                'zone_consec': 1 if p['in_zone'] else 0,
                'origin_cy_sum': 0.0 if p['in_zone'] else p['cy'],
                'origin_h_sum': 0.0 if p['in_zone'] else p['height'],
                'origin_n': 0 if p['in_zone'] else 1,
                'podium': False, 'event': None, 'return_since': None})
            next_id += 1
        # 长期丢失的轨迹清理（上台事件以最后出现时刻收尾）
        alive = []
        for tr in tracks:
            if t - tr['last_t'] > 5.0:
                if tr.get('event') is not None and tr['podium']:
                    tr['event']['end'] = round(tr['last_t'] + frame_dt, 1)
                continue
            alive.append(tr)
        tracks = alive
    events = [e for e in events if e['end'] - e['start'] >= 2.0]
    return win_feats, sorted(events, key=lambda e: e['start'])


def _median3(vals):
    """3 点中值平滑（None 透传）。"""
    out = []
    for i, v in enumerate(vals):
        if v is None:
            out.append(None)
            continue
        neigh = [vals[j] for j in (i - 1, i, i + 1) if 0 <= j < len(vals) and vals[j] is not None]
        out.append(float(np.median(neigh)) if neigh else v)
    return out


def _estimate_zone(frame_stats, img_h):
    """自动估计讲台区 y 边界：帧上部持续存在的最大目标（教师近景）。

    取每帧“头部 y 最小(最靠上)且躯干尺度最大”的目标头部位置，
    全片取中位数；若该位置在画面上部 40% 且其躯干显著大于学生中位，
    边界取 (教师髋部 y + 学生头部上沿) / 2 的稳健近似。失败用兜底比例。
    """
    cand = []
    for st in frame_stats:
        if not st["heads"] or not st["torsos"]:
            continue
        # 最靠上的人
        i = int(np.argmin(st["heads"]))
        cand.append((st["heads"][i], st["torsos"][i]))
    if len(cand) < 10:
        return _ZONE_FALLBACK * img_h, False
    heads = np.array([c[0] for c in cand])
    torsos = np.array([c[1] for c in cand])
    top_head = float(np.median(heads))
    top_torso = float(np.median(torsos))
    all_torsos = [t for st in frame_stats for t in st["torsos"]]
    med_torso = float(np.median(all_torsos)) if all_torsos else top_torso
    # 教师近景特征：头部位于上 40% 且躯干尺度 ≥ 学生中位 1.3 倍
    if top_head < 0.40 * img_h and top_torso >= 1.3 * med_torso:
        # 边界放在教师头部下方约 2.5 个躯干尺度处（教师髋部以下留学生区）
        zone = min(top_head + 2.5 * top_torso, 0.45 * img_h)
        return float(max(zone, 0.15 * img_h)), True
    return _ZONE_FALLBACK * img_h, False


def analyze(frames_dir, dur, out_json, conf=None, progress=None):
    """抽帧目录 → per-2s 窗口统计 JSON（两遍：先全帧检测定讲台区，再分区统计）。"""
    import cv2
    conf = C.YOLO_CONF if conf is None else conf
    size = C.YOLO_IMGSZ
    t0 = time.time()
    sess, ep = _session()
    model_input = sess.get_inputs()[0]
    inp_name = model_input.name
    shape = model_input.shape
    if len(shape) != 4:
        raise ValueError(f"YOLO 模型输入必须为 NCHW，实际 {shape}")
    for axis in (2, 3):
        if isinstance(shape[axis], int) and shape[axis] != size:
            raise ValueError(f"YOLO ONNX 输入尺寸 {shape[2:]} 与 CLASSROOM_YOLO_IMGSZ={size} 不一致；请调整配置或重新导出模型")
    frames = sorted(
        os.path.join(frames_dir, f)
        for f in os.listdir(frames_dir) if f.endswith(".jpg"))
    if not frames:
        raise FileNotFoundError(f"抽帧目录为空: {frames_dir}")
    n_win = int(np.ceil(dur / WIN))
    fps_actual = max(len(frames) / max(dur, 1e-6), 1e-6)

    # ---- 第 1 遍：逐帧推理，缓存关键点（内存中 17*3*float32*人数，45min 课约几十 MB）----
    per_frame = []
    img_h = None
    for i, fp in enumerate(frames):
        img = cv2.imread(fp, cv2.IMREAD_COLOR)
        if img is None:
            per_frame.append(None)
            continue
        if img_h is None:
            img_h = img.shape[0]
        blob, x0, y0, r = _letterbox(img, size)
        out = sess.run(None, {inp_name: blob})[0]
        if progress and i % 10 == 0:
            progress(0.7 * i / max(len(frames), 1))
        pred = out[0]
        scores = pred[4]
        sel_raw = np.where(scores > conf)[0]
        if sel_raw.size:
            cx, cy, bw, bh = pred[0], pred[1], pred[2], pred[3]
            x1 = cx[sel_raw] - bw[sel_raw] / 2
            y1 = cy[sel_raw] - bh[sel_raw] / 2
            x2 = cx[sel_raw] + bw[sel_raw] / 2
            y2 = cy[sel_raw] + bh[sel_raw] / 2
            keep = _nms(np.stack([x1, y1, x2, y2], 1), scores[sel_raw], 0.55)
            sel = sel_raw[np.array(keep, dtype=int)]
        else:
            sel = sel_raw
        if sel.size:
            kp = pred[5:].reshape(17, 3, -1)[:, :, sel]
            kpts = np.empty((len(sel), 17, 3), dtype=np.float32)
            kpts[:, :, 0] = (kp[:, 0, :].T - x0) / r
            kpts[:, :, 1] = (kp[:, 1, :].T - y0) / r
            kpts[:, :, 2] = kp[:, 2, :].T
            box_h = bh[sel] / r
        else:
            kpts = np.zeros((0, 17, 3), np.float32)
            box_h = np.zeros(0, np.float32)
        per_frame.append((kpts, box_h))
    img_h = img_h or size

    # ---- 讲台区：显式配置优先，否则自动估计 ----
    if C.TEACHER_ZONE_Y >= 0:
        zone_y = C.TEACHER_ZONE_Y * img_h
        zone_auto = False
    else:
        probe = [_frame_stats(k) for k, _ in per_frame[::3] if k is not None]
        zone_y, zone_auto = _estimate_zone(probe, img_h)
    print(f"[vision] 讲台区边界 y={zone_y:.0f}/{img_h} "
          f"({'自动估计' if zone_auto else ('配置' if C.TEACHER_ZONE_Y >= 0 else '兜底比例')})")

    # ---- 人物追踪：学生区 → 讲台区迁移（疑似上台分享的画面证据）----
    per_frame_persons = []
    for item in per_frame:
        if item is None:
            per_frame_persons.append([])
            continue
        kpts, box_h = item
        persons = []
        for pi in range(kpts.shape[0]):
            bh = float(box_h[pi]) if pi < len(box_h) else None
            desc = _person_descriptor(kpts[pi], zone_y, box_h=bh, img_h=img_h)
            if desc is not None:
                persons.append(desc)
        per_frame_persons.append(persons)
    podium_feats, podium_events = track_persons(
        per_frame_persons, fps_actual, zone_y, img_h, dur)
    if podium_events:
        print(f"[vision] 疑似学生上台事件 {len(podium_events)} 段: "
              f"{[(e['start'], e['end']) for e in podium_events]}")

    # ---- 第 2 遍：分区统计 → 窗口聚合 ----
    agg = [{"n": [], "n_student": [], "n_tz": [], "hand": [], "write": [],
            "hip": [], "standing": [], "legs_visible": []} for _ in range(n_win)]
    for i, item in enumerate(per_frame):
        if item is None:
            continue
        kpts, box_h = item
        st = _frame_stats(kpts, zone_y, box_h=box_h, img_h=img_h)
        wi = min(int((i / fps_actual) // WIN), n_win - 1)
        a = agg[wi]
        a["n"].append(st["n"])
        a["n_student"].append(st["n_student"])
        a["n_tz"].append(st["n_teacher_zone"])
        a["hand"].append(st["handup"])
        a["write"].append(st["write"])
        a["standing"].append(st["standing"])
        a["legs_visible"].append(st["legs_visible"])
        if st["hip_med"] is not None:
            a["hip"].append(st["hip_med"])
    # 场景切换：每窗口取首帧 HSV 直方图，与上一窗口比较
    cuts = [1.0] * n_win
    prev = None
    step = max(1, int(round(fps_actual * WIN)))
    for wi in range(n_win):
        fi = min(wi * step, len(frames) - 1)
        img = cv2.imread(frames[fi], cv2.IMREAD_COLOR)
        if img is None:
            continue
        hist = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2HSV)], [0, 1],
                            None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev is not None:
            cuts[wi] = float(cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL))
        prev = hist
    all_hips = [hh for a in agg for hh in a["hip"]]
    hip_base = float(np.median(all_hips)) if all_hips else None

    def _persistent(vals, frac=0.6):
        """窗口内 ≥frac 采样帧出现才算数（去单帧毛刺）；返回持续值的众数近似（中位数）。"""
        if not vals:
            return 0
        pos = [v for v in vals if v > 0]
        if len(pos) < max(1, int(np.ceil(frac * len(vals)))):
            return 0
        # 对全部帧取中位数：[0,5] 不应报 5 人
        return int(np.median(vals))

    raw_n = [int(np.median(a["n"])) if a["n"] else 0 for a in agg]
    raw_ns = [int(np.median(a["n_student"])) if a["n_student"] else 0 for a in agg]
    raw_hand = [_persistent(a["hand"]) for a in agg]
    raw_write = [_persistent(a["write"], 0.5) for a in agg]
    raw_stand = [_persistent(a["standing"], 0.5) for a in agg]
    sm_n = _median3([float(v) for v in raw_n])
    sm_ns = _median3([float(v) for v in raw_ns])
    sm_hand = _median3([float(v) for v in raw_hand])
    sm_write = _median3([float(v) for v in raw_write])
    sm_stand = _median3([float(v) for v in raw_stand])
    windows = []
    for wi, a in enumerate(agg):
        hip_med = float(np.median(a["hip"])) if a["hip"] else None
        n_sm = int(round(sm_n[wi])) if sm_n[wi] is not None else raw_n[wi]
        ns_sm = int(round(sm_ns[wi])) if sm_ns[wi] is not None else raw_ns[wi]
        hand_sm = int(round(sm_hand[wi])) if sm_hand[wi] is not None else raw_hand[wi]
        write_sm = int(round(sm_write[wi])) if sm_write[wi] is not None else raw_write[wi]
        stand_sm = int(round(sm_stand[wi])) if sm_stand[wi] is not None else raw_stand[wi]
        windows.append({
            "t0": round(wi * WIN, 1),
            "n": n_sm,
            "n_student": ns_sm,
            "n_teacher_zone": int(np.median(a["n_tz"])) if a["n_tz"] else 0,
            "handup": hand_sm,
            "handup_raw": raw_hand[wi],
            "standing": stand_sm,
            "standing_raw": raw_stand[wi],
            "legs_visible": max(a["legs_visible"], default=0),
            "sampled_frames": len(a["n"]),
            "write": write_sm,
            # 比例分母用学生区人数（讲台区教师不算全班）
            "handup_ratio": round(min(hand_sm / ns_sm, 1.0), 3) if ns_sm else 0.0,
            "write_ratio": round(min(write_sm / ns_sm, 1.0), 3) if ns_sm else 0.0,
            "hip_med": hip_med,
            "hip_shift": round(100 * (hip_med - hip_base) / hip_base, 1)
                         if (hip_med is not None and hip_base) else None,
            "cut": round(cuts[wi], 3),
            "podium_student": podium_feats[wi]["podium_student"],
            "podium_arrival": podium_feats[wi]["podium_arrival"],
            "podium_standing": podium_feats[wi]["podium_standing"],
        })
    all_events = behavior_events(windows, dur,
                                 min_windows=min(3, max(1, n_win)))
    all_events = sorted(all_events + podium_events,
                        key=lambda e: (e['start'], e['kind']))
    data = {"dur": dur, "win": WIN, "windows": windows, "ep": ep,
            "model": effective_model(), "imgsz": size, "conf": conf,
            "teacher_zone_y": round(zone_y / img_h, 3), "zone_auto": zone_auto,
            "podium_events": podium_events,
            "behavior_events": all_events}
    from pipeline.io_utils import atomic_write_json
    atomic_write_json(out_json, data)
    print(f"[vision] {len(frames)} 帧 → {n_win} 窗口, 后端 {ep}, "
          f"候选事件 {len(data['behavior_events'])}, 耗时 {time.time() - t0:.1f}s")
    return data