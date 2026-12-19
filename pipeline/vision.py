# -*- coding: utf-8 -*-
"""画面识别：YOLO11-pose 逐秒推理 + 姿态规则 → 每 2s 画面指标。

v2 改进（相对 v1）：
- 输入边长/置信度/模型（n/s）走 pipeline.config（远景课堂建议 s + 1280）。
- 姿态规则加尺度归一化（肩-髋距离为尺度）+ 低头信号，减少远景误检。
- 帧→窗口按实际抽帧率对齐（不再假设帧序号==秒），窗口间 3 点中值平滑。
- 输出新增 handup_ratio / write_ratio（相对人数），供 fuse 用比例而非绝对人数
  （班级人数/机位变化时绝对阈值必失效）。

推理：onnxruntime（DML/CUDA 优先，CPU 兜底），输出 [1, 56, 8400]。
姿态规则（COCO17：0鼻 5/6肩 9/10腕 11/12髋）：
- 举手：腕高于同侧肩（留 15% 肩髋距边距）
- 书写/伏案：腕在肩髋之间且鼻低于肩线（低头）
- 人群髋部中位 y：起立/走动的群体信号
- 场景切换：相邻窗口 HSV 直方图相关度
"""
import json
import os
import time

import numpy as np

from pipeline import config as C

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WIN = 2.0


def ensure_onnx():
    """pt → onnx 一次性导出（torch 仅在此使用）。"""
    onnx = C.yolo_onnx_path()
    if os.path.exists(onnx):
        return onnx
    pt = C.yolo_pt_path()
    if not os.path.exists(pt):
        raise FileNotFoundError(
            f"YOLO 模型缺失：{pt}\n请按 README 下载 {C.YOLO_MODEL}.pt 后重试，"
            f"或用 CLASSROOM_YOLO_MODEL 指向已有模型。")
    from ultralytics import YOLO
    YOLO(pt).export(format="onnx", imgsz=C.YOLO_IMGSZ, opset=13, simplify=True)
    return onnx


def _session():
    from pipeline.cuda_setup import setup as _cuda_setup
    _cuda_setup()
    import onnxruntime as ort
    avail = ort.get_available_providers()
    prefer = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in avail]
    providers = (prefer + ["CPUExecutionProvider"])[:2] if prefer else ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(ensure_onnx(), sess_options=so, providers=providers)
    return sess, sess.get_providers()[0]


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


def behavior_events(windows, dur, win=WIN):
    """Merge adjacent positive sampled windows into reviewable candidate intervals."""
    events = []
    for kind, key, label in (("handup", "handup_raw", "疑似举手"),
                              ("standing", "standing", "疑似站立")):
        current = None
        for w in windows:
            count = w.get(key, 0)
            start, end = w['t0'], min(dur, w['t0'] + win)
            if count > 0:
                if current is not None and abs(current['end'] - start) < 0.01:
                    current['end'] = end
                    current['peak'] = max(current['peak'], count)
                else:
                    current = {'kind': kind, 'label': label, 'start': start,
                               'end': end, 'peak': count}
                    events.append(current)
            else:
                current = None
    return sorted(events, key=lambda e: (e['start'], e['kind']))


def _frame_stats(kpts):
    """一帧关键点 (n,17,3) → (人数, 举手, 伏案, 髋中位, 站立候选, 腿部可观察人数)。

    尺度归一化：以同人肩-髋垂直距离为尺度，远近/机位变化不敏感。
    """
    n = kpts.shape[0]
    if n == 0:
        return 0, 0, 0, None, 0, 0
    handup = 0
    write_pose = 0
    hips = []
    standing = observable = 0
    for k in kpts:
        stand, visible = _standing_candidate(k)
        standing += int(stand)
        observable += int(visible)
        nose = k[0]
        l_w, r_w = k[9], k[10]
        l_sh, r_sh, hip = k[5], k[6], k[11]
        # 尺度：肩-髋距离（缺失时用固定 50px 兜底）
        scale = abs(hip[1] - l_sh[1]) if (hip[2] > .3 and l_sh[2] > .3) else 50.0
        scale = max(scale, 20.0)
        margin = 0.15 * scale
        raised = ((l_w[2] > .3 and l_sh[2] > .3 and l_w[1] < l_sh[1] - margin) or
                  (r_w[2] > .3 and r_sh[2] > .3 and r_w[1] < r_sh[1] - margin))
        if raised:
            handup += 1
        # 伏案：腕在肩髋之间 + 低头（鼻低于肩线）
        head_down = nose[2] > .3 and l_sh[2] > .3 and nose[1] > l_sh[1] + 0.05 * scale
        wrist_mid = (l_w[2] > .3 and l_sh[2] > .3 and hip[2] > .3
                     and l_sh[1] < l_w[1] < hip[1])
        if wrist_mid and head_down:
            write_pose += 1
        if hip[2] > .3:
            hips.append(hip[1])
    hip_med = float(np.median(hips)) if hips else None
    return n, handup, write_pose, hip_med, standing, observable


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


def analyze(frames_dir, dur, out_json, conf=None, progress=None):
    """抽帧目录 → per-2s 窗口统计 JSON。"""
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
    # 实际抽帧率（帧数/时长），用于帧→窗口对齐（兼容非整数 fps）
    fps_actual = max(len(frames) / max(dur, 1e-6), 1e-6)
    agg = [{"n": [], "hand": [], "write": [], "hip": [], "standing": [], "legs_visible": []} for _ in range(n_win)]
    for i, fp in enumerate(frames):
        img = cv2.imread(fp, cv2.IMREAD_COLOR)
        if img is None:
            continue
        blob, x0, y0, r = _letterbox(img, size)
        out = sess.run(None, {inp_name: blob})[0]
        if progress and i % 10 == 0:
            progress(i / max(len(frames), 1))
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
        else:
            kpts = np.zeros((0, 17, 3), np.float32)
        n, hand, write, hip, standing, legs_visible = _frame_stats(kpts)
        wi = min(int((i / fps_actual) // WIN), n_win - 1)
        a = agg[wi]
        a["n"].append(n)
        a["hand"].append(hand)
        a["write"].append(write)
        a["standing"].append(standing)
        a["legs_visible"].append(legs_visible)
        if hip is not None:
            a["hip"].append(hip)
    # 场景切换：每窗口取首帧 HSV 直方图，与上一窗口比较（与窗口严格对齐）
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
    raw_n = [int(np.median(a["n"])) if a["n"] else 0 for a in agg]
    raw_hand = [int(max(a["hand"], default=0)) for a in agg]
    raw_write = [int(max(a["write"], default=0)) for a in agg]
    sm_n = _median3([float(v) for v in raw_n])
    sm_hand = _median3([float(v) for v in raw_hand])
    sm_write = _median3([float(v) for v in raw_write])
    windows = []
    for wi, a in enumerate(agg):
        hip_med = float(np.median(a["hip"])) if a["hip"] else None
        n_sm = int(round(sm_n[wi])) if sm_n[wi] is not None else raw_n[wi]
        hand_sm = int(round(sm_hand[wi])) if sm_hand[wi] is not None else raw_hand[wi]
        write_sm = int(round(sm_write[wi])) if sm_write[wi] is not None else raw_write[wi]
        windows.append({
            "t0": round(wi * WIN, 1),
            "n": n_sm,
            "handup": hand_sm,
            # Raw peak retains brief candidates; smoothed activity features stay separate.
            "handup_raw": raw_hand[wi],
            "standing": max(a["standing"], default=0),
            "legs_visible": max(a["legs_visible"], default=0),
            "sampled_frames": len(a["n"]),
            "write": write_sm,
            "handup_ratio": round(min(hand_sm / n_sm, 1.0), 3) if n_sm else 0.0,
            "write_ratio": round(min(write_sm / n_sm, 1.0), 3) if n_sm else 0.0,
            "hip_med": hip_med,
            "hip_shift": round(100 * (hip_med - hip_base) / hip_base, 1)
                         if (hip_med is not None and hip_base) else None,
            "cut": round(cuts[wi], 3),
        })
    data = {"dur": dur, "win": WIN, "windows": windows, "ep": ep,
            "model": C.YOLO_MODEL, "imgsz": size, "conf": conf,
            "behavior_events": behavior_events(windows, dur)}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"[vision] {len(frames)} 帧 → {n_win} 窗口, 后端 {ep}, 耗时 {time.time() - t0:.1f}s")
    return data
