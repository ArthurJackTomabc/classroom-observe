# -*- coding: utf-8 -*-
"""画面识别：YOLO11n-pose 逐秒推理 + 姿态规则 → 每 2s 画面指标。

推理：onnxruntime（优先 DML/CUDA EP，缺依赖自动回退 CPU），
预处理 letterbox 960，输出 [1, 5+3*17, 8400]，conf 过滤 + NMS 后映射回原图。

姿态规则（COCO17：0鼻 5/6肩 9/10腕 11/12髋）：
- 举手：腕高于同侧肩（任一侧）
- 人群髋部中位 y：起立/走动的群体信号（画面坐标上移）
- 书写姿态：腕位于肩线与髋线之间（伏案弱信号）
- 场景切换：相邻窗口帧 HSV 直方图相关度（PPT/板书切换）
"""
import json
import os
import time

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ONNX = os.path.join(_ROOT, "models", "weights", "yolo11n-pose.onnx")
PT = os.path.join(_ROOT, "models", "weights", "yolo11n-pose.pt")
WIN = 2.0      # 统计窗口（秒）
INPUT = 960    # 模型输入边长


def ensure_onnx():
    """pt → onnx 一次性导出（torch 仅在此使用）。"""
    if os.path.exists(ONNX):
        return ONNX
    from ultralytics import YOLO
    YOLO(PT).export(format="onnx", imgsz=960, opset=13, simplify=True)
    return ONNX


def _session():
    """创建 onnxruntime 会话，DML/CUDA 优先，CPU 兜底。"""
    from pipeline.cuda_setup import setup as _cuda_setup
    _cuda_setup()
    import onnxruntime as ort
    avail = ort.get_available_providers()
    prefer = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in avail]
    providers = (prefer + ["CPUExecutionProvider"])[:2] if prefer else ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(ONNX, sess_options=so, providers=providers)
    return sess, sess.get_providers()[0]


def _letterbox(im, size=960):
    """BGR 帧 → 960 letterbox blob，返回 (blob, pad_x, pad_y, ratio)。"""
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
    """boxes (n,4) xyxy → 保留索引列表。"""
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


def _frame_stats(kpts):
    """一帧关键点 (n,17,3) → (n_person, handup, write_pose, hip_median)。"""
    n = kpts.shape[0]
    if n == 0:
        return 0, 0, 0, None
    handup = 0
    write_pose = 0
    hips = []
    for k in kpts:
        l_w, r_w = k[9], k[10]               # 左/右腕
        l_sh, r_sh, hip = k[5], k[6], k[11]  # 左/右肩、髋
        raised = ((l_w[2] > .3 and l_sh[2] > .3 and l_w[1] < l_sh[1]) or
                  (r_w[2] > .3 and r_sh[2] > .3 and r_w[1] < r_sh[1]))
        if raised:
            handup += 1
        if l_w[2] > .3 and l_sh[2] > .3 and hip[2] > .3 and l_sh[1] < l_w[1] < hip[1]:
            write_pose += 1
        if hip[2] > .3:
            hips.append(hip[1])
    hip_med = float(np.median(hips)) if hips else None
    return n, handup, write_pose, hip_med


def analyze(frames_dir, dur, out_json, conf=0.30, progress=None):
    """抽帧目录 → per-2s 窗口统计 JSON。"""
    import cv2
    t0 = time.time()
    ensure_onnx()
    sess, ep = _session()
    inp_name = sess.get_inputs()[0].name
    frames = sorted(
        os.path.join(frames_dir, f)
        for f in os.listdir(frames_dir) if f.endswith(".jpg"))
    n_win = int(np.ceil(dur / WIN))
    agg = [{"n": [], "hand": [], "write": [], "hip": []} for _ in range(n_win)]
    for i, fp in enumerate(frames):
        img = cv2.imread(fp, cv2.IMREAD_COLOR)
        if img is None:
            continue
        blob, x0, y0, r = _letterbox(img, INPUT)
        out = sess.run(None, {inp_name: blob})[0]     # (1, 56, 8400)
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
            kp = pred[5:].reshape(17, 3, -1)[:, :, sel]           # (17,3,n)：轴1=x/y/conf
            kpts = np.empty((len(sel), 17, 3), dtype=np.float32)
            kpts[:, :, 0] = (kp[:, 0, :].T - x0) / r              # x
            kpts[:, :, 1] = (kp[:, 1, :].T - y0) / r              # y
            kpts[:, :, 2] = kp[:, 2, :].T                         # 置信度
        else:
            kpts = np.zeros((0, 17, 3), np.float32)
        n, hand, write, hip = _frame_stats(kpts)
        wi = min(int(i // WIN), n_win - 1)  # 1fps：帧序号即秒
        a = agg[wi]
        a["n"].append(n)
        a["hand"].append(hand)
        a["write"].append(write)
        if hip is not None:
            a["hip"].append(hip)
    # 场景切换：每窗口取一帧做 HSV 直方图相关度
    cuts = [1.0]
    prev = None
    step = max(1, int(WIN))
    for i in range(0, len(frames), step):
        img = cv2.imread(frames[i], cv2.IMREAD_COLOR)
        if img is None:
            continue
        hist = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2HSV)], [0, 1],
                            None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev is not None:
            cuts.append(float(cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL)))
        prev = hist
    all_hips = [hh for a in agg for hh in a["hip"]]
    hip_base = float(np.median(all_hips)) if all_hips else None
    windows = []
    for wi, a in enumerate(agg):
        hip_med = float(np.median(a["hip"])) if a["hip"] else None
        windows.append({
            "t0": round(wi * WIN, 1),
            "n": int(np.median(a["n"])) if a["n"] else 0,
            "handup": int(max(a["hand"], default=0)),
            "write": int(max(a["write"], default=0)),
            "hip_med": hip_med,
            "hip_shift": round(100 * (hip_med - hip_base) / hip_base, 1)
                         if (hip_med is not None and hip_base) else None,
            "cut": round(cuts[wi], 3) if wi < len(cuts) else 1.0,
        })
    data = {"dur": dur, "win": WIN, "windows": windows, "ep": ep}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"[vision] {len(frames)} 帧 → {n_win} 窗口, 后端 {ep}, 耗时 {time.time() - t0:.1f}s")
    return data
