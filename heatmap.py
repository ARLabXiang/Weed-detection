#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import cv2
import torch

from captum.attr import Occlusion
from ultralytics import YOLO


WEIGHTS = "/home/ychen289/yuxi/weed/YOLOv12/runs/train-pose/second/corn/backbone_add/corn_YOLO_seed_4/weights/best.pt"
IMG_PATH = "/home/ychen289/yuxi/weed/YOLOv12/data_not/images_corn/val/BayerRG16__497.92__3.0__2023-06-22T11_35_27.018-07_00_r1_c1.jpg"
OUTDIR = "/home/ychen289/yuxi/weed/YOLOv12/data_not/occlusion_heatmap_1.26/yolo"

IMGSZ = 1024
PATCH = 64
STRIDE = 32
BASELINE = 0.0
DEVICE = "cuda"

USE_SIGMOID_OBJ = True
USE_SIGMOID_KPTCONF = False

ALPHA = 0.45

#  NMS
TOPK_DET = 8              #  top8
PRED_CONF = 0.01         
PRED_IOU = 0.7            # NMS iou 阈值

MATCH_RADIUS = 80.0       
AVOID_DUPLICATE_IDX = True

# ✅ 最终只输出一张合成图
MERGE_MODE = "max"        # "max" 或 "sum"
DRAW_TEXT = True
# =========================================================


def letterbox_with_info(im, new_shape=(640, 640), color=(114, 114, 114)):

    shape = im.shape[:2]  # (h, w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w, h)

    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    img_lb = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img_lb, r, left, top


def preprocess_bgr_to_tensor(img_bgr, img_size=640, device="cuda"):
    img_lb, r, left, top = letterbox_with_info(img_bgr, new_shape=(img_size, img_size))
    img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
    x = img_rgb.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))  # CHW
    x = np.ascontiguousarray(x)
    x = torch.from_numpy(x).unsqueeze(0).to(device)  # (1,3,H,W)
    return x, img_lb, r, left, top


def map_xy_orig_to_letterbox(x, y, r, left, top):

    x_lb = x * r + left
    y_lb = y * r + top
    return float(x_lb), float(y_lb)


def normalize_0_1(x, eps=1e-8):
    x = x - x.min()
    x = x / (x.max() + eps)
    return x


def overlay_heatmap_on_image(img_bgr, heat01, alpha=0.45):
    heat = (heat01 * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    out = cv2.addWeighted(img_bgr, 1 - alpha, heat_color, alpha, 0)
    return out


def unwrap_pred(out):
    if isinstance(out, (list, tuple)):
        out = out[0]
    if not torch.is_tensor(out):
        raise TypeError(f"Model output is not a tensor: {type(out)}")
    if out.ndim != 3:
        raise RuntimeError(f"Expected 3D tensor, got shape={tuple(out.shape)}")

    # (B,C,N) or (B,N,C)
    if out.shape[1] <= 256 and out.shape[2] > out.shape[1]:
        return out
    else:
        return out.transpose(1, 2).contiguous()


def infer_layout(yolo_model, pred_bcn):
    C = pred_bcn.shape[1]
    head = yolo_model.model.model[-1]
    nc = getattr(head, "nc", getattr(yolo_model.model, "nc", 1))

    kpt_shape = getattr(head, "kpt_shape", None)
    if kpt_shape is None:
        nkpt = getattr(head, "nkpt", 1)
    else:
        nkpt = int(kpt_shape[0])

    kpt_dims_per = 3  # (x,y,conf)
    cand_with_cls = 5 + int(nc) + nkpt * kpt_dims_per
    cand_no_cls = 5 + nkpt * kpt_dims_per

    if C == cand_with_cls:
        kpt_start = 5 + int(nc)
    elif C == cand_no_cls:
        kpt_start = 5
    else:
        raise RuntimeError(f"Cannot infer layout: C={C}, cand_with_cls={cand_with_cls}, cand_no_cls={cand_no_cls}")

    return {"obj": 4, "kpt_start": kpt_start, "nkpt": nkpt, "kpt_dims_per": kpt_dims_per}


def compute_kpt_conf_score(pred_bcn, layout, use_sigmoid_obj=True, use_sigmoid_kptconf=False):
    obj = pred_bcn[:, layout["obj"], :]
    if use_sigmoid_obj:
        obj = obj.sigmoid()

    ks = layout["kpt_start"]
    kpt_conf = pred_bcn[:, ks + 2, :]  # nkpt=1 => conf channel
    if use_sigmoid_kptconf:
        kpt_conf = kpt_conf.sigmoid()

    return obj * kpt_conf  # (B,N)


class TargetedKptConfScore(torch.nn.Module):

    def __init__(self, det_model, best_idx, layout,
                 use_sigmoid_obj=True, use_sigmoid_kptconf=False):
        super().__init__()
        self.det_model = det_model
        self.best_idx = int(best_idx)
        self.layout = layout
        self.use_sigmoid_obj = use_sigmoid_obj
        self.use_sigmoid_kptconf = use_sigmoid_kptconf

    @torch.no_grad()
    def forward(self, x):
        out = self.det_model(x)
        pred = unwrap_pred(out)  # (B,C,N)
        score = compute_kpt_conf_score(
            pred, self.layout,
            use_sigmoid_obj=self.use_sigmoid_obj,
            use_sigmoid_kptconf=self.use_sigmoid_kptconf
        )  # (B,N)
        return score[:, self.best_idx]  # (B,)


def put_label(im, text, org=(12, 32)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.9
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    cv2.rectangle(im, (x - 6, y - th - 8), (x + tw + 6, y + 6), (0, 0, 0), -1)
    cv2.putText(im, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return im


def match_idx_for_point(pred, layout, score, x_ref, y_ref, radius=80.0, used_mask=None):

    ks = layout["kpt_start"]
    kx = pred[0, ks + 0, :]  # (N,)
    ky = pred[0, ks + 1, :]  # (N,)

    dx = kx - float(x_ref)
    dy = ky - float(y_ref)
    dist2 = dx * dx + dy * dy
    r2 = float(radius) ** 2

    mask = dist2 <= r2
    if used_mask is not None:
        mask = mask & (~used_mask)

    if mask.any():
        masked_score = score.clone()
        masked_score[~mask] = -1e9
        idx = int(torch.argmax(masked_score).item())
        reason = "in_radius_max_score"
    else:
        # nearest (也要避开已用 idx)
        if used_mask is None:
            idx = int(torch.argmin(dist2).item())
        else:
            dist2_mod = dist2.clone()
            dist2_mod[used_mask] = 1e18
            idx = int(torch.argmin(dist2_mod).item())
        reason = "fallback_nearest"

    return idx, reason


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    device = DEVICE if (torch.cuda.is_available() and DEVICE.startswith("cuda")) else "cpu"
    print(f"[INFO] device={device}")

    img_bgr = cv2.imread(IMG_PATH)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {IMG_PATH}")

    input_tensor, img_lb, r, left, top = preprocess_bgr_to_tensor(img_bgr, img_size=IMGSZ, device=device)
    H, W = img_lb.shape[:2]
    print(f"[INFO] letterbox: r={r:.6f} left={left} top={top} lb_shape={img_lb.shape}")

    print("[INFO] Loading YOLO model...")
    y = YOLO(WEIGHTS)
    print("[INFO] Running Ultralytics predict (NMS)...")
    results = y.predict(
        source=IMG_PATH,
        imgsz=IMGSZ,
        conf=PRED_CONF,
        iou=PRED_IOU,
        device=0 if (device.startswith("cuda")) else None,
        verbose=False
    )
    r0 = results[0]

    if r0.boxes is None or r0.boxes.conf is None:
        print("[WARN] No boxes found by predict().")
        return

    det_confs = r0.boxes.conf.detach().cpu().numpy()  # (M,)
    M = det_confs.shape[0]
    print(f"[INFO] NMS detections M={M}")

    if M == 0:
        print("[WARN] No detections after NMS.")
        return

    use_kpt = (getattr(r0, "keypoints", None) is not None) and (getattr(r0.keypoints, "xy", None) is not None)
    if use_kpt:
        kpt_xy = r0.keypoints.xy.detach().cpu().numpy()  # (M,1,2)
       
        pts_orig = [(float(kpt_xy[i, 0, 0]), float(kpt_xy[i, 0, 1])) for i in range(M)]
    else:
        xyxy = r0.boxes.xyxy.detach().cpu().numpy()  # (M,4)
        pts_orig = [((float(b[0] + b[2]) * 0.5), (float(b[1] + b[3]) * 0.5)) for b in xyxy]
        print("[WARN] keypoints.xy not found; using bbox centers as reference points.")

    order = np.argsort(-det_confs)
    topk = min(int(TOPK_DET), M)
    top_det_ids = order[:topk]

    print(f"[INFO] Top-{topk} NMS detections by boxes.conf:")
    for rank, di in enumerate(top_det_ids, 1):
        x0, y0 = pts_orig[di]
        print(f"  det#{rank}: det_id={di} conf={det_confs[di]:.4f} ref_point(orig)=({x0:.1f},{y0:.1f})")

    det_model = y.model.to(device).eval()
    with torch.no_grad():
        pred = unwrap_pred(det_model(input_tensor))  # (1,C,N)

    layout = infer_layout(y, pred)
    with torch.no_grad():
        score_bn = compute_kpt_conf_score(
            pred, layout,
            use_sigmoid_obj=USE_SIGMOID_OBJ,
            use_sigmoid_kptconf=USE_SIGMOID_KPTCONF
        )
        score = score_bn[0]  # (N,)

    N = int(score.numel())
    print(f"[INFO] raw head N={N} | C={pred.shape[1]} | nkpt={layout['nkpt']}")

    used_mask = torch.zeros_like(score, dtype=torch.bool) if AVOID_DUPLICATE_IDX else None
    matched = []  

    for rank, det_id in enumerate(top_det_ids, 1):
        x_orig, y_orig = pts_orig[det_id]
        x_lb, y_lb = map_xy_orig_to_letterbox(x_orig, y_orig, r=r, left=left, top=top)

        idx, reason = match_idx_for_point(
            pred=pred,
            layout=layout,
            score=score,
            x_ref=x_lb,
            y_ref=y_lb,
            radius=MATCH_RADIUS,
            used_mask=used_mask
        )

        if used_mask is not None:
            used_mask[idx] = True

        matched.append((int(det_id), int(idx), reason, float(det_confs[det_id]), (x_lb, y_lb)))
        print(f"[MATCH] det_id={det_id} -> idx={idx} ({reason}) det_conf={det_confs[det_id]:.4f} ref(lb)=({x_lb:.1f},{y_lb:.1f}) raw_score={float(score[idx].item()):.6f}")

    if MERGE_MODE.lower() == "sum":
        merged = np.zeros((H, W), dtype=np.float32)
    else:
        merged = np.zeros((H, W), dtype=np.float32)

    for i, (det_id, best_idx, reason, det_conf, (x_lb, y_lb)) in enumerate(matched, start=1):
        print(f"[INFO] Occlusion {i}/{len(matched)}: det_id={det_id} idx={best_idx} det_conf={det_conf:.4f}")

        targeted_model = TargetedKptConfScore(
            det_model=det_model,
            best_idx=best_idx,
            layout=layout,
            use_sigmoid_obj=USE_SIGMOID_OBJ,
            use_sigmoid_kptconf=USE_SIGMOID_KPTCONF,
        )

        occ = Occlusion(targeted_model)
        attributions = occ.attribute(
            input_tensor,
            sliding_window_shapes=(3, PATCH, PATCH),
            strides=(3, STRIDE, STRIDE),
            baselines=torch.full_like(input_tensor, float(BASELINE)),
        )  # (1,3,H,W)

        heat = attributions.abs().sum(dim=1)[0].detach().cpu().numpy().astype(np.float32)  # (H,W)
        heat01 = normalize_0_1(heat)  

        if MERGE_MODE.lower() == "sum":
            merged += heat01
        else:
            merged = np.maximum(merged, heat01)

    merged01 = normalize_0_1(merged)
    overlay = overlay_heatmap_on_image(img_lb, merged01, alpha=ALPHA)

    if DRAW_TEXT:
        overlay = put_label(
            overlay,
            f"NMS top{topk} merged({MERGE_MODE}) | conf>={PRED_CONF} iou={PRED_IOU} | matchR={MATCH_RADIUS}",
            org=(14, 34)
        )

    os.makedirs(OUTDIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(IMG_PATH))[0]
    out_path = os.path.join(
        OUTDIR,
        f"{base}_NMS_TOP{topk}_MERGED_{MERGE_MODE}_patch{PATCH}_stride{STRIDE}_R{int(MATCH_RADIUS)}.png"
    )
    cv2.imwrite(out_path, overlay)
    print(f"[OK] saved:\n  {out_path}")



if __name__ == "__main__":
    main()
