#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from ultralytics import YOLO
import numpy as np

if __name__ == "__main__":
    model = YOLO(
        "/home/ychen289/yuxi/weed/YOLOv12/runs/train-pose/corn_FFCM_seed_3/weights/best.pt"
    )
 
    metrics = model.val(
        data="/home/ychen289/yuxi/weed/YOLOv12/data_not/data.yaml",
        split="val",
        imgsz=1536,
        conf=0.05,     
        save=False,
        verbose=False,  
        #augment=True,
        rect=True,
        half=False,

    )

    print("\n================= EVAL RESULT =================")

    if hasattr(metrics, "box") and metrics.box is not None:
        box = metrics.box
        p = np.mean(box.p)
        r = np.mean(box.r)


    if hasattr(metrics, "pose") and metrics.pose is not None:
        pose = metrics.pose

    print("================================================\n")

