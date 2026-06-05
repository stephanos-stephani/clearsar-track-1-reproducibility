"""K-Fold inference - proven approach from test_load.py, extended for all 5 folds with TTA."""
import sys
sys.path.insert(0, "/workspace/Co-DETR")
sys.stdout.reconfigure(line_buffering=True)  # Force line buffering

import json, os, glob, time
import numpy as np
import cv2
import torch
from mmcv import Config
from mmdet.apis import init_detector, inference_detector

WEIGHTS_DIR = "/workspace/kfold_weights/"
TEST_DIR = "/workspace/test_images/"
OUTPUT_DIR = "/workspace/kfold_preds/"
SCORE_THR = 0.001

def make_cfg():
    cfg = Config.fromfile("/workspace/Co-DETR/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco.py")
    cfg.model.query_head.num_classes = 1
    for i in range(len(cfg.model.roi_head)):
        cfg.model.roi_head[i].bbox_head.num_classes = 1
    for i in range(len(cfg.model.bbox_head)):
        cfg.model.bbox_head[i].num_classes = 1
    # Reduced scale to fit 32GB V100
    cfg.data.test.pipeline[1] = dict(
        type="MultiScaleFlipAug",
        img_scale=(512, 512),
        flip=False,
        transforms=[
            dict(type="Resize", keep_ratio=True),
            dict(type="RandomFlip"),
            dict(type="Normalize", mean=[123.675,116.28,103.53], std=[58.395,57.12,57.375], to_rgb=True),
            dict(type="Pad", size_divisor=32),
            dict(type="ImageToTensor", keys=["img"]),
            dict(type="Collect", keys=["img"]),
        ]
    )
    return cfg

def flip_boxes_h(bboxes, img_w):
    f = bboxes.copy()
    f[:, 0] = img_w - bboxes[:, 2]
    f[:, 2] = img_w - bboxes[:, 0]
    return f

def flip_boxes_v(bboxes, img_h):
    f = bboxes.copy()
    f[:, 1] = img_h - bboxes[:, 3]
    f[:, 3] = img_h - bboxes[:, 1]
    return f

def nms_simple(boxes, scores, iou_thr=0.5):
    if len(boxes) == 0: return []
    x1,y1,x2,y2 = boxes[:,0],boxes[:,1],boxes[:,2],boxes[:,3]
    areas = (x2-x1)*(y2-y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        if order.size == 1: break
        xx1=np.maximum(x1[i],x1[order[1:]]); yy1=np.maximum(y1[i],y1[order[1:]])
        xx2=np.minimum(x2[i],x2[order[1:]]); yy2=np.minimum(y2[i],y2[order[1:]])
        inter = np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1)
        iou = inter/(areas[i]+areas[order[1:]]-inter)
        order = order[np.where(iou <= iou_thr)[0]+1]
    return keep

def run_fold(fold_id):
    print(f"\n{'='*50}", flush=True)
    print(f"FOLD {fold_id} STARTING", flush=True)
    print(f"{'='*50}", flush=True)
    
    ckpt = os.path.join(WEIGHTS_DIR, f"fold{fold_id}_best.pth")
    cfg = make_cfg()
    
    t0 = time.time()
    model = init_detector(cfg, ckpt, device="cuda:0")
    model.CLASSES = ("RFI",)
    print(f"Fold {fold_id}: loaded in {time.time()-t0:.1f}s, GPU: {torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
    
    images = sorted(glob.glob(os.path.join(TEST_DIR, "*.png")))
    print(f"Fold {fold_id}: {len(images)} images × 3 TTA views", flush=True)
    
    results = []
    for i, img_path in enumerate(images):
        if (i+1) % 50 == 0 or i == 0:
            print(f"  Fold {fold_id}: {i+1}/{len(images)}", flush=True)
        
        img_id = int(os.path.basename(img_path).replace(".png",""))
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        all_boxes = []
        
        # Original
        r = inference_detector(model, img_path)
        if isinstance(r, tuple): r = r[0]
        if len(r[0]) > 0: all_boxes.append(r[0])
        
        # H-flip
        tmp = "/workspace/tmp_tta.png"
        cv2.imwrite(tmp, cv2.flip(img, 1))
        r = inference_detector(model, tmp)
        if isinstance(r, tuple): r = r[0]
        if len(r[0]) > 0: all_boxes.append(flip_boxes_h(r[0], w))
        
        # V-flip
        cv2.imwrite(tmp, cv2.flip(img, 0))
        r = inference_detector(model, tmp)
        if isinstance(r, tuple): r = r[0]
        if len(r[0]) > 0: all_boxes.append(flip_boxes_v(r[0], h))
        
        if not all_boxes: continue
        merged = np.concatenate(all_boxes, axis=0)
        keep = nms_simple(merged[:,:4], merged[:,4], 0.5)
        merged = merged[keep]
        
        for bbox in merged:
            x1,y1,x2,y2,score = bbox
            if score < SCORE_THR: continue
            results.append({"image_id":img_id,"category_id":1,
                "bbox":[float(x1),float(y1),float(x2-x1),float(y2-y1)],"score":float(score)})
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, f"fold{fold_id}_tta.json")
    with open(out,"w") as f: json.dump(results, f)
    
    scores = [r["score"] for r in results]
    print(f"\nFold {fold_id} DONE: {len(results)} dets -> {out}", flush=True)
    if scores:
        print(f"  Score: {min(scores):.4f}-{max(scores):.4f}, >0.3: {len([s for s in scores if s>0.3])}", flush=True)
    
    del model
    torch.cuda.empty_cache()
    import gc; gc.collect()

if __name__ == "__main__":
    folds = [0,1,2,3,4]
    for f in folds:
        run_fold(f)
    print("\n✅ ALL 5 FOLDS COMPLETE!", flush=True)
