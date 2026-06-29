# import os
# import numpy as np

# # --- 설정 구간 ---
# GT_LABEL_DIR = 'dataset/labels/학연산_2026-03-19-161259'                 # 실제 정답 txt 폴더
# PRED_LABEL_DIR = 'runs/detect/val_result/val_0324_2202/labels' # 아까 저장한 예측 txt 폴더
# IOU_THRESHOLD = 0.5  # 50% 이상 겹치면 맞은 것으로 간주 (mAP@50 기준)
# # ----------------

# def calculate_iou(box1, box2):
#     # box = [cx, cy, w, h] (상대좌표)
#     # x1, y1, x2, y2로 변환
#     b1_x1, b1_y1 = box1[0] - box1[2]/2, box1[1] - box1[3]/2
#     b1_x2, b1_y2 = box1[0] + box1[2]/2, box1[1] + box1[3]/2
#     b2_x1, b2_y1 = box2[0] - box2[2]/2, box2[1] - box2[3]/2
#     b2_x2, b2_y2 = box2[0] + box2[2]/2, box2[1] + box2[3]/2

#     inter_x1 = max(b1_x1, b2_x1)
#     inter_y1 = max(b1_y1, b2_y1)
#     inter_x2 = min(b1_x2, b2_x2)
#     inter_y2 = min(b1_y2, b2_y2)

#     inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
#     b1_area = box1[2] * box1[3]
#     b2_area = box2[2] * box2[3]
#     union_area = b1_area + b2_area - inter_area
    
#     return inter_area / union_area if union_area > 0 else 0

# def evaluate():
#     tp, fp, fn = 0, 0, 0
    
#     pred_files = [f for f in os.listdir(PRED_LABEL_DIR) if f.endswith('.txt')]
    
#     for f_name in pred_files:
#         gt_path = os.path.join(GT_LABEL_DIR, f_name)
#         pred_path = os.path.join(PRED_LABEL_DIR, f_name)
        
#         gt_boxes = []
#         if os.path.exists(gt_path):
#             with open(gt_path, 'r') as f:
#                 for line in f:
#                     # class cx cy w h
#                     gt_boxes.append(list(map(float, line.split()))[1:])
        
#         pred_boxes = []
#         with open(pred_path, 'r') as f:
#             for line in f:
#                 # class cx cy w h
#                 pred_boxes.append(list(map(float, line.split()))[1:])
        
#         matched_gt = set()
#         for pb in pred_boxes:
#             best_iou = 0
#             best_gt_idx = -1
            
#             for i, gb in enumerate(gt_boxes):
#                 if i in matched_gt: continue
#                 iou = calculate_iou(pb, gb)
#                 if iou > best_iou:
#                     best_iou = iou
#                     best_gt_idx = i
            
#             if best_iou >= IOU_THRESHOLD:
#                 tp += 1
#                 matched_gt.add(best_gt_idx)
#             else:
#                 fp += 1
        
#         fn += (len(gt_boxes) - len(matched_gt))

#     # 수치 계산
#     precision = tp / (tp + fp) if (tp + fp) > 0 else 0
#     recall = tp / (tp + fn) if (tp + fn) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

#     print("\n" + "="*40)
#     print(f"검증 결과 (IoU Threshold: {IOU_THRESHOLD})")
#     print("-" * 40)
#     print(f"True Positives (TP) : {tp} (맞춘 사람)")
#     print(f"False Positives (FP): {fp} (사람 아닌데 사람이라 함)")
#     print(f"False Negatives (FN): {fn} (사람인데 못 찾음)")
#     print("-" * 40)
#     print(f"Precision : {precision:.4f}")
#     print(f"Recall    : {recall:.4f}")
#     print(f"F1-Score  : {f1:.4f}")
#     print("="*40)

# if __name__ == '__main__':
#     evaluate()




import os
import numpy as np

# --- 설정 구간 ---
GT_LABEL_DIR = 'dataset/labels/학연산_2026-03-19-161259'
PRED_LABEL_DIR = 'runs/detect/val_result/val_0325_2209/labels_roi_0.35' # val.py에서 만든 ROI 전용 폴더
IOU_THRESHOLD = 0.5

UI_W = 1600
ROI_L = 402 / UI_W
ROI_R = 1454 / UI_W
# ----------------

def calculate_iou(box1, box2):
    b1_x1, b1_y1 = box1[0] - box1[2]/2, box1[1] - box1[3]/2
    b1_x2, b1_y2 = box1[0] + box1[2]/2, box1[1] + box1[3]/2
    b2_x1, b2_y1 = box2[0] - box2[2]/2, box2[1] - box2[3]/2
    b2_x2, b2_y2 = box2[0] + box2[2]/2, box2[1] + box2[3]/2
    inter_x1, inter_y1 = max(b1_x1, b2_x1), max(b1_y1, b2_y1)
    inter_x2, inter_y2 = min(b1_x2, b2_x2), min(b1_y2, b2_y2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    union_area = (box1[2]*box1[3]) + (box2[2]*box2[3]) - inter_area
    return inter_area / union_area if union_area > 0 else 0

def evaluate_roi():
    tp, fp, fn = 0, 0, 0
    pred_files = [f for f in os.listdir(PRED_LABEL_DIR) if f.endswith('.txt')]
    
    for f_name in pred_files:
        gt_path = os.path.join(GT_LABEL_DIR, f_name)
        pred_path = os.path.join(PRED_LABEL_DIR, f_name)
        
        # GT 로드 (ROI 내부에 있는 것만!)
        gt_boxes = []
        if os.path.exists(gt_path):
            with open(gt_path, 'r') as f:
                for line in f:
                    d = list(map(float, line.split()))
                    if ROI_L <= d[1] <= ROI_R: gt_boxes.append(d[1:])
        
        # Pred 로드 (이미 ROI 필터링된 상태)
        pred_boxes = []
        with open(pred_path, 'r') as f:
            for line in f:
                pred_boxes.append(list(map(float, line.split()))[1:])
        
        matched_gt = set()
        for pb in pred_boxes:
            best_iou = 0
            best_idx = -1
            for i, gb in enumerate(gt_boxes):
                if i in matched_gt: continue
                iou = calculate_iou(pb, gb)
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            
            if best_iou >= IOU_THRESHOLD:
                tp += 1
                matched_gt.add(best_idx)
            else:
                fp += 1
        fn += (len(gt_boxes) - len(matched_gt))

    p = tp/(tp+fp) if (tp+fp)>0 else 0
    r = tp/(tp+fn) if (tp+fn)>0 else 0
    print(f"\n[ROI 결과] TP: {tp}, FP: {fp}, FN: {fn}")
    print(f"\n[ROI 결과] Precision: {p:.4f}, Recall: {r:.4f}, F1: {(2*p*r/(p+r) if p+r>0 else 0):.4f}")

if __name__ == '__main__':
    evaluate_roi()