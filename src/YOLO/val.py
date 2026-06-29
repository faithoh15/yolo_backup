# import cv2
# import os
# from ultralytics import YOLO

# # --- 설정 구간 ---
# MODEL_PATH = 'runs/detect/train_result/train_0324_2202/weights/best.pt' 
# VAL_IMG_DIR = 'dataset/images/test'                  
# VAL_LABEL_DIR = 'dataset/labels/학연산_2026-03-19-161259'                
# OUTPUT_DIR = 'runs/detect/val_result/val_0324_2202/images'        
# OUTPUT_TXT_DIR = 'runs/detect/val_result/val_0324_2202/labels'    
# CONF_THRESHOLD = 0.25
# ROI_START_RATIO = 402/1600
# ROI_END_RATIO = 1454/1600                               
# # ----------------

# def visualize_and_save_results():
#     if not os.path.exists(MODEL_PATH):
#         print("모델 파일이 없습니다. 학습이 완료되었는지 확인하세요.")
#         return

#     model = YOLO(MODEL_PATH)
    
#     os.makedirs(OUTPUT_DIR, exist_ok=True)
#     os.makedirs(OUTPUT_TXT_DIR, exist_ok=True)

#     print("시각화 및 YOLO 포맷 예측 결과 저장 작업을 시작합니다...")
    
#     img_list = [f for f in os.listdir(VAL_IMG_DIR) if f.endswith('.jpg')]
    
#     for img_name in img_list:
#         img_path = os.path.join(VAL_IMG_DIR, img_name)
#         label_path = os.path.join(VAL_LABEL_DIR, img_name.replace('.jpg', '.txt'))
        
#         txt_filename = img_name.replace('.jpg', '.txt')
#         txt_save_path = os.path.join(OUTPUT_TXT_DIR, txt_filename)
        
#         # 이미지 로드
#         img = cv2.imread(img_path)
#         if img is None: continue

#         # [수정] 이미지마다 실제 높이(h)와 너비(w)를 가져옴
#         h, w, _ = img.shape

#         # 1. GT(정답) 박스 그리기 : 파란색 (Blue)
#         if os.path.exists(label_path):
#             with open(label_path, 'r') as f:
#                 for line in f.readlines():
#                     vals = line.split()
#                     if not vals: continue
#                     cls_id, cx, cy, nw, nh = map(float, vals)
                    
#                     # [수정] 고정값이 아닌 현재 이미지의 w, h를 곱해서 픽셀 좌표로 변환
#                     x1 = int((cx - nw/2) * w)
#                     y1 = int((cy - nh/2) * h)
#                     x2 = int((cx + nw/2) * w)
#                     y2 = int((cy + nh/2) * h)
                    
#                     cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
#                     cv2.putText(img, 'GT', (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

#         # 2. Prediction(예측) 수행
#         results = model.predict(img_path, conf=CONF_THRESHOLD, imgsz=1280, rect=True, verbose=False)[0]
        
#         # txt 파일을 YOLO 표준 포맷으로 저장
#         with open(txt_save_path, 'w') as f:
#             for box in results.boxes:
#                 # 픽셀 좌표 추출
#                 x1_p, y1_p, x2_p, y2_p = box.xyxy[0].tolist()
#                 conf = box.conf[0].item()
#                 cls = int(box.cls[0].item())
                
#                 # [수정] YOLO 표준 포맷(상대 좌표 0~1)으로 변환
#                 # 이미지 크기로 나누어 정규화합니다.
#                 cx_rel = ((x1_p + x2_p) / 2) / w
#                 cy_rel = ((y1_p + y2_p) / 2) / h
#                 nw_rel = (x2_p - x1_p) / w
#                 nh_rel = (y2_p - y1_p) / h
                
#                 # 범위를 벗어나지 않게 고정 (Clamping)
#                 cx_rel = max(0, min(1.0, cx_rel))
#                 cy_rel = max(0, min(1.0, cy_rel))
#                 nw_rel = max(0, min(1.0, nw_rel))
#                 nh_rel = max(0, min(1.0, nh_rel))
                
#                 # [수정] YOLO 형식: class cx cy nw nh (학습용과 동일하게 저장)
#                 f.write(f"{cls} {cx_rel:.6f} {cy_rel:.6f} {nw_rel:.6f} {nh_rel:.6f}\n")
                
#                 # 이미지 시각화 (빨간색 박스)
#                 cv2.rectangle(img, (int(x1_p), int(y1_p)), (int(x2_p), int(y2_p)), (0, 0, 255), 2)
#                 cv2.putText(img, f'P:{conf:.2f}', (int(x1_p), int(y2_p)+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

#         # 결과 이미지 저장
#         cv2.imwrite(os.path.join(OUTPUT_DIR, img_name), img)

#     print(f"모든 시각화 이미지가 '{OUTPUT_DIR}' 폴더에 저장되었습니다.")
#     print(f"YOLO 포맷 예측 결과 txt 파일이 '{OUTPUT_TXT_DIR}' 폴더에 저장되었습니다.")

# if __name__ == '__main__':
#     visualize_and_save_results()




import cv2
import os
import numpy as np
from ultralytics import YOLO

# --- 설정 구간 ---
MODEL_PATH = 'runs/detect/train_result/train_0325_2209/weights/best.pt' 
VAL_IMG_DIR = 'dataset/images/test'                  
VAL_LABEL_DIR = 'dataset/labels/학연산_2026-03-19-161259'                
OUTPUT_DIR = 'runs/detect/val_result/val_0325_2209/images_roi_0.25'        
OUTPUT_TXT_DIR = 'runs/detect/val_result/val_0325_2209/labels_roi_0.25'    
CONF_THRESHOLD = 0.25                               

# [중요] gt.py (1600x600) 기준 좌표를 비율로 변환
UI_W = 1600
ROI_L = 402 / UI_W   # 시작 비율: 0.25125
ROI_R = 1454 / UI_W  # 끝 비율: 0.90875
# ----------------

def visualize_roi():
    if not os.path.exists(MODEL_PATH):
        print("모델 파일이 없습니다.")
        return

    model = YOLO(MODEL_PATH)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_TXT_DIR, exist_ok=True)

    img_list = [f for f in os.listdir(VAL_IMG_DIR) if f.endswith('.jpg')]
    
    for img_name in img_list:
        img_path = os.path.join(VAL_IMG_DIR, img_name)
        label_path = os.path.join(VAL_LABEL_DIR, img_name.replace('.jpg', '.txt'))
        txt_save_path = os.path.join(OUTPUT_TXT_DIR, img_name.replace('.jpg', '.txt'))
        
        img = cv2.imread(img_path)
        if img is None: continue
        h, w, _ = img.shape

        # 1. GT(정답) 그리기 : ROI 영역 내부만
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    vals = line.split()
                    if not vals: continue
                    _, cx, cy, nw, nh = map(float, vals)
                    if ROI_L <= cx <= ROI_R:  # ROI 체크
                        x1, y1 = int((cx - nw/2) * w), int((cy - nh/2) * h)
                        x2, y2 = int((cx + nw/2) * w), int((cy + nh/2) * h)
                        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

        # 2. Prediction 수행 및 ROI 내부만 저장/그리기
        results = model.predict(img_path, conf=CONF_THRESHOLD, imgsz=1280, rect=True, verbose=False)[0]
        with open(txt_save_path, 'w') as f_out:
            for box in results.boxes:
                x1_p, y1_p, x2_p, y2_p = box.xyxy[0].tolist()
                cx_p_rel = ((x1_p + x2_p) / 2) / w
                
                if ROI_L <= cx_p_rel <= ROI_R: # ROI 체크
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    cy_p_rel = ((y1_p + y2_p) / 2) / h
                    nw_p_rel, nh_p_rel = (x2_p - x1_p) / w, (y2_p - y1_p) / h
                    
                    f_out.write(f"{cls} {cx_p_rel:.6f} {cy_p_rel:.6f} {nw_p_rel:.6f} {nh_p_rel:.6f}\n")
                    cv2.rectangle(img, (int(x1_p), int(y1_p)), (int(x2_p), int(y2_p)), (0, 0, 255), 2)

        # 3. 시각화 보조: ROI 영역 외 어둡게 처리
        mask = np.zeros_like(img)
        mask[:, int(w*ROI_L):int(w*ROI_R)] = img[:, int(w*ROI_L):int(w*ROI_R)]
        img = cv2.addWeighted(img, 0.3, mask, 0.7, 0)
        
        cv2.imwrite(os.path.join(OUTPUT_DIR, img_name), img)

    print(f"ROI 시각화 완료: {OUTPUT_DIR}")

if __name__ == '__main__':
    visualize_roi()