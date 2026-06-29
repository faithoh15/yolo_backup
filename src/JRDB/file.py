import os
import shutil
import json

def organize_jrdb(base_img_path, base_label_path, target_img_dir, target_label_dir):
    os.makedirs(target_img_dir, exist_ok=True)
    os.makedirs(target_label_dir, exist_ok=True)

    sequences = [d for d in os.listdir(base_img_path) if os.path.isdir(os.path.join(base_img_path, d))]
    
    IMG_W, IMG_H = 3760, 480

    for seq in sequences:
        print(f"처리 중: {seq}...")
        
        json_file = os.path.join(base_label_path, f"{seq}.json")
        if not os.path.exists(json_file):
            print(f"경고: {json_file} 라벨 파일이 없습니다. 건너뜁니다.")
            continue
            
        with open(json_file, 'r') as f:
            label_data = json.load(f).get('labels', {})

        seq_img_dir = os.path.join(base_img_path, seq)
        for img_name in os.listdir(seq_img_dir):
            if not img_name.endswith('.jpg'): continue
            
            new_filename = f"{seq}_{img_name}"
            shutil.copy2(os.path.join(seq_img_dir, img_name), os.path.join(target_img_dir, new_filename))
            
            if img_name in label_data:
                txt_name = new_filename.replace('.jpg', '.txt')
                with open(os.path.join(target_label_dir, txt_name), 'w') as f_out:
                    for ann in label_data[img_name]:
                        x, y, w, h = ann['box']
                        
                        # --- 수정된 좌표 계산 로직 ---
                        # 1. 중심점 및 크기 계산
                        cx = (x + w/2) / IMG_W
                        cy = (y + h/2) / IMG_H
                        nw = w / IMG_W
                        nh = h / IMG_H
                        
                        # 2. 0.0 ~ 1.0 범위를 벗어나지 않도록 강제 제한 (Clamping)
                        # YOLO 에러 방지를 위해 1.0 대신 0.999999 사용
                        cx = max(0.0, min(0.999999, cx))
                        cy = max(0.0, min(0.999999, cy))
                        nw = max(0.0, min(0.999999, nw))
                        nh = max(0.0, min(0.999999, nh))
                        # ---------------------------
                        
                        f_out.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

# 실행 예시 (경로를 본인의 환경에 맞게 수정하세요)
# Train 데이터 정리
organize_jrdb(
    base_img_path='dataset/images/raw_train', # 원본 시퀀스 폴더들이 있는 곳
    base_label_path='dataset/labels/raw_train', # 원본 JSON들이 있는 곳
    target_img_dir='dataset/images/train', 
    target_label_dir='dataset/labels/train'
)

# Val 데이터 정리 (동일하게 실행)