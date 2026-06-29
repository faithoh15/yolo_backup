import json
import os

# 1. 설정값
json_path = 'dataset/labels/train/'
output_dir = 'dataset/labels/train'
IMG_W = 3760
IMG_H = 480 

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 2. JSON 데이터 로드
with open(json_path, 'r') as f:
    data = json.load(f)

# 3. 데이터 변환 루프
labels_data = data.get('labels', {})

for img_name, annotations in labels_data.items():
    # 파일명 생성 (000000.jpg -> 000000.txt)
    txt_name = os.path.splitext(img_name)[0] + ".txt"
    save_path = os.path.join(output_dir, txt_name)
    
    with open(save_path, 'w') as f_out:
        for ann in annotations:
            # 박스 정보 추출 [x, y, w, h]
            x, y, w, h = ann['box']
            
            # YOLO 포맷 계산 (정규화 및 중심점 이동)
            cx = (x + w/2) / IMG_W
            cy = (y + h/2) / IMG_H
            nw = w / IMG_W
            nh = h / IMG_H
            
            # 클래스 ID는 사람(pedestrian)이므로 0으로 고정
            class_id = 0
            
            # 파일 쓰기
            f_out.write(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

print(f"변환 완료! {len(labels_data)}개의 라벨 파일이 생성되었습니다.")