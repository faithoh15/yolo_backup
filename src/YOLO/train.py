from ultralytics import YOLO

# 모델 로드 (YOLO26 nano 버전 예시)
model = YOLO('model/yolo26l.pt') 

# 학습 실행
model.train(
    data='dataset/data.yaml',
    epochs=100,
    imgsz=1280,      
    rect=True,      
    batch=16,
    device=0,         
    save=True,
    plots=True,       
    project='train_result',
    name='train_0325_2209'
)