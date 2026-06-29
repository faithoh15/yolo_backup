from ultralytics import YOLO
import os

#model_path = 'runs/detect/train_result/train_0317_2001/weights/best.pt'
#model = YOLO(model_path)

model = YOLO('/home/a/yolo/src/YOLO/model/yolo26l.pt')

test_images_path = '/home/a/yolo/dataset/stitched_image/e8-7_3층2_2026-04-02-135058'

results = model.predict(
    source=test_images_path,
    imgsz=1280,     
    rect=True,       
    conf=0.3,       
    iou=0.5,
    classes=[0],        
    save=True,       
    save_txt=True,   
    project='test_result/output',
    name='stitched_test'
)

#print(f"테스트 완료! 결과는 {os.path.abspath('test_result/output/test_inference')} 에서 확인할 수 있습니다.")