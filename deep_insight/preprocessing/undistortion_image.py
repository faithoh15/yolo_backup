import os
import cv2
import yaml
import numpy as np

def load_camera_configs(yaml_path):
    with open(yaml_path, 'r') as f:
        return yaml.safe_load(f)
    
def load_camera_images(img0_path, img1_path):
    img0 = cv2.imread(img0_path)
    img1 = cv2.imread(img1_path)
    
    if img0 is None:
        raise FileNotFoundError(f"Image not found at {img0_path}")
    if img1 is None:
        raise FileNotFoundError(f"Image not found at {img1_path}")
    
    imgs = {"camera_0": img0, "camera_1": img1}
    
    return imgs

def undistort_camera_images(imgs, configs):
    undistorted_imgs = {}
    for i in [0, 1]:
        cam_key = f'camera_{i}'
        config = configs[cam_key]
        img = imgs[cam_key]
        
        h, w = img.shape[:2] # 순서 주의
        image_size = (w, h)
        
        intrinsic = config['intrinsic']
        K = np.array([
            [intrinsic[0], 0,            intrinsic[2]],
            [0,            intrinsic[1], intrinsic[3]],
            [0,            0,            1]
        ], dtype=np.float32)
        
        # D는 반드시 4개여야 함
        D = np.array(config['distortion'], dtype=np.float32).reshape(-1)
        
        undistorted_img = cv2.undistort(img, K, D)
        undistorted_imgs[cam_key] = undistorted_img
        
    return undistorted_imgs

# 데이터 경로 설정
calib_path = "/media/a/robotics/deep_insight/datasets/20251118/복도_2025-11-18-205115/2025-11-18-205115/calib/config/camera.yaml"
img0_path = "/media/a/robotics/deep_insight/datasets/20251118/복도_2025-11-18-205115/2025-11-18-205115/images_cam0/image_000332.jpg"
img1_path = "/media/a/robotics/deep_insight/datasets/20251118/복도_2025-11-18-205115/2025-11-18-205115/images_cam1/image_000332.jpg"

# 저장 경로 설정
save_path = "./outputs/"

if not os.path.exists(save_path):
    os.makedirs(save_path)
    
configs = load_camera_configs(calib_path)
imgs = load_camera_images(img0_path, img1_path)

undistorted_imgs = undistort_camera_images(imgs, configs)

# 이미지 디버깅
img0 = undistorted_imgs["camera_0"]
img1 = undistorted_imgs["camera_1"]

img0 = cv2.resize(img0, (img0.shape[1]//4, img0.shape[0]//4))
img1 = cv2.resize(img1, (img1.shape[1]//4, img1.shape[0]//4))

cv2.imshow("Original Image 0", img0)
cv2.imshow("Original Image 1", img1)

while True:
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()

cv2.imwrite(os.path.join(save_path, "undistorted_cam0.jpg"), img0)
cv2.imwrite(os.path.join(save_path, "undistorted_cam1.jpg"), img1)