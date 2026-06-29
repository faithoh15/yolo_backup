import cv2
import numpy as np
import open3d as o3d
import torch
from transformers import pipeline
from PIL import Image

# 1. 모델 로드 (GPU 에러 시 CPU로 자동 전환 로직 유지)
try:
    print("RTX 5090 가속 시도 중...")
    pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=0)
    pipe(Image.new('RGB', (64, 64))) # 테스트 런
except Exception as e:
    print(f"\n[!] GPU 커널 미지원으로 CPU 모드로 전환합니다.")
    pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=-1)

def ensure_4x4_pose(pose_list):
    """12개 혹은 16개 리스트를 받아 확실한 4x4 행렬로 변환"""
    pose = np.array(pose_list, dtype=np.float32)
    if pose.size == 12:
        # 3x4 -> 4x4 변환
        pose = pose.reshape(3, 4)
        pose = np.vstack([pose, [0, 0, 0, 1]])
    elif pose.size == 16:
        pose = pose.reshape(4, 4)
    else:
        raise ValueError(f"지원하지 않는 포즈 크기입니다: {pose.size}")
    return pose

def get_real_pcd_safe(img, config, sampling_step=4, fov_limit=95):
    h, w = img.shape[:2]
    K = np.array([[config['intrinsic'][0], 0, config['intrinsic'][2]],
                  [0, config['intrinsic'][1], config['intrinsic'][3]],
                  [0, 0, 1]], dtype=np.float32)
    D = np.array(config['distortion'], dtype=np.float32)

    # A. AI 깊이 추정
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    depth_output = pipe(pil_img)
    depth_map = np.array(depth_output["depth"]).astype(np.float32)

    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-6)
    real_depths = 0.5 + depth_map * 9.5 

    # B. 2D -> 3D 단위 벡터 계산
    u = np.arange(0, w, sampling_step)
    v = np.arange(0, h, sampling_step)
    uu, vv = np.meshgrid(u, v)
    points_2d = np.stack((uu, vv), axis=-1).reshape(-1, 1, 2).astype(np.float32)

    undistorted = cv2.fisheye.undistortPoints(points_2d, K, D).reshape(-1, 2)
    x_c, y_c = undistorted[:, 0], undistorted[:, 1]
    z_c = np.ones_like(x_c)
    norm = np.sqrt(x_c**2 + y_c**2 + z_c**2)
    unit_vectors = np.stack((x_c/norm, y_c/norm, z_c/norm), axis=-1)

    # C. 실제 거리 적용
    sampled_depths = real_depths[vv.reshape(-1), uu.reshape(-1)]
    points_cam = unit_vectors * sampled_depths[:, np.newaxis]

    # D. 필터링
    valid_mask = unit_vectors[:, 2] > np.cos(np.deg2rad(fov_limit))
    points_cam = points_cam[valid_mask]
    colors = img[vv.reshape(-1), uu.reshape(-1)][valid_mask][:, ::-1] / 255.0

    # E. [수정됨] 월드 좌표 변환 (포즈 보정 적용)
    pose = ensure_4x4_pose(config['camera_pose'])
    points_world = (pose[:3, :3] @ points_cam.T).T + pose[:3, 3]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_world)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd

def main():
    # 설정 데이터
    cam0_config = {'camera_pose': [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
                   'intrinsic': [965.9, 965.9, 1999.0, 1492.2], 'distortion': [-0.033, 0.004, -0.005, 0.0008]}
    
    # 12개짜리 리스트도 이제 통과됩니다!
    cam1_config = {'camera_pose': [-0.99996716, 0.00224432, 0.00778723, 0.00066739, 
                                   0.00193844, 0.99923469, -0.03906753, -0.00192553, 
                                   -0.00786895, -0.03905115, -0.99920622, -0.10327724],
                   'intrinsic': [969.7, 968.3, 1984.4, 1505.5], 'distortion': [-0.035, 0.001, -0.001, 0.00007]}

    img0 = cv2.imread('./outputs/image_000332_0.jpg')
    img1 = cv2.imread('./outputs/image_000332_1.jpg')
    if img0 is None or img1 is None: 
        print("이미지 경로 확인!")
        return

    print("cam0 생성 중...")
    pcd0 = get_real_pcd_safe(img0, cam0_config)
    print("cam1 생성 중...")
    pcd1 = get_real_pcd_safe(img1, cam1_config)

    print("Open3D 시각화 준비...")
    o3d.visualization.draw_geometries([pcd0 + pcd1], 
                                      window_name="Fisheye Real 3D World",
                                      width=1280, height=720)

if __name__ == "__main__":
    main()