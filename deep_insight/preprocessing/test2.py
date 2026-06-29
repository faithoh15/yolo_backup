import cv2
import numpy as np
import open3d as o3d

def get_pcd_from_fisheye(img, config, sampling_step=4):
    """
    어안 이미지의 픽셀을 3D 점군(Point Cloud)으로 변환
    """
    h, w = img.shape[:2]
    K = np.array([
        [config['intrinsic'][0], 0, config['intrinsic'][2]],
        [0, config['intrinsic'][1], config['intrinsic'][3]],
        [0, 0, 1]
    ], dtype=np.float32)
    D = np.array(config['distortion'], dtype=np.float32)
    
    # 1. 픽셀 그리드 생성 (연산 속도를 위해 sampling_step 적용)
    u = np.arange(0, w, sampling_step)
    v = np.arange(0, h, sampling_step)
    uu, vv = np.meshgrid(u, v)
    points_2d = np.stack((uu, vv), axis=-1).reshape(-1, 1, 2).astype(np.float32)

    # 2. 2D 픽셀을 카메라 좌표계의 3D 레이(Ray)로 역투영
    # fisheye.undistortPoints는 왜곡이 제거된 정규 좌표(x, y)를 반환함
    undistorted = cv2.fisheye.undistortPoints(points_2d, K, D)
    undistorted = undistorted.reshape(-1, 2)
    
    # z=1인 평면으로 투영된 점들을 단위 구(Unit Sphere) 상의 벡터로 변환
    x_c = undistorted[:, 0]
    y_c = undistorted[:, 1]
    z_c = np.ones_like(x_c)
    
    # 벡터 정규화 (모든 점을 중심으로부터 거리 1인 구면에 배치)
    # 실제 Depth 정보가 없다면 구면에 배치하는 것이 가장 정확한 시각화 방법입니다.
    norm = np.sqrt(x_c**2 + y_c**2 + z_c**2)
    points_cam = np.stack((x_c/norm, y_c/norm, z_c/norm), axis=-1)

    # 3. 카메라 좌표계를 월드 좌표계로 변환 (Pose 적용)
    pose = np.array(config['camera_pose']).reshape(4, 4)
    R = pose[:3, :3]
    t = pose[:3, 3]
    
    # P_world = R * P_cam + t
    points_world = (R @ points_cam.T).T + t

    # 4. 색상 정보 추출 (BGR -> RGB, 0~1 범위)
    colors = img[vv.reshape(-1), uu.reshape(-1)]
    colors = colors[:, ::-1] / 255.0  # RGB 변환 및 정규화

    return points_world, colors

def main():
    # 설정 데이터
    cam0_config = {
        'camera_pose': [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        'intrinsic': [965.90877944670967, 965.97471560145709, 1999.094729352269, 1492.228296927573],
        'distortion': [-0.03306199681585157, 0.0047174528175672322, -0.00507784114571482, 0.00089811741537667992]
    }
    cam1_config = {
        'camera_pose': [-0.99996716046216128, 0.0022443265198163749, 0.0077872328663178116, 0.00066739985531416232, 
                        0.0019384446072048811, 0.99923469233626983, -0.03906753209692674, -0.001925535560383022, 
                        -0.0078689535356748774, -0.039051154017673423, -0.99920622843342044, -0.10327724585099531, 
                        0, 0, 0, 1],
        'intrinsic': [969.73113540017061, 968.31457975362196, 1984.415193052632, 1505.5329016480209],
        'distortion': [-0.035216226015143043, 0.0018545308431676571, -0.0016414704267239319, 7.4939302041152216E-05]
    }

    img0 = cv2.imread('src/deepinsight/data/cam0_1775526793069655.jpg')
    img1 = cv2.imread('src/deepinsight/data/cam1_1775526793069638.jpg')
    
    if img0 is None or img1 is None:
        print("이미지 경로를 확인하세요.")
        return

    print("3D 점군 생성 중...")
    # 각 카메라별로 점군 생성 (속도를 위해 4픽셀마다 하나씩 추출)
    p0, c0 = get_pcd_from_fisheye(img0, cam0_config, sampling_step=4)
    p1, c1 = get_pcd_from_fisheye(img1, cam1_config, sampling_step=4)

    # 두 카메라의 점군 합치기
    all_points = np.vstack((p0, p1))
    all_colors = np.vstack((c0, c1))

    # Open3D PointCloud 객체 생성
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    pcd.colors = o3d.utility.Vector3dVector(all_colors)

    print(f"총 포인트 수: {len(all_points)}")
    print("Open3D 시각화 실행...")
    
    # 시각화 (창이 뜨면 마우스로 돌려볼 수 있습니다)
    o3d.visualization.draw_geometries([pcd], 
                                      window_name="Fisheye 3D Point Cloud",
                                      width=1280, height=720)

if __name__ == "__main__":
    main()