import cv2
import numpy as np
import open3d as o3d
import sys

# 경로 설정
IMG_PATH = "/home/a/yolo/src/deepinsight/data/1775526793069655.jpg"
PLY_PATH = "/home/a/yolo/src/deepinsight/data/1775526793062113.ply"
OUTPUT_TXT = "lidar_camera0.txt"

RESIZE_WIDTH = 1280 
img_points = []

def select_img_points(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        real_x = int(x / param['ratio'])
        real_y = int(y / param['ratio'])
        img_points.append([real_x, real_y])
        cv2.circle(param['img'], (x, y), 5, (0, 0, 255), -1)
        cv2.putText(param['img'], str(len(img_points)), (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("1. Camera Selection", param['img'])

# 1. 카메라 점 선택
image = cv2.imread(IMG_PATH)
h, w = image.shape[:2]
ratio = RESIZE_WIDTH / float(w)
display_img = cv2.resize(image, (RESIZE_WIDTH, int(h * ratio)))

cv2.imshow("1. Camera Selection", display_img)
cv2.setMouseCallback("1. Camera Selection", select_img_points, {'ratio': ratio, 'img': display_img})
cv2.waitKey(0)
cv2.destroyAllWindows()

# 2. 라이다 점 선택 (축 시각화 포함)
pcd = o3d.io.read_point_cloud(PLY_PATH)
vis = o3d.visualization.VisualizerWithEditing()
vis.create_window(window_name="2. Lidar Selection", width=1000, height=800)

# 좌표축 추가 (1.0m 크기)
axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
vis.add_geometry(pcd)
vis.add_geometry(axis)
vis.run() 
vis.destroy_window()

picked_indices = vis.get_picked_points()
lidar_points = np.asarray(pcd.points)[picked_indices]

# 3. 계산 및 저장
if len(img_points) >= 4 and len(lidar_points) >= 4:
    min_pts = min(len(img_points), len(lidar_points))
    img_pts_np = np.array(img_points[:min_pts], dtype=np.float32).reshape(-1, 1, 2)
    raw_lidar_pts = np.array(lidar_points[:min_pts], dtype=np.float32)

    # [핵심] 라이다 축 변환: 사용자의 확인 결과 반영 (+X 정면, -Y 측면)
    # OpenCV 카메라 좌표계로 매핑: Z=Lidar_X, X=-Lidar_Y, Y=-Lidar_Z
    corrected_lidar = np.zeros_like(raw_lidar_pts)
    corrected_lidar[:, 0] = -raw_lidar_pts[:, 1] # Cam X (오른쪽)
    corrected_lidar[:, 1] = -raw_lidar_pts[:, 2] # Cam Y (아래쪽)
    corrected_lidar[:, 2] =  raw_lidar_pts[:, 0] # Cam Z (정면/깊이)

    # camera.yaml 실제 파라미터 적용
    K = np.array([
        [965.908779, 0, 1999.094729],
        [0, 965.974715, 1492.228296],
        [0, 0, 1]
    ], dtype=np.float32)
    D = np.array([-0.033061, 0.004717, -0.005077, 0.000898], dtype=np.float32) 

    success, rvec, tvec = cv2.solvePnP(
        corrected_lidar.reshape(-1, 1, 3), 
        img_pts_np, 
        K, 
        D, 
        flags=cv2.SOLVEPNP_SQPNP 
    )

    if success:
        R, _ = cv2.Rodrigues(rvec)
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = R
        extrinsic[:3, 3] = tvec.squeeze()
        
        # 실제 나중에 투영할 때는 '원본 라이다 좌표'에서 변환되는 행렬이 필요하므로
        # 축 변환 행렬(T_adj)을 외부에 곱해줍니다.
        T_adj = np.array([
            [0, -1,  0, 0],
            [0,  0, -1, 0],
            [1,  0,  0, 0],
            [0,  0,  0, 1]
        ])
        final_extrinsic = extrinsic @ T_adj
        
        np.savetxt(OUTPUT_TXT, final_extrinsic, fmt='%f')
        print(f"\n[성공] 외부 파라미터 저장 완료: {OUTPUT_TXT}")