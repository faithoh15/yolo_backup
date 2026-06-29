import numpy as np
import yaml
import open3d as o3d
import os

# --- 설정 구간 ---
# 확인하고 싶은 씬의 이름을 입력하세요
SCENE_NAME = 'forbes-cafe-2019-01-22_0'

# 데이터 폴더 경로
UPPER_PCD_DIR = 'dataset/pointclouds/upper_velodyne'
LOWER_PCD_DIR = 'dataset/pointclouds/lower_velodyne'
YOLO_TXT_DIR = 'runs/detect/val_result/val_0317_2001/labels'

# 캘리브레이션 YAML 파일 경로
LIDARS_YAML = 'dataset/calibration/lidars.yaml'
DEFAULTS_YAML = 'dataset/calibration/defaults.yaml'
CAMERAS_YAML = 'dataset/calibration/cameras.yaml'
# -----------------

def load_calibration_params():
    """캘리브레이션 파라미터를 한 번만 불러옵니다."""
    with open(LIDARS_YAML, 'r') as f:
        lidars_data = yaml.safe_load(f)
    with open(DEFAULTS_YAML, 'r') as f:
        defaults_data = yaml.safe_load(f)
    with open(CAMERAS_YAML, 'r') as f:
        cameras_data = yaml.safe_load(f)

    T_lower2upper = np.array(lidars_data['lidar']['lower2upper']) 
    t_upper2rgb = defaults_data['calibrated']['lidar_upper_to_rgb']['translation'] 
    r_upper2rgb = defaults_data['calibrated']['lidar_upper_to_rgb']['rotation']    
    
    T_upper2rgb = np.eye(4)
    theta_z = r_upper2rgb[2]  
    T_upper2rgb[0, 0] = np.cos(theta_z)
    T_upper2rgb[0, 1] = -np.sin(theta_z)
    T_upper2rgb[1, 0] = np.sin(theta_z)
    T_upper2rgb[1, 1] = np.cos(theta_z)
    T_upper2rgb[:3, 3] = t_upper2rgb

    img_params = {
        'width': defaults_data['image']['width'],                  
        'height': defaults_data['image']['height'],                
        'offset_u': defaults_data['image']['stitched_image_offset'], 
        'scalewidth': cameras_data['stitching']['scalewidth']      
    }
    return T_lower2upper, T_upper2rgb, img_params


def view_scene_sequentially():
    print("캘리브레이션 데이터 로드 중...")
    T_lower2upper, T_upper2rgb, img_p = load_calibration_params()

    all_files = os.listdir(UPPER_PCD_DIR)
    scene_files = sorted([f for f in all_files if f.startswith(SCENE_NAME) and f.endswith('.pcd')])

    if not scene_files:
        print(f"'{UPPER_PCD_DIR}' 폴더에 '{SCENE_NAME}' 씬의 파일이 없습니다.")
        return

    total_frames = len(scene_files)
    print(f"총 {total_frames}개의 프레임을 찾았습니다. 순차적 3D 시각화를 시작합니다!")
    print("💡 [중요] 띄워진 3D 창을 닫으면(X 버튼) 다음 프레임이 나타납니다!\n")

    for idx, pcd_filename in enumerate(scene_files):
        upper_pcd_path = os.path.join(UPPER_PCD_DIR, pcd_filename)
        lower_pcd_path = os.path.join(LOWER_PCD_DIR, pcd_filename)
        
        txt_filename = pcd_filename.replace('.pcd', '.txt')
        yolo_txt_path = os.path.join(YOLO_TXT_DIR, txt_filename)

        if not os.path.exists(lower_pcd_path):
            continue

        print(f"[{idx+1}/{total_frames}] 현재 프레임: {pcd_filename}")

        # 1. 라이다 로드 및 병합 (이 부분의 모든 데이터가 유지됩니다)
        upper_pcd = o3d.io.read_point_cloud(upper_pcd_path)
        lower_pcd = o3d.io.read_point_cloud(lower_pcd_path)
        upper_pts = np.asarray(upper_pcd.points)
        lower_pts = np.asarray(lower_pcd.points)

        ones = np.ones((lower_pts.shape[0], 1))
        lower_homo = np.hstack((lower_pts, ones))
        lower_transformed = (T_lower2upper @ lower_homo.T).T[:, :3]
        merged_pts = np.vstack((upper_pts, lower_transformed))

        # 2. RGB 카메라 좌표계로 이동
        ones = np.ones((merged_pts.shape[0], 1))
        merged_homo = np.hstack((merged_pts, ones))
        rgb_pts = (T_upper2rgb @ merged_homo.T).T[:, :3]

        # 3. 2D 픽셀 투영 
        x, y, z = rgb_pts[:, 0], rgb_pts[:, 1], rgb_pts[:, 2]
        dist_xy = np.sqrt(x**2 + y**2)
        
        yaw = np.arctan2(y, x)
        u = img_p['offset_u'] - (yaw * img_p['scalewidth'])
        u = np.round(u % img_p['width']).astype(int)
        
        v = (img_p['height'] / 2.0) - ((z / dist_xy) * img_p['scalewidth'])
        v = np.round(v).astype(int)

        # 이미지 내에 들어오는 유효한 점들의 '인덱스'만 따로 저장합니다.
        valid_mask = (v >= 0) & (v < img_p['height']) & (dist_xy > 0.3)
        valid_indices = np.where(valid_mask)[0] # 원본 배열에서의 위치
        
        u_valid = u[valid_mask]
        v_valid = v[valid_mask]

        # 모든 원본 점의 색상을 기본 회색(Gray)으로 칠합니다.
        colors = np.full((len(rgb_pts), 3), [0.6, 0.6, 0.6])

        # 4. YOLO BBox 필터링 및 색상 변경
        extracted_count = 0
        if os.path.exists(yolo_txt_path):
            with open(yolo_txt_path, 'r') as f:
                for line in f.readlines():
                    vals = line.strip().split()
                    if not vals: continue
                    xmin, ymin, xmax, ymax = map(int, vals[:4])
                    
                    in_box_mask = (u_valid >= xmin) & (u_valid <= xmax) & (v_valid >= ymin) & (v_valid <= ymax)
                    
                    # 박스 안에 들어온 점들의 원본 인덱스
                    box_indices = valid_indices[in_box_mask]
                    
                    if len(box_indices) > 5:
                        # 1. 박스 안에 들어온 3D 점들의 좌표 가져오기
                        box_pts = rgb_pts[box_indices]
                        
                        # 2. 로봇(센서)으로부터 각 점까지의 3D 거리 계산
                        dists = np.sqrt(box_pts[:, 0]**2 + box_pts[:, 1]**2)
                        
                        # 3. 제일 가까운 거리(사람의 앞면) 찾기 (하위 10% 기준)
                        front_dist = np.percentile(dists, 5)
                        
                        # 4. 사람 앞면으로부터 뒤로 1미터 이내의 점들만 진짜 사람으로 인정! (나머지 벽은 버림)
                        depth_mask = (dists <= front_dist + 1.5)
                        
                        true_person_indices = box_indices[depth_mask]
                        
                        # 해당 점들만 초록색(Green)으로 변경
                        colors[true_person_indices] = [0.0, 1.0, 0.0]
                        extracted_count += len(true_person_indices)

        if extracted_count > 0:
            print(f"  -> {extracted_count}개의 사람 포인트(초록색)가 원본 라이다 상에 표시됩니다.")
        else:
            print("  -> 이 프레임에는 감지된 사람이 없습니다.")

        # 5. 시각화 객체 세팅
        geometries = []
        
        # 🌟 이제 잘려나간 부분 없이 '모든' 원본 점(rgb_pts)을 시각화합니다.
        full_pcd = o3d.geometry.PointCloud()
        full_pcd.points = o3d.utility.Vector3dVector(merged_pts)
        full_pcd.colors = o3d.utility.Vector3dVector(colors)
        geometries.append(full_pcd)

        # 로봇 좌표계 중심 추가
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.5, origin=[0, 0, 0])
        geometries.append(coord_frame)

        # 6. 창 띄우기
        window_title = f"[{idx+1}/{total_frames}] {pcd_filename} - Raw LiDAR & Extracted People"
        o3d.visualization.draw_geometries(geometries, window_name=window_title, width=1280, height=720)

    print("\n✅ 해당 씬의 모든 프레임 시각화가 완료되었습니다!")

if __name__ == '__main__':
    view_scene_sequentially()