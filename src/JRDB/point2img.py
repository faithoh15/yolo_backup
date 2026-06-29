# 라이다 포인트 클라우드 -> stitched 이미지 투영

import numpy as np
import yaml
import open3d as o3d
import cv2
import os

# --- 설정 구간 ---
YOLO_TXT_DIR = 'runs/detect/val_result/val_0317_2001/labels'   # YOLO 예측 txt 파일들이 있는 폴더
OUTPUT_DIR = 'runs/detect/val_result/val_0317_2001/lidar_projections'  # 결과 이미지가 저장될 새 폴더

# 데이터 파일 기본 경로 (이후 코드에서 씬 이름과 프레임을 조합해 완성됨)
UPPER_PCD_BASE = 'dataset/pointclouds/upper_velodyne'
LOWER_PCD_BASE = 'dataset/pointclouds/lower_velodyne'
IMAGE_BASE = 'dataset/images/val'

# 캘리브레이션 YAML 파일 경로
LIDARS_YAML = 'dataset/calibration/lidars.yaml'
DEFAULTS_YAML = 'dataset/calibration/defaults.yaml'
CAMERAS_YAML = 'dataset/calibration/cameras.yaml'
# -----------------

def load_calibration_params():
    """YAML 파일들에서 캘리브레이션 파라미터를 딱 한 번 동적으로 읽어옵니다."""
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


def process_lidar_points(upper_pcd_path, lower_pcd_path, T_lower2upper, T_upper2rgb, img_p):
    """주어진 경로의 라이다 파일을 읽어 이미지 픽셀로 변환합니다."""
    # 파일 존재 여부 확인
    if not os.path.exists(upper_pcd_path) or not os.path.exists(lower_pcd_path):
        return None, None

    upper_pcd = o3d.io.read_point_cloud(upper_pcd_path)
    lower_pcd = o3d.io.read_point_cloud(lower_pcd_path)
    upper_pts = np.asarray(upper_pcd.points)
    lower_pts = np.asarray(lower_pcd.points)

    if len(upper_pts) == 0 or len(lower_pts) == 0:
        return None, None

    # 라이다 병합
    ones = np.ones((lower_pts.shape[0], 1))
    lower_homo = np.hstack((lower_pts, ones))
    lower_transformed = (T_lower2upper @ lower_homo.T).T[:, :3]
    merged_pts = np.vstack((upper_pts, lower_transformed))

    # 카메라(RGB) 좌표계로 이동
    ones = np.ones((merged_pts.shape[0], 1))
    merged_homo = np.hstack((merged_pts, ones))
    rgb_pts = (T_upper2rgb @ merged_homo.T).T[:, :3]

    # Stitched 이미지 좌표로 투영
    # 카메라(RGB) 좌표계로 이동
    ones = np.ones((merged_pts.shape[0], 1))
    merged_homo = np.hstack((merged_pts, ones))
    rgb_pts = (T_upper2rgb @ merged_homo.T).T[:, :3]

    # ==========================================================
    # 🌟 1. JRDB 공식 문서(Sensor_setup_JRDB.pdf) 기반 완벽 투영 🌟
    # ==========================================================
    # 라이다 좌표계(X:앞, Y:왼, Z:위) -> 카메라 좌표계(X:오른쪽, Y:아래, Z:앞) 변환
    c_x = rgb_pts[:, 1] * -1  # 라이다 Y(왼쪽) -> 카메라 X(오른쪽)
    c_y = rgb_pts[:, 2] * -1  # 라이다 Z(위쪽) -> 카메라 Y(아래쪽)
    c_z = rgb_pts[:, 0]       # 라이다 X(앞쪽) -> 카메라 Z(앞쪽)
    
    # 가로 좌표 u 계산 (문서 Equation 1)
    theta = np.arctan2(c_x, c_z) 
    W_img = img_p['width']
    u = W_img * ((theta + np.pi) / (2 * np.pi))
    u = np.round(u % W_img).astype(int)

    # 세로 좌표 v 계산 (문서 Equation 4)
    z_prime = np.sqrt(c_x**2 + c_z**2) # 피타고라스 수평 거리 (Z')
    f_c = img_p['scalewidth']     # 초점거리 (f^c)
    y0_c = img_p['height'] / 2.0  # 이미지 세로 중앙 (y_0^c)
    
    v = np.zeros_like(c_y)
    valid_z = z_prime > 0.3 # 센서 바로 위 노이즈 방지
    v[valid_z] = f_c * (c_y[valid_z] / z_prime[valid_z]) + y0_c
    v = np.round(v).astype(int)

    # 유효 마스크
    valid_mask = valid_z & (v >= 0) & (v < img_p['height'])
    # ==========================================================
    
    valid_rgb_pts = rgb_pts[valid_mask]
    valid_pixels = np.column_stack((u[valid_mask], v[valid_mask]))

    return valid_rgb_pts, valid_pixels

def extract_and_visualize(scene_name, frame_id, txt_path, img_path, valid_rgb_pts, valid_pixels):
    """BBox 내부 포인트 추출 및 결과 이미지를 저장합니다."""
    img = cv2.imread(img_path)
    if img is None:
        print(f"[{scene_name}_{frame_id}] 이미지를 찾을 수 없어 건너뜁니다.")
        return

    # 배경 라이다 점 그리기 (옅은 회색)
    for px in valid_pixels:
        cv2.circle(img, (px[0], px[1]), 1, (200, 200, 200), -1)

    extracted_people_points = []

    # YOLO 박스 결과 읽기
    with open(txt_path, 'r') as f:
        lines = f.readlines()
        for idx, line in enumerate(lines):
            vals = line.strip().split()
            if not vals: continue
            
            xmin, ymin, xmax, ymax = map(int, vals[:4])
            
            # 박스 내부 필터링
            # 박스 내부 필터링 (2D)
            u, v = valid_pixels[:, 0], valid_pixels[:, 1]
            in_box_mask = (u >= xmin) & (u <= xmax) & (v >= ymin) & (v <= ymax)
            
            # 박스 안에 들어온 모든 3D 점과 2D 픽셀
            person_3d_pts = valid_rgb_pts[in_box_mask]
            person_pixels = valid_pixels[in_box_mask]
            
            # --- 🌟 거리 필터링 제거: 들어온 점을 전부 다 '사람'으로 취급 ---
            if len(person_3d_pts) > 0:
                extracted_people_points.append(person_3d_pts)
                
                # 시각화 (박스=빨간색, 박스 안의 모든 라이다 점=초록색)
                cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2)
                for px in person_pixels:
                    cv2.circle(img, (px[0], px[1]), 2, (0, 255, 0), -1)

    # 결과물 저장
    save_path = os.path.join(OUTPUT_DIR, f"{scene_name}_{frame_id}.jpg")
    cv2.imwrite(save_path, img)


if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("캘리브레이션 파라미터 로드 중...")
    T_lower2upper, T_upper2rgb, img_params = load_calibration_params()
    
    txt_files = [f for f in os.listdir(YOLO_TXT_DIR) if f.endswith('.txt')]
    total_files = len(txt_files)
    
    print(f"총 {total_files}개의 프레임을 처리합니다...\n")

    for i, txt_file in enumerate(txt_files):
        # 파일명에서 씬 이름과 프레임 번호 분리 (JRDB 프레임 번호는 무조건 6자리)
        # 예: 'svl-meeting-gates-2-2019-04-08_1_000000.txt'
        base_name = txt_file.replace('.txt', '')
        frame_id = base_name[-6:]                # 뒤에서 6글자 (000000)
        scene_name = base_name[:-7]              # 뒤에서 7글자 이전까지 (svl-meeting-gates...)
        
        # 파일 전체 경로 완성
        txt_path = os.path.join(YOLO_TXT_DIR, txt_file)
        upper_pcd_path = os.path.join(UPPER_PCD_BASE, f"{scene_name}_{frame_id}.pcd")
        lower_pcd_path = os.path.join(LOWER_PCD_BASE, f"{scene_name}_{frame_id}.pcd")
        img_path = os.path.join(IMAGE_BASE, f"{scene_name}_{frame_id}.jpg")

        # 1. 투영 (PCD -> 2D 픽셀)
        valid_rgb_pts, valid_pixels = process_lidar_points(
            upper_pcd_path, lower_pcd_path, T_lower2upper, T_upper2rgb, img_params
        )

        if valid_rgb_pts is None:
            print(f"[{i+1}/{total_files}] ⚠️ 라이다 파일이 누락되어 건너뜁니다: {scene_name}_{frame_id}")
            continue

        # 2. 박스 매칭 및 저장
        extract_and_visualize(scene_name, frame_id, txt_path, img_path, valid_rgb_pts, valid_pixels)
        
        print(f"[{i+1}/{total_files}] ✅ 완료: {scene_name}_{frame_id}")

    print(f"\n🎉 모든 데이터 처리가 끝났습니다! 결과는 '{OUTPUT_DIR}' 폴더를 확인하세요.")