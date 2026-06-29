import cv2
import numpy as np
import os
import glob

def create_panorama_maps(config, pano_w, pano_h):
    """
    Equirectangular(파노라마) 좌표계를 어안 이미지 좌표계로 매핑하는 테이블 생성
    """
    # 1. 파노라마 그리드 생성
    theta = np.linspace(0, 2 * np.pi, pano_w)
    phi = np.linspace(np.pi, 0, pano_h)
    theta_g, phi_g = np.meshgrid(theta, phi)

    # 2. 파노라마 좌표를 3D 구면 좌표계 벡터로 변환 (90도 회전 포함)
    yaw_shift = +np.pi / 2 
    vx = np.sin(phi_g) * np.sin(theta_g - np.pi + yaw_shift)
    vy = np.cos(phi_g)
    vz = np.sin(phi_g) * np.cos(theta_g - np.pi + yaw_shift)
    points_3d = np.stack((vx, vy, vz), axis=-1).reshape(-1, 3).astype(np.float32)

    # 3. 카메라 파라미터 설정
    K = np.array([
        [config['intrinsic'][0], 0, config['intrinsic'][2]],
        [0, config['intrinsic'][1], config['intrinsic'][3]],
        [0, 0, 1]
    ], dtype=np.float32)
    D = np.array(config['distortion'], dtype=np.float32)
    
    # 4. Camera Pose 행렬 처리
    pose = np.array(config['camera_pose']).reshape(4, 4)
    R = pose[:3, :3].astype(np.float32)
    t = pose[:3, 3].astype(np.float32)

    R_inv = R.T
    t_inv = -R_inv @ t
    rotated_points = (points_3d @ R_inv.T) + t_inv
    
    # 5. OpenCV fisheye 투영
    rotated_points_res = rotated_points.reshape(-1, 1, 3)
    img_points, _ = cv2.fisheye.projectPoints(
        rotated_points_res, np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32), K, D
    )
    
    map_x = img_points[:, 0, 0].reshape(pano_h, pano_w).astype(np.float32)
    map_y = img_points[:, 0, 1].reshape(pano_h, pano_w).astype(np.float32)
    
    # 6. 유효 영역 마스크
    z_in_cam = rotated_points[:, 2].reshape(pano_h, pano_w)
    mask = (z_in_cam > 0).astype(np.uint8)
    
    return map_x, map_y, mask

def get_timestamp_from_path(filepath):
    """파일명에서 확장자를 제외한 타임스탬프 숫자를 추출합니다."""
    basename = os.path.basename(filepath)
    filename_without_ext = os.path.splitext(basename)[0]
    return int(filename_without_ext)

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

    pano_w, pano_h = 8000, 3000

    print("초기 설정: 파노라마 매핑 테이블 생성 중...")
    map0_x, map0_y, mask0 = create_panorama_maps(cam0_config, pano_w, pano_h)
    map1_x, map1_y, mask1 = create_panorama_maps(cam1_config, pano_w, pano_h)

    mask0_f = mask0.astype(np.float32)[:, :, np.newaxis]
    mask1_f = mask1.astype(np.float32)[:, :, np.newaxis]
    combined_mask = mask0_f + mask1_f
    combined_mask[combined_mask == 0] = 1

    # --- 폴더 경로 설정 (실제 경로에 맞게 수정하세요) ---
    cam0_dir = '/home/a/deepinsight/data/N14_2026-03-19-160418/images_cam0'
    cam1_dir = '/home/a/deepinsight/data/N14_2026-03-19-160418/images_cam1'
    output_dir = './dataset/outputs/N14_2026-03-19-160418'
    os.makedirs(output_dir, exist_ok=True)

    # 1. 양쪽 폴더의 파일 목록 가져오기
    cam0_files = glob.glob(os.path.join(cam0_dir, '*.jpg'))
    cam1_files = glob.glob(os.path.join(cam1_dir, '*.jpg'))

    if not cam0_files or not cam1_files:
        print("이미지 파일을 찾을 수 없습니다. 폴더 경로를 확인해주세요.")
        return

    # 2. cam1의 파일들을 타임스탬프 기준으로 딕셔너리로 구성
    cam1_dict = {get_timestamp_from_path(f): f for f in cam1_files}
    cam1_timestamps = list(cam1_dict.keys())

    print(f"cam0에 {len(cam0_files)}개, cam1에 {len(cam1_files)}개의 파일이 있습니다. 매칭 및 변환을 시작합니다.")

    # 3. cam0 기준으로 가장 가까운 시간의 cam1 파일 매칭
    for cam0_path in sorted(cam0_files):
        ts0 = get_timestamp_from_path(cam0_path)
        
        # 가장 타임스탬프 차이가 적은 cam1 파일 찾기
        closest_ts1 = min(cam1_timestamps, key=lambda x: abs(x - ts0))
        cam1_path = cam1_dict[closest_ts1]
        
        time_diff = abs(ts0 - closest_ts1)
        
        # 저장할 파일 이름 (기준이 되는 cam0의 타임스탬프 사용)
        base_name = str(ts0)
        print(f"[{base_name}] 매칭 중... (시간 차이: {time_diff})", end=" ")

        # 이미지 읽기
        img0 = cv2.imread(cam0_path)
        img1 = cv2.imread(cam1_path)
        
        if img0 is None or img1 is None:
            print("-> 실패! (이미지 로드 오류)")
            continue

        # 투영 및 병합
        res0 = cv2.remap(img0, map0_x, map0_y, cv2.INTER_LINEAR)
        res1 = cv2.remap(img1, map1_x, map1_y, cv2.INTER_LINEAR)

        final_pano = (res0.astype(np.float32) * mask0_f + res1.astype(np.float32) * mask1_f) / combined_mask
        final_pano = final_pano.astype(np.uint8)

        # 결과 저장
        save_path = os.path.join(output_dir, f"N14_2026-03-19-160418_{base_name}.jpg")
        cv2.imwrite(save_path, final_pano)
        print("-> 완료")

    print(f"\n모든 작업이 완료되었습니다! 결과물은 '{output_dir}' 폴더에 저장되었습니다.")

if __name__ == "__main__":
    main()