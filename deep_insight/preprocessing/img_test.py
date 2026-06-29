import cv2
import numpy as np

def create_panorama_maps(config, pano_w, pano_h):
    """
    Equirectangular(파노라마) 좌표계를 어안 이미지 좌표계로 매핑하는 테이블 생성
    (90도 회전 및 상하 반전 로직 포함)
    """
    crop_h = 15
    crop_v = 25
    
    theta_start = np.radians(crop_h)
    theta_end = 2 * np.pi - np.radians(crop_h)
    phi_start = np.pi - np.radians(crop_v)
    phi_end = np.radians(crop_v)
    
    # 1. 파노라마 그리드 생성
    theta = np.linspace(theta_start, theta_end, pano_w)  # 0 ~ 2pi (경도)
    
    # [상하 반전] phi를 pi에서 0으로 생성하여 위아래를 뒤집음
    phi = np.linspace(phi_start, phi_end, pano_h)        # pi ~ 0 (위도)
    
    theta_g, phi_g = np.meshgrid(theta, phi)

    # 2. 파노라마 좌표를 3D 구면 좌표계 벡터로 변환
    # [90도 회전] theta_g - np.pi 뒤에 - np.pi/2 를 추가하여 정면 방향을 90도 이동
    # '검은 옷 입은 사람'의 위치에 따라 + np.pi/2 또는 - np.pi/2로 미세 조정 가능합니다.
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
        rotated_points_res, 
        np.zeros(3, dtype=np.float32), 
        np.zeros(3, dtype=np.float32), 
        K, D
    )
    
    map_x = img_points[:, 0, 0].reshape(pano_h, pano_w).astype(np.float32)
    map_y = img_points[:, 0, 1].reshape(pano_h, pano_w).astype(np.float32)
    
    # 6. 유효 영역 마스크 (카메라 앞쪽 포인트만)
    z_in_cam = rotated_points[:, 2].reshape(pano_h, pano_w)
    mask = (z_in_cam > 0).astype(np.uint8)
    
    return map_x, map_y, mask

def main():
    # 설정 데이터 (기존과 동일)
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

    img0 = cv2.imread('deep_insight/outputs/cam0_1775627734020138.jpg')
    img1 = cv2.imread('deep_insight/outputs/cam1_1775627734020121.jpg')
    
    if img0 is None or img1 is None: return

    pano_w, pano_h = 8000, 3000

    # 맵 생성 (여기서 90도 회전과 반전이 적용됨)
    map0_x, map0_y, mask0 = create_panorama_maps(cam0_config, pano_w, pano_h)
    map1_x, map1_y, mask1 = create_panorama_maps(cam1_config, pano_w, pano_h)

    # 투영
    res0 = cv2.remap(img0, map0_x, map0_y, cv2.INTER_LINEAR)
    res1 = cv2.remap(img1, map1_x, map1_y, cv2.INTER_LINEAR)

    # 병합
    mask0 = mask0.astype(np.float32)[:, :, np.newaxis]
    mask1 = mask1.astype(np.float32)[:, :, np.newaxis]
    combined_mask = mask0 + mask1
    combined_mask[combined_mask == 0] = 1
    
    final_pano = (res0.astype(np.float32) * mask0 + res1.astype(np.float32) * mask1) / combined_mask
    final_pano = final_pano.astype(np.uint8)

    cv2.imwrite('deep_insight/outputs/img_1775627734020138.jpg', final_pano)
    print("수정 완료! 'img_1775627734020138.jpg'를 확인하세요.")

if __name__ == "__main__":
    main()