import cv2
import numpy as np
import os
import glob


def get_timestamp_from_path(filepath):
    """
    파일명에서 확장자를 제외한 타임스탬프 숫자 추출
    """
    basename = os.path.basename(filepath)
    filename_without_ext = os.path.splitext(basename)[0]
    return int(filename_without_ext)


def safe_imwrite(path, image):
    """
    한글 경로에서도 비교적 안전하게 이미지 저장
    """
    ext = os.path.splitext(path)[1]

    if ext == "":
        ext = ".jpg"
        path = path + ext

    success, encoded_img = cv2.imencode(ext, image)

    if not success:
        return False

    encoded_img.tofile(path)
    return os.path.exists(path)


def create_single_fisheye_unwrap_maps(config, out_w, out_h, img_w, img_h,
                                      yaw_fov_deg=180.0,
                                      pitch_fov_deg=120.0):
    """
    하나의 fisheye 이미지를 직사각형 형태로 펼치기 위한 remap 테이블 생성.

    출력 좌표:
        x 방향: 좌우 시야각 yaw
        y 방향: 위아래 시야각 pitch
    """

    K = np.array([
        [config['intrinsic'][0], 0, config['intrinsic'][2]],
        [0, config['intrinsic'][1], config['intrinsic'][3]],
        [0, 0, 1]
    ], dtype=np.float32)

    D = np.array(config['distortion'], dtype=np.float32)

    yaw_min = -np.deg2rad(yaw_fov_deg) / 2.0
    yaw_max =  np.deg2rad(yaw_fov_deg) / 2.0

    pitch_min = -np.deg2rad(pitch_fov_deg) / 2.0
    pitch_max =  np.deg2rad(pitch_fov_deg) / 2.0

    yaw = np.linspace(yaw_min, yaw_max, out_w, endpoint=True)
    pitch = np.linspace(pitch_min, pitch_max, out_h, endpoint=True)

    yaw_g, pitch_g = np.meshgrid(yaw, pitch)

    # OpenCV camera frame 기준:
    # x: 오른쪽
    # y: 아래쪽
    # z: 정면
    x = np.cos(pitch_g) * np.sin(yaw_g)
    y = np.sin(pitch_g)
    z = np.cos(pitch_g) * np.cos(yaw_g)

    points_3d = np.stack([x, y, z], axis=-1).reshape(-1, 1, 3).astype(np.float32)

    img_points, _ = cv2.fisheye.projectPoints(
        points_3d,
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        K,
        D
    )

    map_x = img_points[:, 0, 0].reshape(out_h, out_w).astype(np.float32)
    map_y = img_points[:, 0, 1].reshape(out_h, out_w).astype(np.float32)

    valid_mask = (
        (map_x >= 0) & (map_x < img_w - 1) &
        (map_y >= 0) & (map_y < img_h - 1) &
        (z > 0)
    ).astype(np.uint8)

    return map_x, map_y, valid_mask


def unwrap_single_image(img, map_x, map_y, valid_mask):
    """
    fisheye 이미지를 펼치고, 유효 영역 밖은 검정 처리
    """
    unwrapped = cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    unwrapped[valid_mask == 0] = 0
    return unwrapped


def crop_valid_vertical_region(image, valid_mask, row_thresh=0.02, margin=5):
    """
    위아래 검은 영역만 crop.
    좌우는 cam0/cam1의 크기 일관성을 위해 유지.

    반환:
        cropped image
        cropped mask
        top
        bottom
    """
    row_ratio = valid_mask.mean(axis=1)
    valid_rows = np.where(row_ratio > row_thresh)[0]

    if len(valid_rows) == 0:
        return image, valid_mask, 0, image.shape[0] - 1

    top = max(valid_rows[0] - margin, 0)
    bottom = min(valid_rows[-1] + margin, image.shape[0] - 1)

    return image[top:bottom + 1], valid_mask[top:bottom + 1], top, bottom


def make_side_by_side_panorama(img0, img1,
                               map0_x, map0_y, mask0,
                               map1_x, map1_y, mask1,
                               crop_vertical=True):
    """
    cam0와 cam1을 각각 독립적으로 펼친 뒤 좌우로 단순 연결.
    블렌딩 없음.
    두 이미지의 공간적 연결 시도 없음.

    LiDAR 투영을 위해 cam0/cam1 각각의 crop_top 정보를 같이 반환한다.
    """

    unwrap0 = unwrap_single_image(img0, map0_x, map0_y, mask0)
    unwrap1 = unwrap_single_image(img1, map1_x, map1_y, mask1)

    final_mask0 = mask0.copy()
    final_mask1 = mask1.copy()

    # crop을 하지 않는 경우 기본값
    top0, bottom0 = 0, unwrap0.shape[0] - 1
    top1, bottom1 = 0, unwrap1.shape[0] - 1

    if crop_vertical:
        unwrap0, final_mask0, top0, bottom0 = crop_valid_vertical_region(
            unwrap0, final_mask0, row_thresh=0.02, margin=5
        )
        unwrap1, final_mask1, top1, bottom1 = crop_valid_vertical_region(
            unwrap1, final_mask1, row_thresh=0.02, margin=5
        )

        # 두 이미지 높이가 다르면 작은 높이에 맞춤
        min_h = min(unwrap0.shape[0], unwrap1.shape[0])

        unwrap0 = unwrap0[:min_h]
        unwrap1 = unwrap1[:min_h]
        final_mask0 = final_mask0[:min_h]
        final_mask1 = final_mask1[:min_h]
    else:
        min_h = min(unwrap0.shape[0], unwrap1.shape[0])

        unwrap0 = unwrap0[:min_h]
        unwrap1 = unwrap1[:min_h]
        final_mask0 = final_mask0[:min_h]
        final_mask1 = final_mask1[:min_h]

    side_by_side = np.hstack([unwrap0, unwrap1])
    combined_mask = np.hstack([final_mask0, final_mask1])

    crop_info = {
        "cam0_crop_top": top0,
        "cam0_crop_bottom": bottom0,
        "cam1_crop_top": top1,
        "cam1_crop_bottom": bottom1,
        "crop_min_h": min_h
    }

    return side_by_side, combined_mask, crop_info


def main():
    # ---------------- 카메라 설정 ----------------
    cam0_config = {
        'camera_pose': [
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1
        ],
        'intrinsic': [
            965.90877944670967,
            965.97471560145709,
            1999.094729352269,
            1492.228296927573
        ],
        'distortion': [
            -0.03306199681585157,
            0.0047174528175672322,
            -0.00507784114571482,
            0.00089811741537667992
        ]
    }

    cam1_config = {
        'camera_pose': [
            -0.99996716046216128, 0.0022443265198163749, 0.0077872328663178116, 0.00066739985531416232,
             0.0019384446072048811, 0.99923469233626983, -0.03906753209692674, -0.001925535560383022,
            -0.0078689535356748774, -0.039051154017673423, -0.99920622843342044, -0.10327724585099531,
             0, 0, 0, 1
        ],
        'intrinsic': [
            969.73113540017061,
            968.31457975362196,
            1984.415193052632,
            1505.5329016480209
        ],
        'distortion': [
            -0.035216226015143043,
            0.0018545308431676571,
            -0.0016414704267239319,
            7.4939302041152216E-05
        ]
    }

    # ---------------- 펼친 이미지 크기 ----------------
    # 최종 저장 이미지는 unwrap_w * 2 x unwrap_h 정도가 됨
    unwrap_w = 4000
    unwrap_h = 3000

    # fisheye에서 사용할 시야각
    yaw_fov_deg = 180.0
    pitch_fov_deg = 120.0

    # ---------------- 경로 설정 ----------------
    cam0_dir = '/home/a/deepinsight/data/260402/e8-7_3층2_2026-04-02-135058/images_cam0'
    cam1_dir = '/home/a/deepinsight/data/260402/e8-7_3층2_2026-04-02-135058/images_cam1'

    output_dir = '/home/a/yolo/dataset/stitched_image/e8-7_3층2_2026-04-02-135058'
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"[INFO] 실제 저장 폴더: {output_dir}")

    # ---------------- 파일 목록 ----------------
    cam0_files = glob.glob(os.path.join(cam0_dir, '*.jpg'))
    cam1_files = glob.glob(os.path.join(cam1_dir, '*.jpg'))

    if not cam0_files or not cam1_files:
        print("이미지 파일을 찾을 수 없습니다. 폴더 경로를 확인해주세요.")
        return

    cam0_files = sorted(cam0_files)
    cam1_files = sorted(cam1_files)

    # ---------------- 샘플 이미지 크기 확인 ----------------
    sample0 = cv2.imread(cam0_files[0])
    sample1 = cv2.imread(cam1_files[0])

    if sample0 is None or sample1 is None:
        print("샘플 이미지 로드 실패")
        return

    h0, w0 = sample0.shape[:2]
    h1, w1 = sample1.shape[:2]

    print(f"[INFO] cam0 image size: {w0} x {h0}")
    print(f"[INFO] cam1 image size: {w1} x {h1}")

    # ---------------- 카메라별 펼침 map 생성 ----------------
    print("[INFO] cam0/cam1 독립 unwrap map 생성 중...")

    map0_x, map0_y, mask0 = create_single_fisheye_unwrap_maps(
        cam0_config,
        unwrap_w,
        unwrap_h,
        w0,
        h0,
        yaw_fov_deg=yaw_fov_deg,
        pitch_fov_deg=pitch_fov_deg
    )

    map1_x, map1_y, mask1 = create_single_fisheye_unwrap_maps(
        cam1_config,
        unwrap_w,
        unwrap_h,
        w1,
        h1,
        yaw_fov_deg=yaw_fov_deg,
        pitch_fov_deg=pitch_fov_deg
    )

    # ---------------- cam1 timestamp dictionary ----------------
    cam1_dict = {get_timestamp_from_path(f): f for f in cam1_files}
    cam1_timestamps = list(cam1_dict.keys())

    print(f"cam0에 {len(cam0_files)}개, cam1에 {len(cam1_files)}개의 파일이 있습니다.")
    print("[INFO] cam0/cam1을 각각 펼친 뒤 좌우로 단순 연결합니다.")

    saved_count = 0
    failed_count = 0

    for cam0_path in cam0_files:
        ts0 = get_timestamp_from_path(cam0_path)

        closest_ts1 = min(cam1_timestamps, key=lambda x: abs(x - ts0))
        cam1_path = cam1_dict[closest_ts1]
        time_diff = abs(ts0 - closest_ts1)

        base_name = str(ts0)
        print(f"[{base_name}] 매칭 중... 시간 차이: {time_diff}", end=" ")

        img0 = cv2.imread(cam0_path)
        img1 = cv2.imread(cam1_path)

        if img0 is None or img1 is None:
            print("-> 실패! 이미지 로드 오류")
            failed_count += 1
            continue

        final_img, final_mask, crop_info = make_side_by_side_panorama(
            img0,
            img1,
            map0_x,
            map0_y,
            mask0,
            map1_x,
            map1_y,
            mask1,
            crop_vertical=True
        )

        if final_img is None or final_img.size == 0:
            print("-> 실패! final_img가 비어 있음")
            failed_count += 1
            continue

        save_path = os.path.join(output_dir, f"e8-7_3층2_2026-04-02-135058_{base_name}.jpg")
        ok = safe_imwrite(save_path, final_img)

        # 나중에 LiDAR 투영할 때 사용할 수 있도록 metadata 저장
        # 특히 cam0_crop_top, cam1_crop_top이 중요함.
        meta_path = os.path.join(output_dir, f"{base_name}_meta.npz")
        np.savez(
            meta_path,
            mode="side_by_side_unwrap",

            # unwrap 기본 정보
            unwrap_w=np.array(unwrap_w, dtype=np.int32),
            unwrap_h=np.array(unwrap_h, dtype=np.int32),
            final_w=np.array(final_img.shape[1], dtype=np.int32),
            final_h=np.array(final_img.shape[0], dtype=np.int32),

            # unwrap projection에 필요한 FOV
            yaw_fov_deg=np.array(yaw_fov_deg, dtype=np.float32),
            pitch_fov_deg=np.array(pitch_fov_deg, dtype=np.float32),

            # cam1은 최종 이미지에서 오른쪽에 붙으므로 x offset 필요
            cam1_x_offset=np.array(unwrap_w, dtype=np.int32),

            # LiDAR 투영 시 v 좌표 보정에 필요한 crop 정보
            cam0_crop_top=np.array(crop_info["cam0_crop_top"], dtype=np.int32),
            cam0_crop_bottom=np.array(crop_info["cam0_crop_bottom"], dtype=np.int32),
            cam1_crop_top=np.array(crop_info["cam1_crop_top"], dtype=np.int32),
            cam1_crop_bottom=np.array(crop_info["cam1_crop_bottom"], dtype=np.int32),
            crop_min_h=np.array(crop_info["crop_min_h"], dtype=np.int32)
        )

        if ok:
            print(f"-> 저장 완료 {final_img.shape[1]} x {final_img.shape[0]}")
            print(
                f"   meta 저장: cam0_top={crop_info['cam0_crop_top']}, "
                f"cam1_top={crop_info['cam1_crop_top']}, "
                f"final_h={final_img.shape[0]}"
            )
            saved_count += 1
        else:
            print("-> 저장 실패")
            failed_count += 1

    saved_files = glob.glob(os.path.join(output_dir, "*.jpg"))

    print("\n모든 작업이 완료되었습니다.")
    print(f"결과물 폴더: {output_dir}")
    print(f"저장 성공 개수: {saved_count}")
    print(f"저장 실패 개수: {failed_count}")
    print(f"폴더 내 jpg 개수: {len(saved_files)}")


if __name__ == "__main__":
    main()
