import os
import glob
import yaml
import cv2
import numpy as np
import open3d as o3d


# =========================
# 경로 설정
# =========================
TXT_DIR = "runs/detect/val_result/val_0317_2001/labels"  # YOLO txt
STITCHED_IMAGE_DIR = "dataset/images/val"  # stitched image png/jpg

UPPER_PCD_BASE = "dataset/pointclouds/upper_velodyne"
LOWER_PCD_BASE = "dataset/pointclouds/lower_velodyne"

LIDARS_YAML = "dataset/calibration/lidars.yaml"
CAMERAS_YAML = "dataset/calibration/cameras.yaml"
DEFAULTS_YAML = "dataset/calibration/defaults.yaml"

OUT_DIR = "runs/detect/val_result/val_0317_2001/lidar2stitchedimg"

# YOLO txt 형식:
# 1) "xyxy"  : xmin ymin xmax ymax [conf] [cls]
# 2) "xywhn" : cls xc yc w h  (normalized)
YOLO_FORMAT = "xyxy"

# stitched에 사용하는 카메라 순서
CAM_ORDER = [6, 8, 0, 2, 4]

# 점 그리기
POINT_RADIUS = 1

# 카메라별 표시 색상(BGR)
CAM_COLORS = {
    6: (255, 0, 0),      # blue
    8: (0, 255, 255),    # yellow
    0: (0, 255, 0),      # green
    2: (0, 0, 255),      # red
    4: (255, 0, 255),    # magenta
}


# =========================
# 유틸
# =========================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def sort_key(path):
    name = os.path.splitext(os.path.basename(path))[0]
    nums = ''.join(ch for ch in name if ch.isdigit())
    return int(nums) if nums else 0


def find_matching_file(base_name, img_dir):
    exts = ["png", "jpg", "jpeg", "bmp"]
    for ext in exts:
        p = os.path.join(img_dir, f"{base_name}.{ext}")
        if os.path.exists(p):
            return p
    return None


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# =========================
# Calibration 로드
# =========================
def load_calibration_params():
    with open(LIDARS_YAML, 'r') as f:
        lidars_data = yaml.safe_load(f)
    with open(DEFAULTS_YAML, 'r') as f:
        defaults_data = yaml.safe_load(f)
    with open(CAMERAS_YAML, 'r') as f:
        cameras_data = yaml.safe_load(f)

    # lower -> upper
    T_lower2upper = np.array(lidars_data['lidar']['lower2upper'], dtype=np.float32)

    # upper lidar -> rgb360(occam) frame
    t_upper2rgb = defaults_data['calibrated']['lidar_upper_to_rgb']['translation']
    r_upper2rgb = defaults_data['calibrated']['lidar_upper_to_rgb']['rotation']

    T_upper2rgb = np.eye(4, dtype=np.float32)
    theta_z = float(r_upper2rgb[2])

    T_upper2rgb[0, 0] = np.cos(theta_z)
    T_upper2rgb[0, 1] = -np.sin(theta_z)
    T_upper2rgb[1, 0] = np.sin(theta_z)
    T_upper2rgb[1, 1] = np.cos(theta_z)
    T_upper2rgb[:3, 3] = np.array(t_upper2rgb, dtype=np.float32)

    # JRDB upper row cameras = 0,2,4,6,8
    upper_row_ids = [0, 2, 4, 6, 8]

    fy_list = []
    cy_list = []
    h_list = []

    for sid in upper_row_ids:
        K = np.array(lidars_data[f'sensor_{sid}']['undistorted_img_K'], dtype=np.float32)
        fy_list.append(K[1, 1])
        cy_list.append(K[1, 2])

        cam_h = int(cameras_data['cameras'][f'sensor_{sid}']['height'])
        h_list.append(cam_h)

    img_params = {
        'width': int(defaults_data['image']['width']),      # 3760
        'height': int(defaults_data['image']['height']),    # 480
        'offset_u': int(defaults_data['image']['stitched_image_offset']),  # 1880
        'f_hat': float(np.median(fy_list)),
        'y0_hat': float(np.median(cy_list)),
        'h_hat': float(np.median(h_list)),
    }

    return T_lower2upper, T_upper2rgb, img_params


# =========================
# Point cloud 로드 + 병합
# =========================
def load_and_merge_lidar_points(upper_pcd_path, lower_pcd_path, T_lower2upper):
    merged_list = []

    if os.path.exists(upper_pcd_path):
        upper_pcd = o3d.io.read_point_cloud(upper_pcd_path)
        upper_pts = np.asarray(upper_pcd.points, dtype=np.float32)
        if len(upper_pts) > 0:
            merged_list.append(upper_pts)

    if os.path.exists(lower_pcd_path):
        lower_pcd = o3d.io.read_point_cloud(lower_pcd_path)
        lower_pts = np.asarray(lower_pcd.points, dtype=np.float32)
        if len(lower_pts) > 0:
            ones = np.ones((lower_pts.shape[0], 1), dtype=np.float32)
            lower_h = np.hstack([lower_pts, ones])  # (N,4)
            lower_in_upper = (T_lower2upper @ lower_h.T).T[:, :3]
            merged_list.append(lower_in_upper)

    if len(merged_list) == 0:
        return None

    merged_pts = np.vstack(merged_list)
    return merged_pts


# =========================
# LiDAR -> 각 카메라 -> stitched
# =========================
def process_lidar_points(points_upper, T_upper2rgb, img_p):
    """
    JRDB 공식 문서의 cylindrical projection 식으로 stitched image 좌표를 계산
    입력:
        points_upper: (N,3), upper lidar 기준 xyz
    출력:
        valid_rgb_pts: (M,3)  # rgb360 기준 3D 점
        valid_pixels:  (M,2)  # stitched image 픽셀
    """
    if points_upper is None or len(points_upper) == 0:
        return None, None

    ones = np.ones((points_upper.shape[0], 1), dtype=np.float32)
    merged_homo = np.hstack((points_upper, ones))
    rgb_pts = (T_upper2rgb @ merged_homo.T).T[:, :3]

    X = rgb_pts[:, 0]
    Y = rgb_pts[:, 1]
    Z = rgb_pts[:, 2]

    # horizontal angle
    theta = np.arctan2(X, Z)

    # u = W * ((theta + pi) / (2pi))
    u = img_p['width'] * ((theta + np.pi) / (2.0 * np.pi))

    # Z' = sec(theta) * Z = Z / cos(theta)
    cos_theta = np.cos(theta)
    valid_cos = np.abs(cos_theta) > 1e-6

    Z_prime = np.full_like(Z, np.nan, dtype=np.float32)
    Z_prime[valid_cos] = Z[valid_cos] / cos_theta[valid_cos]

    # v = f_hat * Y / Z' + (y0_hat / h_hat) * H
    v = (img_p['f_hat'] * (Y / Z_prime)) + ((img_p['y0_hat'] / img_p['h_hat']) * img_p['height'])

    u = np.round(u).astype(np.int32)
    v = np.round(v).astype(np.int32)

    # 가로는 wrap
    u = u % img_p['width']

    valid_mask = (
        np.isfinite(Z_prime) &
        (Z_prime > 0.1) &
        (v >= 0) &
        (v < img_p['height'])
    )

    valid_rgb_pts = rgb_pts[valid_mask]
    valid_pixels = np.column_stack((u[valid_mask], v[valid_mask]))

    return valid_rgb_pts, valid_pixels

# =========================
# YOLO txt 읽기
# =========================
def read_boxes(txt_path, img_shape, yolo_format="xyxy"):
    boxes = []
    if not os.path.exists(txt_path):
        return boxes

    H, W = img_shape[:2]

    with open(txt_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) == 0:
            continue

        if yolo_format == "xyxy":
            # xmin ymin xmax ymax conf class
            if len(parts) < 6:
                continue

            xmin = int(float(parts[0]))
            ymin = int(float(parts[1]))
            xmax = int(float(parts[2]))
            ymax = int(float(parts[3]))
            conf = float(parts[4])
            cls_id = int(float(parts[5]))

        elif yolo_format == "xywhn":
            # cls xc yc w h
            if len(parts) < 5:
                continue

            cls_id = int(float(parts[0]))
            xc = float(parts[1])
            yc = float(parts[2])
            bw = float(parts[3])
            bh = float(parts[4])

            xmin = int((xc - bw / 2) * W)
            ymin = int((yc - bh / 2) * H)
            xmax = int((xc + bw / 2) * W)
            ymax = int((yc + bh / 2) * H)
            conf = 1.0

        else:
            raise ValueError(f"Unsupported YOLO_FORMAT: {yolo_format}")

        xmin = max(0, min(W - 1, xmin))
        ymin = max(0, min(H - 1, ymin))
        xmax = max(0, min(W - 1, xmax))
        ymax = max(0, min(H - 1, ymax))

        if xmax <= xmin or ymax <= ymin:
            continue

        boxes.append({
            "bbox": (xmin, ymin, xmax, ymax),
            "conf": conf,
            "cls_id": cls_id,
        })

    return boxes


# =========================
# 시각화
# =========================
def draw_points_on_stitched_image(
    stitched_img,
    valid_pixels_stitched,
    boxes=None,
    point_ids_in_boxes=None,
):
    vis = stitched_img.copy()

    # 전체 점 찍기
    for px, py in valid_pixels_stitched:
        cv2.circle(vis, (int(px), int(py)), POINT_RADIUS, (255, 255, 0), -1)

    # 박스 + 라벨
    if boxes is not None:
        for box_info in boxes:
            x1, y1, x2, y2 = box_info["bbox"]
            conf = box_info["conf"]
            cls_id = box_info["cls_id"]

            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(
                vis,
                f"cls={cls_id} conf={conf:.2f}",
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                1,
                cv2.LINE_AA
            )

    # 박스 안 점은 초록색
    if point_ids_in_boxes is not None and len(point_ids_in_boxes) > 0:
        for idx in point_ids_in_boxes:
            px, py = valid_pixels_stitched[idx]
            cv2.circle(vis, (int(px), int(py)), POINT_RADIUS + 1, (0, 255, 0), -1)

    return vis


def extract_points_inside_boxes(valid_pixels_stitched, boxes):
    if valid_pixels_stitched is None or boxes is None or len(boxes) == 0:
        return np.array([], dtype=np.int32)

    selected = []
    px = valid_pixels_stitched[:, 0]
    py = valid_pixels_stitched[:, 1]

    for box_info in boxes:
        x1, y1, x2, y2 = box_info["bbox"]
        in_box = (px >= x1) & (px <= x2) & (py >= y1) & (py <= y2)
        idxs = np.where(in_box)[0]
        if len(idxs) > 0:
            selected.append(idxs)

    if len(selected) == 0:
        return np.array([], dtype=np.int32)

    selected = np.unique(np.concatenate(selected))
    return selected


# =========================
# 저장
# =========================
def save_points_npz(out_npz_path, points_3d, pixels_stitched):
    np.savez_compressed(
        out_npz_path,
        points_3d=points_3d,
        pixels_stitched=pixels_stitched,
    )

# =========================
# main
# =========================
def main():
    ensure_dir(OUT_DIR)

    T_lower2upper, T_upper2rgb, img_params = load_calibration_params()

    txt_files = sorted(glob.glob(os.path.join(TXT_DIR, "*.txt")), key=sort_key)
    if len(txt_files) == 0:
        print(f"[WARN] No txt files found in: {TXT_DIR}")

    for txt_path in txt_files:
        base_name = os.path.splitext(os.path.basename(txt_path))[0]

        stitched_img_path = find_matching_file(base_name, STITCHED_IMAGE_DIR)
        if stitched_img_path is None:
            print(f"[SKIP] stitched image not found for: {base_name}")
            continue

        stitched_img = cv2.imread(stitched_img_path)
        if stitched_img is None:
            print(f"[SKIP] failed to read image: {stitched_img_path}")
            continue

        upper_pcd_path = os.path.join(UPPER_PCD_BASE, f"{base_name}.pcd")
        lower_pcd_path = os.path.join(LOWER_PCD_BASE, f"{base_name}.pcd")

        points_upper = load_and_merge_lidar_points(upper_pcd_path, lower_pcd_path, T_lower2upper)
        if points_upper is None:
            print(f"[SKIP] no lidar points: {base_name}")
            continue

        valid_points_3d, valid_pixels_stitched = process_lidar_points(
            points_upper, T_upper2rgb, img_params
        )

        if valid_points_3d is None:
            print(f"[SKIP] no projected points: {base_name}")
            continue

        boxes = read_boxes(txt_path, stitched_img.shape, yolo_format=YOLO_FORMAT)
        point_ids_in_boxes = extract_points_inside_boxes(valid_pixels_stitched, boxes)

        vis = draw_points_on_stitched_image(
            stitched_img=stitched_img,
            valid_pixels_stitched=valid_pixels_stitched,
            boxes=boxes,
            point_ids_in_boxes=point_ids_in_boxes,
        )

        out_img_path = os.path.join(OUT_DIR, f"{base_name}_overlay.png")
        cv2.imwrite(out_img_path, vis)

        out_npz_path = os.path.join(OUT_DIR, f"{base_name}_projected_points.npz")
        save_points_npz(
            out_npz_path,
            valid_points_3d,
            valid_pixels_stitched,
        )

        if len(point_ids_in_boxes) > 0:
            box_points_3d = valid_points_3d[point_ids_in_boxes]
            box_pixels_st = valid_pixels_stitched[point_ids_in_boxes]

            out_box_npz = os.path.join(OUT_DIR, f"{base_name}_box_points.npz")
            np.savez_compressed(
                out_box_npz,
                points_3d=box_points_3d,
                pixels_stitched=box_pixels_st,
            )

        print(
            f"[OK] {base_name} | total_proj={len(valid_points_3d)} | "
            f"in_box={len(point_ids_in_boxes)} | saved={out_img_path}"
        )


if __name__ == "__main__":
    main()