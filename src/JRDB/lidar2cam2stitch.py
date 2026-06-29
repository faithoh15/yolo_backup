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

OUT_DIR = "runs/detect/val_result/val_0317_2001/lidar2stitch"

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
    lidars_data = load_yaml(LIDARS_YAML)
    cameras_data = load_yaml(CAMERAS_YAML)
    defaults_data = load_yaml(DEFAULTS_YAML)

    # lower -> upper
    T_lower2upper = np.array(lidars_data["lidar"]["lower2upper"], dtype=np.float32)

    cam_params = []
    for sid in CAM_ORDER:
        key = f"sensor_{sid}"

        # LiDAR(upper) -> camera
        upper2cam = np.array(lidars_data[key]["upper2cam"], dtype=np.float32)

        # undistorted intrinsic 사용
        K = np.array(lidars_data[key]["undistorted_img_K"], dtype=np.float32)

        # distortion도 읽어두지만 현재는 미사용
        D = np.array(lidars_data[key]["D"], dtype=np.float32)

        # cameras.yaml 기준 개별 카메라 영상 크기
        cam_w = int(cameras_data["cameras"][key]["width"])
        cam_h = int(cameras_data["cameras"][key]["height"])

        cam_params.append({
            "sensor_id": sid,
            "upper2cam": upper2cam,
            "K": K,
            "D": D,
            "width": cam_w,
            "height": cam_h,
        })

    stitched_w = int(defaults_data["image"]["width"])
    stitched_h = int(defaults_data["image"]["height"])

    # 단순 concat 기준 단일 카메라 폭/높이
    single_cam_w = int(cameras_data["cameras"]["sensor_0"]["width"])
    single_cam_h = int(cameras_data["cameras"]["sensor_0"]["height"])

    stitched_params = {
        "width": stitched_w,
        "height": stitched_h,
        "single_cam_width": single_cam_w,
        "single_cam_height": single_cam_h,
        "cam_order": CAM_ORDER,
    }

    return T_lower2upper, cam_params, stitched_params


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
def project_lidar_to_stitched(points_upper, cam_params, stitched_params):
    """
    입력:
        points_upper: (N,3), upper lidar 기준 xyz
    출력:
        valid_points_3d: (M,3)
        valid_pixels_stitched: (M,2)
        valid_sensor_ids: (M,)
        valid_pixels_cam_local: (M,2)
    """
    if points_upper is None or len(points_upper) == 0:
        return None, None, None, None

    single_cam_w = stitched_params["single_cam_width"]

    all_points_3d = []
    all_pixels_st = []
    all_sensor_ids = []
    all_pixels_cam = []

    ones = np.ones((points_upper.shape[0], 1), dtype=np.float32)
    pts_upper_h = np.hstack([points_upper, ones])  # (N,4)

    for cam_idx, cam in enumerate(cam_params):
        T = cam["upper2cam"]  # 4x4
        K = cam["K"]
        W = cam["width"]
        H = cam["height"]
        sid = cam["sensor_id"]

        pts_cam = (T @ pts_upper_h.T).T[:, :3]

        X = pts_cam[:, 0]
        Y = pts_cam[:, 1]
        Z = pts_cam[:, 2]

        # 카메라 앞쪽
        valid_front = Z > 0.1
        if not np.any(valid_front):
            continue

        X = X[valid_front]
        Y = Y[valid_front]
        Z = Z[valid_front]
        pts_upper_valid = points_upper[valid_front]

        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]

        u = fx * (X / Z) + cx
        v = fy * (Y / Z) + cy

        u = np.round(u).astype(np.int32)
        v = np.round(v).astype(np.int32)

        in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not np.any(in_img):
            continue

        u = u[in_img]
        v = v[in_img]
        pts_upper_valid = pts_upper_valid[in_img]

        # stitched x offset
        u_stitched = u + cam_idx * single_cam_w
        v_stitched = v

        pixels_cam = np.column_stack([u, v])
        pixels_st = np.column_stack([u_stitched, v_stitched])

        all_points_3d.append(pts_upper_valid)
        all_pixels_st.append(pixels_st)
        all_sensor_ids.append(np.full(len(pixels_st), sid, dtype=np.int32))
        all_pixels_cam.append(pixels_cam)

    if len(all_points_3d) == 0:
        return None, None, None, None

    valid_points_3d = np.vstack(all_points_3d)
    valid_pixels_stitched = np.vstack(all_pixels_st)
    valid_sensor_ids = np.concatenate(all_sensor_ids)
    valid_pixels_cam_local = np.vstack(all_pixels_cam)

    return valid_points_3d, valid_pixels_stitched, valid_sensor_ids, valid_pixels_cam_local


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
    valid_sensor_ids,
    boxes=None,
    point_ids_in_boxes=None,
):
    vis = stitched_img.copy()

    # 전체 점 찍기
    for i, (px, py) in enumerate(valid_pixels_stitched):
        sid = int(valid_sensor_ids[i])
        color = CAM_COLORS.get(sid, (200, 200, 200))
        cv2.circle(vis, (int(px), int(py)), POINT_RADIUS, color, -1)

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
def save_points_npz(out_npz_path, points_3d, pixels_stitched, sensor_ids, pixels_cam_local):
    np.savez_compressed(
        out_npz_path,
        points_3d=points_3d,
        pixels_stitched=pixels_stitched,
        sensor_ids=sensor_ids,
        pixels_cam_local=pixels_cam_local,
    )


# =========================
# main
# =========================
def main():
    ensure_dir(OUT_DIR)

    T_lower2upper, cam_params, stitched_params = load_calibration_params()

    txt_files = sorted(glob.glob(os.path.join(TXT_DIR, "*.txt")), key=sort_key)
    if len(txt_files) == 0:
        print(f"[WARN] No txt files found in: {TXT_DIR}")

    # txt 기준으로 돌리되, txt 없으면 stitched image 기준으로 돌릴 수도 있게 확장 가능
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

        valid_points_3d, valid_pixels_stitched, valid_sensor_ids, valid_pixels_cam_local = \
            project_lidar_to_stitched(points_upper, cam_params, stitched_params)

        if valid_points_3d is None:
            print(f"[SKIP] no projected points: {base_name}")
            continue

        boxes = read_boxes(txt_path, stitched_img.shape, yolo_format=YOLO_FORMAT)
        point_ids_in_boxes = extract_points_inside_boxes(valid_pixels_stitched, boxes)

        # 시각화 저장
        vis = draw_points_on_stitched_image(
            stitched_img=stitched_img,
            valid_pixels_stitched=valid_pixels_stitched,
            valid_sensor_ids=valid_sensor_ids,
            boxes=boxes,
            point_ids_in_boxes=point_ids_in_boxes,
        )

        out_img_path = os.path.join(OUT_DIR, f"{base_name}_overlay.png")
        cv2.imwrite(out_img_path, vis)

        # npz 저장
        out_npz_path = os.path.join(OUT_DIR, f"{base_name}_projected_points.npz")
        save_points_npz(
            out_npz_path,
            valid_points_3d,
            valid_pixels_stitched,
            valid_sensor_ids,
            valid_pixels_cam_local,
        )

        # 박스 안 3D 점 별도 저장
        if len(point_ids_in_boxes) > 0:
            box_points_3d = valid_points_3d[point_ids_in_boxes]
            box_pixels_st = valid_pixels_stitched[point_ids_in_boxes]
            box_sensor_ids = valid_sensor_ids[point_ids_in_boxes]
            box_pixels_cam = valid_pixels_cam_local[point_ids_in_boxes]

            out_box_npz = os.path.join(OUT_DIR, f"{base_name}_box_points.npz")
            np.savez_compressed(
                out_box_npz,
                points_3d=box_points_3d,
                pixels_stitched=box_pixels_st,
                sensor_ids=box_sensor_ids,
                pixels_cam_local=box_pixels_cam,
            )

        print(
            f"[OK] {base_name} | total_proj={len(valid_points_3d)} | "
            f"in_box={len(point_ids_in_boxes)} | saved={out_img_path}"
        )


if __name__ == "__main__":
    main()