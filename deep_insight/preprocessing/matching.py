#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ============================================================
# PointPillars 3D 박스 -> 파노라마 투영 -> YOLO 사람 박스 매칭
# -> FP 후보 판정
#
# 실행 예시 (시나리오 전체):
#
# python fusion_filter_fp.py --all --scene-name 학연산 \
#   --invert-imu-cam --yaml-key transform \
#   --result-pkl /home/a/OpenPCDet/output/.../result.pkl \
#   --yolo-labels-dir /home/a/yolo/runs/detect/exp/labels
#
# 단일 submap:
#
# python fusion_filter_fp.py --submap-id 000015 --scene-name 학연산 \
#   --invert-imu-cam --result-pkl ... --yolo-labels-dir ...
#
# 입력 형식:
#
# 1) LiDAR 박스 (--result-pkl 또는 --boxes-root 중 하나):
#    - result.pkl : OpenPCDet 표준 출력. list of dict,
#      각 dict에 frame_id, boxes_lidar(N,7), score(N), name(N) 포함
#    - boxes-root : {frame_stem}.npy 파일들. shape (N,7) 또는 (N,8+)
#      [x, y, z, dx, dy, dz, heading, (score), ...]
#      박스 좌표계는 PointPillars 입력(전처리된 좌표계) 기준이라고 가정
#    - z는 기본적으로 박스 "중심" 높이 (OpenPCDet 관례).
#      바닥 기준이면 --z-bottom 사용
#
# 2) YOLO 라벨 (--yolo-labels-dir):
#    파노라마 이미지와 같은 stem의 txt.
#    각 줄: class cx cy w h [conf]  (normalized, ultralytics 형식)
#
# 출력:
#    {output_root}/fusion_{scene}_{submap}_{ts}.jpg : 시각화
#      파랑 = YOLO 박스
#      초록 = LiDAR 박스 (YOLO와 매칭됨 -> keep)
#      빨강 = LiDAR 박스 (화면에 보이는데 매칭 안 됨 -> FP 후보)
#      회색 = LiDAR 박스 (카메라 시야 밖 -> 판정 불가)
#    {output_root}/fusion_results.csv : 박스별 판정 결과
# ============================================================

import os
import re
import csv
import cv2
import yaml
import glob
import pickle
import argparse
import numpy as np


# ============================================================
# 기본 유틸 (projection 스크립트와 동일)
# ============================================================

def safe_imwrite(path, image):
    ext = os.path.splitext(path)[1]

    if ext == "":
        ext = ".jpg"
        path = path + ext

    success, encoded_img = cv2.imencode(ext, image)

    if not success:
        return False

    encoded_img.tofile(path)
    return os.path.exists(path)


def timestamp_to_sec(timestamp):
    ts = float(timestamp)

    if ts > 1e17:
        return ts / 1e9

    if ts > 1e14:
        return ts / 1e6

    return ts


def extract_timestamp_from_name(path):
    name = os.path.basename(path)
    nums = re.findall(r"\d{10,}", name)

    if len(nums) == 0:
        return None

    return nums[-1]


def resolve_path(path_str, base_dir=None):
    if path_str is None or path_str == "":
        return None

    path_str = os.path.expanduser(path_str)

    if os.path.isabs(path_str):
        return path_str

    if base_dir is not None:
        return os.path.abspath(os.path.join(base_dir, path_str))

    return os.path.abspath(path_str)


def transform_points(points, T):
    pts_h = np.hstack([
        points,
        np.ones((points.shape[0], 1), dtype=np.float64)
    ])

    out = (T @ pts_h.T).T

    return out[:, :3]


# ============================================================
# frame_mapping.csv
# ============================================================

def load_mapping_csv(mapping_csv):
    rows = []

    with open(mapping_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    if len(rows) == 0:
        raise RuntimeError(f"mapping csv가 비어 있습니다: {mapping_csv}")

    return rows


def collect_scene_rows(rows, scene_name):
    seen = set()
    result = []

    for row in rows:
        row_scene = str(row.get("scene_name", ""))

        if scene_name is not None and scene_name != "":
            if row_scene != scene_name and scene_name not in row_scene:
                continue

        key = str(row.get("original_frame_name", "")).zfill(6)

        if key in seen:
            continue

        seen.add(key)
        result.append(row)

    result.sort(key=lambda r: str(r.get("original_frame_name", "")).zfill(6))

    return result


def find_mapping_row(rows, submap_id, scene_name=None):
    submap_id_zfill = str(submap_id).zfill(6)

    for row in rows:
        row_scene = str(row.get("scene_name", ""))

        if scene_name is not None and scene_name != "":
            if row_scene != scene_name and scene_name not in row_scene:
                continue

        if str(row.get("original_frame_name", "")).zfill(6) == submap_id_zfill:
            return row

    raise RuntimeError(
        f"frame_mapping.csv에서 scene={scene_name}, submap_id={submap_id}를 찾지 못했습니다."
    )


def row_float(row, key, default=0.0):
    v = row.get(key, None)

    if v is None or v == "":
        return default

    return float(v)


def row_int(row, key, default=0):
    v = row.get(key, None)

    if v is None or v == "":
        return default

    return int(float(v))


def get_R_level_from_row(row):
    R = np.array([
        [row_float(row, "R_level_00", 1.0),
         row_float(row, "R_level_01", 0.0),
         row_float(row, "R_level_02", 0.0)],
        [row_float(row, "R_level_10", 0.0),
         row_float(row, "R_level_11", 1.0),
         row_float(row, "R_level_12", 0.0)],
        [row_float(row, "R_level_20", 0.0),
         row_float(row, "R_level_21", 0.0),
         row_float(row, "R_level_22", 1.0)],
    ], dtype=np.float64)

    return R


def inverse_preprocess_points(pts, row):
    """
    전처리(평탄화 + 바닥 z-shift)된 좌표계의 점들을 원래 submap origin 좌표계로 복원.
    박스 꼭짓점/샘플 점에 적용한다.
    """
    pts = pts[:, :3].astype(np.float64).copy()

    zero_ground = row_int(row, "zero_ground", 1)
    level_enabled = row_int(row, "level_enabled", 1)

    ground_z = row_float(row, "ground_z_before_shift", 0.0)
    R_level = get_R_level_from_row(row)

    if zero_ground:
        pts[:, 2] += ground_z

    if level_enabled:
        pts = pts @ R_level

    return pts


# ============================================================
# data.txt
# ============================================================

def find_data_txt(row, raw_submap_root, mapping_csv_dir):
    csv_data_txt = resolve_path(row.get("data_txt", ""), base_dir=mapping_csv_dir)

    if csv_data_txt is not None and os.path.exists(csv_data_txt):
        return csv_data_txt

    scene_name = row.get("scene_name", "")
    original_frame_name = row.get("original_frame_name", "")

    candidates = []

    if scene_name != "" and original_frame_name != "":
        candidates.append(
            os.path.join(raw_submap_root, scene_name, "dump", original_frame_name, "data.txt"))
        candidates.append(
            os.path.join(raw_submap_root, scene_name, "dump",
                         str(original_frame_name).zfill(6), "data.txt"))

    for p in candidates:
        if p is not None and os.path.exists(p):
            return p

    raise FileNotFoundError(f"data.txt를 찾지 못했습니다: scene={scene_name}, id={original_frame_name}")


def parse_matrix4(lines, start_idx):
    rows = []

    for k in range(4):
        vals = [float(v) for v in lines[start_idx + k].strip().split()]

        if len(vals) != 4:
            raise RuntimeError(f"4x4 matrix 파싱 실패: {lines[start_idx + k]}")

        rows.append(vals)

    return np.asarray(rows, dtype=np.float64)


def parse_data_txt(data_txt):
    with open(data_txt, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    T_world_origin = None
    T_lidar_imu = None
    frames = []
    representative_frame_id = None

    i = 0
    current_frame = None

    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("frame_id:") and representative_frame_id is None:
            try:
                representative_frame_id = int(line.split(":", 1)[1].strip())
            except Exception:
                pass

        elif line.startswith("T_world_origin"):
            T_world_origin = parse_matrix4(lines, i + 1)
            i += 5
            continue

        elif line.startswith("T_lidar_imu"):
            T_lidar_imu = parse_matrix4(lines, i + 1)
            i += 5
            continue

        elif line.startswith("frame_"):
            current_frame = {"name": line, "id": None, "stamp": None, "T_world_lidar": None}

        elif current_frame is not None:
            if line.startswith("id:"):
                current_frame["id"] = int(line.split(":", 1)[1].strip())

            elif line.startswith("stamp:"):
                current_frame["stamp"] = float(line.split(":", 1)[1].strip())

            elif line.startswith("T_world_lidar"):
                current_frame["T_world_lidar"] = parse_matrix4(lines, i + 1)

                if current_frame["id"] is not None and current_frame["stamp"] is not None:
                    frames.append(current_frame)

                current_frame = None
                i += 5
                continue

        i += 1

    if T_world_origin is None:
        T_world_origin = np.eye(4, dtype=np.float64)

    if T_lidar_imu is None:
        T_lidar_imu = np.eye(4, dtype=np.float64)

    if len(frames) == 0:
        raise RuntimeError(f"data.txt에서 frame 정보를 찾지 못했습니다: {data_txt}")

    return T_world_origin, T_lidar_imu, frames, representative_frame_id


def find_representative_frame(frames, T_world_origin):
    """submap 좌표 기준(origin)에 가장 가까운 = 중앙 키프레임을 대표 프레임으로 반환.

    GLIM submap origin은 중앙 키프레임 pose로 정의되므로, inv(T_world_origin) @ T_world_lidar
    의 평행이동이 0에 가장 가까운 프레임이 대표 프레임이다.
    (이전 구현은 헤더 frame_id=2를 그대로 써서 submap 0 외에는 frames[0](첫 프레임)로 폴백되어
     대표 시점이 submap 시작부로 치우치는 문제가 있었다.)
    """
    inv = np.linalg.inv(T_world_origin)

    def origin_dist(f):
        t = (inv @ f["T_world_lidar"])[:3, 3]
        return float(np.dot(t, t))

    return min(frames, key=origin_dist)


def find_closest_frame_by_timestamp(frames, target_stamp_sec):
    stamps = np.array([f["stamp"] for f in frames], dtype=np.float64)
    idx = int(np.argmin(np.abs(stamps - target_stamp_sec)))

    frame = frames[idx]
    diff = abs(frame["stamp"] - target_stamp_sec)

    return frame, diff


# ============================================================
# panorama / meta
# ============================================================

def find_panorama_scene_dirs(panorama_root, scene_name):
    scene_dirs = []

    if scene_name is not None and scene_name != "":
        direct = os.path.join(panorama_root, scene_name)

        if os.path.isdir(direct):
            scene_dirs.append(direct)

        for name in sorted(os.listdir(panorama_root)):
            p = os.path.join(panorama_root, name)

            if os.path.isdir(p) and scene_name in name and p not in scene_dirs:
                scene_dirs.append(p)

    if len(scene_dirs) == 0:
        scene_dirs.append(panorama_root)

    return scene_dirs


def build_panorama_candidates(panorama_root, scene_name=None):
    image_exts = {".jpg", ".jpeg", ".png"}
    search_dirs = find_panorama_scene_dirs(panorama_root, scene_name)

    print("[INFO] panorama search dirs:")

    for d in search_dirs:
        print(f"  {d}")

    candidates = []

    for search_root in search_dirs:
        for root, _, files in os.walk(search_root):
            for f in files:
                ext = os.path.splitext(f)[1].lower()

                if ext not in image_exts:
                    continue

                if "projected" in f.lower() or "fusion" in f.lower():
                    continue

                path = os.path.join(root, f)
                ts_raw = extract_timestamp_from_name(path)

                if ts_raw is None:
                    continue

                candidates.append({
                    "path": path,
                    "timestamp_raw": ts_raw,
                    "timestamp_sec": timestamp_to_sec(ts_raw),
                })

    print(f"[INFO] panorama candidates: {len(candidates)}장")

    return candidates


def find_closest_from_candidates(candidates, target_stamp_sec):
    if len(candidates) == 0:
        raise FileNotFoundError("panorama image 후보가 없습니다.")

    best = min(candidates, key=lambda c: abs(c["timestamp_sec"] - target_stamp_sec))
    diff = abs(best["timestamp_sec"] - target_stamp_sec)

    return best["path"], best["timestamp_raw"], best["timestamp_sec"], diff


def find_meta_for_panorama(image_path, image_timestamp_raw):
    image_dir = os.path.dirname(image_path)

    exact = os.path.join(image_dir, f"{image_timestamp_raw}_meta.npz")

    if os.path.exists(exact):
        return exact

    matches = glob.glob(os.path.join(image_dir, f"*{image_timestamp_raw}*_meta.npz"))

    if len(matches) > 0:
        return sorted(matches)[0]

    raise FileNotFoundError(f"meta npz를 찾지 못했습니다: timestamp={image_timestamp_raw}")


# ============================================================
# calibration
# ============================================================

def normalize_se3(T, source=""):
    T = np.asarray(T, dtype=np.float64)

    bottom_ok = np.allclose(T[3, :], [0, 0, 0, 1], atol=1e-5)
    lastcol_ok = np.allclose(T[:, 3], [0, 0, 0, 1], atol=1e-5)

    if not bottom_ok and lastcol_ok:
        print(f"[INFO] {source}: column-major(전치) 레이아웃 감지 -> transpose 적용")
        T = T.T.copy()
    elif not bottom_ok and not lastcol_ok:
        print(f"[WARN] {source}: SE(3) 행렬이 아닐 수 있습니다.")

    R = T[:3, :3]

    if not np.allclose(R @ R.T, np.eye(3), atol=1e-3):
        print(f"[WARN] {source}: 회전 부분이 직교행렬이 아닙니다. det={np.linalg.det(R):.4f}")

    return T


def load_yaml_transform(yaml_path, yaml_key=None, yaml_index=None):
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    candidates = []

    def recurse(obj, path="root"):
        if isinstance(obj, dict):
            if all(k in obj for k in ["rows", "cols", "data"]):
                rows = obj["rows"]
                cols = obj["cols"]
                arr = np.array(obj["data"], dtype=np.float64).reshape(rows, cols)

                if (rows, cols) == (4, 4):
                    candidates.append((path, arr))
                elif (rows, cols) == (3, 4):
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :4] = arr
                    candidates.append((path, T))

            for k, v in obj.items():
                if isinstance(v, list):
                    try:
                        arr = np.array(v, dtype=np.float64)

                        if arr.size == 16:
                            candidates.append((f"{path}.{k}", arr.reshape(4, 4)))
                        elif arr.size == 12:
                            T = np.eye(4, dtype=np.float64)
                            T[:3, :4] = arr.reshape(3, 4)
                            candidates.append((f"{path}.{k}", T))

                    except Exception:
                        pass

            for k, v in obj.items():
                recurse(v, f"{path}.{k}")

    recurse(data)

    if len(candidates) == 0:
        raise RuntimeError(f"YAML에서 변환행렬을 찾지 못했습니다: {yaml_path}")

    path, T = None, None

    if yaml_index is not None:
        path, T = candidates[yaml_index]
    elif yaml_key:
        for p, cand_T in candidates:
            if yaml_key.lower() in p.lower():
                path, T = p, cand_T
                break

        if path is None:
            raise RuntimeError(f"--yaml-key '{yaml_key}' 매칭 후보가 없습니다.")
    else:
        for key in ["t_cam_imu", "t_imu_cam", "cam_imu", "imu_cam", "extrinsic", "transform"]:
            for p, cand_T in candidates:
                if key in p.lower():
                    path, T = p, cand_T
                    break
            if path is not None:
                break

        if path is None:
            path, T = candidates[0]

    print(f"[INFO] selected YAML transform: {path}")
    T = normalize_se3(T, source=path)

    return T


def make_T_imu_to_cam1(T_imu_to_cam0):
    cam1_pose = np.array([
        -0.99996716046216128, 0.0022443265198163749, 0.0077872328663178116, 0.00066739985531416232,
         0.0019384446072048811, 0.99923469233626983, -0.03906753209692674, -0.001925535560383022,
        -0.0078689535356748774, -0.039051154017673423, -0.99920622843342044, -0.10327724585099531,
         0, 0, 0, 1
    ], dtype=np.float64).reshape(4, 4)

    return np.linalg.inv(cam1_pose) @ T_imu_to_cam0


# ============================================================
# projection
# ============================================================

def project_cam_points_to_unwrap(points_cam, unwrap_w, unwrap_h,
                                 yaw_fov_deg, pitch_fov_deg,
                                 crop_top=0, final_h=None):
    x = points_cam[:, 0]
    y = points_cam[:, 1]
    z = points_cam[:, 2]

    front = z > 0

    yaw = np.arctan2(x, z)
    pitch = np.arctan2(y, np.sqrt(x ** 2 + z ** 2))

    yaw_min = -np.deg2rad(yaw_fov_deg) / 2.0
    yaw_max = np.deg2rad(yaw_fov_deg) / 2.0
    pitch_min = -np.deg2rad(pitch_fov_deg) / 2.0
    pitch_max = np.deg2rad(pitch_fov_deg) / 2.0

    u = (yaw - yaw_min) / (yaw_max - yaw_min) * (unwrap_w - 1)
    v = (pitch - pitch_min) / (pitch_max - pitch_min) * (unwrap_h - 1)

    v = v - crop_top

    if final_h is None:
        final_h = unwrap_h - crop_top

    valid = (
        front &
        (u >= 0) & (u < unwrap_w) &
        (v >= 0) & (v < final_h)
    )

    return u, v, valid

# ============================================================
# LiDAR 박스 로더
# ============================================================

def box7_to_corners(box7, z_is_bottom=False):
    """
    [x, y, z, dx, dy, dz, heading] -> (8, 3) 꼭짓점
    heading: z축 기준 yaw (OpenPCDet 관례, x축 기준 반시계)
    z: 기본은 박스 중심 (z_is_bottom=True면 바닥)
    """
    x, y, z, dx, dy, dz, heading = box7[:7]

    if z_is_bottom:
        z = z + dz / 2.0

    # 박스 로컬 좌표 꼭짓점
    xs = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * dx / 2.0
    ys = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * dy / 2.0
    zs = np.array([1, -1, 1, -1, 1, -1, 1, -1]) * dz / 2.0

    corners = np.stack([xs, ys, zs], axis=1)

    c, s = np.cos(heading), np.sin(heading)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)

    corners = corners @ R.T
    corners += np.array([x, y, z], dtype=np.float64)

    return corners


def box_surface_samples(box7, n_per_edge=3, z_is_bottom=False):
    """
    박스 꼭짓점 + 모서리 보간점 + 중심으로 표면 샘플 생성.
    파노라마(yaw-pitch) 투영에서는 직선이 곡선이 되므로
    꼭짓점만으로는 2D 범위가 부정확해서 모서리를 따라 샘플링한다.
    """
    corners = box7_to_corners(box7, z_is_bottom=z_is_bottom)

    edges = [
        (0, 1), (2, 3), (4, 5), (6, 7),   # 수직 모서리
        (0, 2), (1, 3), (4, 6), (5, 7),   # y 방향
        (0, 4), (1, 5), (2, 6), (3, 7),   # x 방향
    ]

    samples = [corners]

    ts = np.linspace(0, 1, n_per_edge + 2)[1:-1]

    for a, b in edges:
        for t in ts:
            samples.append(((1 - t) * corners[a] + t * corners[b]).reshape(1, 3))

    samples.append(corners.mean(axis=0, keepdims=True))

    return np.vstack(samples)


def load_lidar_boxes_from_pkl(result_pkl, lidar_classes, score_thresh):
    """
    OpenPCDet result.pkl -> {frame_id(str, zfill6): [box dict, ...]}
    """
    with open(result_pkl, "rb") as f:
        results = pickle.load(f)

    by_frame = {}

    for det in results:
        frame_id = str(det.get("frame_id", "")).zfill(6)

        boxes = np.asarray(det.get("boxes_lidar", np.zeros((0, 7))), dtype=np.float64)
        scores = np.asarray(det.get("score", np.zeros(len(boxes))), dtype=np.float64)
        names = det.get("name", np.array(["Pedestrian"] * len(boxes)))

        items = []

        for i in range(len(boxes)):
            name = str(names[i])

            if lidar_classes and name not in lidar_classes:
                continue

            if scores[i] < score_thresh:
                continue

            items.append({
                "box7": boxes[i][:7],
                "score": float(scores[i]),
                "name": name,
            })

        by_frame[frame_id] = items

    print(f"[INFO] result.pkl: {len(results)} frames 로드")

    return by_frame


def load_lidar_boxes_from_dir(boxes_root, frame_stem, score_thresh):
    """
    {frame_stem}.npy -> (N, 7+) [x,y,z,dx,dy,dz,heading,(score)]
    """
    path = os.path.join(boxes_root, f"{frame_stem}.npy")

    if not os.path.exists(path):
        return None

    arr = np.load(path)

    if arr.ndim != 2 or arr.shape[1] < 7:
        raise RuntimeError(f"box npy shape 오류: {arr.shape} ({path})")

    items = []

    for i in range(len(arr)):
        score = float(arr[i, 7]) if arr.shape[1] >= 8 else 1.0

        if score < score_thresh:
            continue

        items.append({
            "box7": arr[i, :7].astype(np.float64),
            "score": score,
            "name": "Pedestrian",
        })

    return items


# ============================================================
# YOLO 라벨 로더
# ============================================================

def load_yolo_boxes(labels_dir, image_path, img_w, img_h,
                    person_class=0, conf_thresh=0.0):
    """
    YOLO txt (class cx cy w h [conf], normalized) -> [[x1,y1,x2,y2,conf], ...]
    파노라마 이미지와 같은 stem의 txt를 찾는다.
    """
    stem = os.path.splitext(os.path.basename(image_path))[0]
    label_path = os.path.join(labels_dir, f"{stem}.txt")

    if not os.path.exists(label_path):
        return [], label_path

    boxes = []

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 5:
                continue

            cls = int(float(parts[0]))

            if cls != person_class:
                continue

            cx, cy, w, h = [float(v) for v in parts[1:5]]
            conf = float(parts[5]) if len(parts) >= 6 else 1.0

            if conf < conf_thresh:
                continue

            x1 = (cx - w / 2.0) * img_w
            y1 = (cy - h / 2.0) * img_h
            x2 = (cx + w / 2.0) * img_w
            y2 = (cy + h / 2.0) * img_h

            boxes.append([x1, y1, x2, y2, conf])

    return boxes, label_path


# ============================================================
# 매칭
# ============================================================

def bbox_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    union = area_a + area_b - inter

    if union <= 0:
        return 0.0

    return inter / union


def match_box_to_yolo(lidar_box2d, yolo_boxes, iou_thresh, center_match=True):
    """
    반환: (matched(bool), best_iou, best_idx)
    매칭 기준:
      1) IoU >= iou_thresh
      2) center_match=True면, 한쪽 박스 중심이 다른 쪽 박스 안에 있어도 매칭
         (submap 누적으로 인한 이동 잔상 어긋남 완화)
    """
    best_iou = 0.0
    best_idx = -1
    matched = False

    lcx = (lidar_box2d[0] + lidar_box2d[2]) / 2.0
    lcy = (lidar_box2d[1] + lidar_box2d[3]) / 2.0

    for i, yb in enumerate(yolo_boxes):
        iou = bbox_iou(lidar_box2d, yb)

        ok = iou >= iou_thresh

        if not ok and center_match:
            ycx = (yb[0] + yb[2]) / 2.0
            ycy = (yb[1] + yb[3]) / 2.0

            lidar_center_in_yolo = (yb[0] <= lcx <= yb[2]) and (yb[1] <= lcy <= yb[3])
            yolo_center_in_lidar = (lidar_box2d[0] <= ycx <= lidar_box2d[2]) and \
                                   (lidar_box2d[1] <= ycy <= lidar_box2d[3])

            ok = lidar_center_in_yolo or yolo_center_in_lidar

        if ok and iou >= best_iou:
            matched = True
            best_iou = iou
            best_idx = i

    if not matched:
        # 매칭 실패 시에도 참고용 최고 IoU 기록
        for i, yb in enumerate(yolo_boxes):
            iou = bbox_iou(lidar_box2d, yb)

            if iou > best_iou:
                best_iou = iou
                best_idx = i

        best_idx = -1

    return matched, best_iou, best_idx


# ============================================================
# 박스 하나를 파노라마 2D 박스로 투영
# ============================================================

def points_in_box7(pts, box7, margin=0.15):
    """
    전처리 좌표계에서 box7 내부(±margin)의 점 선택.
    """
    x, y, z, dx, dy, dz, heading = box7[:7]

    local = pts[:, :3] - np.array([x, y, z])

    c, s = np.cos(-heading), np.sin(-heading)
    lx = local[:, 0] * c - local[:, 1] * s
    ly = local[:, 0] * s + local[:, 1] * c
    lz = local[:, 2]

    mask = (
        (np.abs(lx) <= dx / 2 + margin) &
        (np.abs(ly) <= dy / 2 + margin) &
        (np.abs(lz) <= dz / 2 + margin)
    )

    return pts[mask][:, :3]


def project_box_to_panorama(samples_lidar_target, T_li, T_imu_to_cam0, T_imu_to_cam1,
                            unwrap_w, unwrap_h, yaw_fov_deg, pitch_fov_deg,
                            cam0_crop_top, cam1_crop_top, cam1_x_offset,
                            final_h, img_w, min_visible_frac):
    """
    target lidar 좌표계의 박스 표면 샘플 -> cam0/cam1 중 더 잘 보이는 쪽의 2D 박스.

    반환: dict(cam, box2d, visible_frac, mean_depth) 또는 None (양쪽 다 시야 밖)
    """
    pts_imu = transform_points(samples_lidar_target, T_li)

    results = []

    for cam_idx, (T_ic, crop_top, x_off) in enumerate([
        (T_imu_to_cam0, cam0_crop_top, 0),
        (T_imu_to_cam1, cam1_crop_top, None),  # x_off는 아래에서 cam1_x_offset 적용
    ]):
        pts_cam = transform_points(pts_imu, T_ic)

        u, v, valid = project_cam_points_to_unwrap(
            pts_cam,
            unwrap_w=unwrap_w,
            unwrap_h=unwrap_h,
            yaw_fov_deg=yaw_fov_deg,
            pitch_fov_deg=pitch_fov_deg,
            crop_top=crop_top,
            final_h=final_h
        )

        if cam_idx == 1:
            u = u + cam1_x_offset

        visible_frac = float(np.count_nonzero(valid)) / max(len(valid), 1)

        if np.count_nonzero(valid) == 0:
            continue

        uu = u[valid]
        vv = v[valid]

        box2d = [
            float(np.clip(uu.min(), 0, img_w - 1)),
            float(np.clip(vv.min(), 0, final_h - 1)),
            float(np.clip(uu.max(), 0, img_w - 1)),
            float(np.clip(vv.max(), 0, final_h - 1)),
        ]

        mean_depth = float(np.linalg.norm(pts_cam[valid], axis=1).mean())

        results.append({
            "cam": cam_idx,
            "box2d": box2d,
            "visible_frac": visible_frac,
            "mean_depth": mean_depth,
        })

    if len(results) == 0:
        return None

    best = max(results, key=lambda r: r["visible_frac"])

    if best["visible_frac"] < min_visible_frac:
        best["status_hint"] = "NOT_VISIBLE"
    else:
        best["status_hint"] = "VISIBLE"

    return best


# ============================================================
# submap 하나 처리
# ============================================================

class SkipSubmap(Exception):
    pass


def select_window_images(pano_candidates, frames, margin_sec, max_images):
    """
    submap이 커버하는 시간 구간 [t0, t1] (± margin) 안의 파노라마 이미지를 모두 선택.
    너무 많으면 시간축에서 균등하게 max_images장으로 줄인다.
    """
    stamps = [f["stamp"] for f in frames]
    t0, t1 = min(stamps), max(stamps)

    selected = [
        c for c in pano_candidates
        if (t0 - margin_sec) <= c["timestamp_sec"] <= (t1 + margin_sec)
    ]

    selected.sort(key=lambda c: c["timestamp_sec"])

    if len(selected) > max_images:
        idx = np.linspace(0, len(selected) - 1, max_images).round().astype(int)
        selected = [selected[i] for i in sorted(set(idx.tolist()))]

    return selected, t0, t1


def process_submap(args, row, scene_name, ctx, csv_writer):
    raw_submap_root = ctx["raw_submap_root"]
    output_root = ctx["output_root"]
    mapping_csv_dir = ctx["mapping_csv_dir"]
    T_imu_to_cam0_raw = ctx["T_imu_to_cam0_raw"]

    submap_id = str(row.get("original_frame_name", "")).zfill(6)
    frame_stem = str(row.get("frame_stem", "")).zfill(6)

    # ---------- LiDAR 박스 가져오기 ----------
    if ctx["boxes_by_frame"] is not None:
        lidar_boxes = ctx["boxes_by_frame"].get(frame_stem, None)

        if lidar_boxes is None:
            lidar_boxes = ctx["boxes_by_frame"].get(str(int(frame_stem)).zfill(6), None)

        if lidar_boxes is None:
            raise SkipSubmap(f"result.pkl에 frame {frame_stem} 없음")
    else:
        lidar_boxes = load_lidar_boxes_from_dir(args.boxes_root, frame_stem, args.score_thresh)

        if lidar_boxes is None:
            raise SkipSubmap(f"box 파일 없음: {frame_stem}.npy")

    print(f"[INFO] LiDAR 박스: {len(lidar_boxes)}개 (frame_stem={frame_stem})")

    # ---------- data.txt ----------
    data_txt = find_data_txt(row, raw_submap_root, mapping_csv_dir)
    T_world_origin, T_lidar_imu, frames, rep_id = parse_data_txt(data_txt)

    rep_frame = find_representative_frame(frames, T_world_origin)

    # ---------- submap 시간 구간 안의 이미지들 선택 ----------
    if args.single_image:
        image_path, image_ts_raw, image_ts_sec, diff = find_closest_from_candidates(
            ctx["pano_candidates"], target_stamp_sec=rep_frame["stamp"])

        if diff > args.max_image_time_diff:
            raise SkipSubmap(f"image time diff {diff:.3f}s > {args.max_image_time_diff}s")

        window_images = [{"path": image_path, "timestamp_raw": image_ts_raw,
                          "timestamp_sec": image_ts_sec}]
    else:
        window_images, t0, t1 = select_window_images(
            ctx["pano_candidates"], frames,
            margin_sec=args.max_image_time_diff,
            max_images=args.max_images
        )

        if len(window_images) == 0:
            raise SkipSubmap("submap 시간 구간 안에 panorama image가 없음")

        print(f"[INFO] submap 구간 {t1 - t0:.2f}s 내 이미지 {len(window_images)}장 사용")

    # 시각화/'현재' 기준 이미지: 대표 프레임 시각에 가장 가까운 것
    viz_image_info = min(window_images,
                         key=lambda c: abs(c["timestamp_sec"] - rep_frame["stamp"]))

    # ---------- extrinsic (이미지 무관, 1회) ----------
    T_li = np.linalg.inv(T_lidar_imu) if args.invert_t_lidar_imu else T_lidar_imu
    T_ic0 = np.linalg.inv(T_imu_to_cam0_raw) if args.invert_imu_cam else T_imu_to_cam0_raw
    T_ic1 = make_T_imu_to_cam1(T_ic0)

    # ---------- 박스 표면 샘플 -> world (이미지 무관, 1회) ----------
    boxes_samples_world = []

    for lb in lidar_boxes:
        samples_pre = box_surface_samples(lb["box7"], n_per_edge=args.edge_samples,
                                          z_is_bottom=args.z_bottom)
        samples_origin = inverse_preprocess_points(samples_pre, row)
        boxes_samples_world.append(transform_points(samples_origin, T_world_origin))

    # ---------- 이미지별 투영 + 매칭 ----------
    # per_box[i] = {"per_image": [record...], "viz": viz 이미지에서의 투영 결과}
    per_box = [{"per_image": [], "viz": None} for _ in lidar_boxes]

    n_images_with_labels = 0

    for img_info in window_images:
        image_path = img_info["path"]
        image_ts_raw = img_info["timestamp_raw"]
        image_ts_sec = img_info["timestamp_sec"]

        is_viz = (img_info is viz_image_info)

        try:
            meta = np.load(find_meta_for_panorama(image_path, image_ts_raw))
        except FileNotFoundError:
            print(f"[WARN] meta 없음, 건너뜀: {os.path.basename(image_path)}")
            continue

        unwrap_w = int(meta["unwrap_w"])
        unwrap_h = int(meta["unwrap_h"])
        final_h = int(meta["final_h"])
        final_w = int(meta["final_w"])
        yaw_fov_deg = float(meta["yaw_fov_deg"])
        pitch_fov_deg = float(meta["pitch_fov_deg"])
        cam1_x_offset = int(meta["cam1_x_offset"])
        cam0_crop_top = int(meta["cam0_crop_top"]) if "cam0_crop_top" in meta.files else 0
        cam1_crop_top = int(meta["cam1_crop_top"]) if "cam1_crop_top" in meta.files else 0

        # YOLO 라벨 (이미지 자체는 시각화용 외에는 안 읽음 -> 크기는 meta 사용)
        yolo_boxes, label_path = load_yolo_boxes(
            args.yolo_labels_dir, image_path, final_w, final_h,
            person_class=args.yolo_person_class,
            conf_thresh=args.yolo_conf
        )

        has_labels = os.path.exists(label_path)

        if has_labels:
            n_images_with_labels += 1
        elif not is_viz:
            # 라벨 파일이 없는 이미지는 FP 근거로 쓰지 않음 (viz 이미지는 투영만 기록)
            continue

        # 이 이미지 시각의 LiDAR 포즈
        target_frame, _ = find_closest_frame_by_timestamp(frames, image_ts_sec)
        T_lidar_target_world = np.linalg.inv(target_frame["T_world_lidar"])

        for bi in range(len(lidar_boxes)):
            samples_lidar = transform_points(boxes_samples_world[bi], T_lidar_target_world)

            proj = project_box_to_panorama(
                samples_lidar, T_li, T_ic0, T_ic1,
                unwrap_w, unwrap_h, yaw_fov_deg, pitch_fov_deg,
                cam0_crop_top, cam1_crop_top, cam1_x_offset,
                final_h, final_w, args.min_visible_frac
            )

            visible = proj is not None and proj["status_hint"] == "VISIBLE"

            # ---------- 비대칭 가드 ----------
            # 초근접/이음새 이미지에서는 YOLO의 '미검출'을 신뢰할 수 없으므로
            # FP 근거(judgeable)에서 제외한다.
            # 단, '검출되어 매칭됨'은 어디서든 유효한 사람 증거이므로
            # 매칭 자체는 가드와 무관하게 모든 이미지에서 수행한다.
            judgeable = visible

            if judgeable and proj["mean_depth"] < args.min_judge_range:
                judgeable = False

            if judgeable:
                uc = (proj["box2d"][0] + proj["box2d"][2]) / 2.0
                seams = (0, cam1_x_offset, final_w)

                if min(abs(uc - s) for s in seams) < args.seam_guard_px:
                    judgeable = False

            matched, best_iou, best_idx = False, 0.0, -1

            if visible and has_labels:
                matched, best_iou, best_idx = match_box_to_yolo(
                    proj["box2d"], yolo_boxes,
                    iou_thresh=args.iou_thresh,
                    center_match=not args.no_center_match
                )

            record = {
                "image_ts": image_ts_raw,
                "image_path": image_path,
                "is_viz": is_viz,
                "has_labels": has_labels,
                "visible": visible,
                "judgeable": judgeable,
                "matched": matched,
                "iou": best_iou,
                "box2d": proj["box2d"] if proj else None,
                "cam": proj["cam"] if proj else -1,
                "visible_frac": proj["visible_frac"] if proj else 0.0,
                # 크롭 디버그용: 이 이미지 기준 투영 파라미터/포즈
                "T_lidar_target_world": T_lidar_target_world,
                "unwrap_params": (unwrap_w, unwrap_h, final_h, final_w,
                                  yaw_fov_deg, pitch_fov_deg,
                                  cam0_crop_top, cam1_crop_top, cam1_x_offset),
                "yolo_boxes": yolo_boxes,
            }

            if has_labels or is_viz:
                per_box[bi]["per_image"].append(record)

            if is_viz:
                per_box[bi]["viz"] = record

    if n_images_with_labels == 0:
        raise SkipSubmap("YOLO 라벨이 있는 이미지가 구간 내에 한 장도 없음")

    print(f"[INFO] 라벨 보유 이미지: {n_images_with_labels}장")

    # ---------- 박스별 종합 판정 ----------
    # MATCHED       : '현재'(viz) 이미지에서 YOLO 사람과 매칭 -> keep
    # MATCHED_TRAIL : 구간 내 다른 시각 이미지에서만 매칭 -> 동적 객체 흔적 (사람 증거 있음)
    # FP_CANDIDATE  : 라벨 있는 이미지에서 보였는데 어디서도 매칭 안 됨 -> 제거 후보
    # NOT_VISIBLE   : 어떤 이미지에서도 충분히 보이지 않음 -> 판정 불가
    viz_image_path = viz_image_info["path"]
    viz_ts_raw = viz_image_info["timestamp_raw"]

    image = cv2.imread(viz_image_path, cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(f"이미지 로드 실패: {viz_image_path}")

    out = image.copy()

    # viz 이미지의 YOLO 박스 (파랑)
    viz_yolo_boxes, _ = load_yolo_boxes(
        args.yolo_labels_dir, viz_image_path, image.shape[1], image.shape[0],
        person_class=args.yolo_person_class, conf_thresh=args.yolo_conf)

    for yb in viz_yolo_boxes:
        cv2.rectangle(out, (int(yb[0]), int(yb[1])), (int(yb[2]), int(yb[3])),
                      (255, 128, 0), 3)

    counts = {"MATCHED": 0, "MATCHED_TRAIL": 0, "FP_CANDIDATE": 0,
              "FP_LOW_SUPPORT": 0, "NOT_VISIBLE": 0}

    # 박스 지지 점 수 계산용: 박스와 같은 전처리 좌표계의 포인트
    pts_pre_all = None

    pts_npy = os.path.join(
        os.path.abspath(os.path.expanduser(args.openpcdet_root)),
        "points", f"{frame_stem}.npy"
    )

    if os.path.exists(pts_npy):
        pts_pre_all = np.load(pts_npy)[:, :3].astype(np.float64)
    else:
        print(f"[WARN] 포인트 npy 없음 (지지 점 수 계산 불가): {pts_npy}")

    status_colors = {
        "MATCHED": (0, 220, 0),
        "MATCHED_TRAIL": (0, 220, 220),
        "FP_CANDIDATE": (0, 0, 255),
        "FP_LOW_SUPPORT": (255, 0, 255),
        "NOT_VISIBLE": (128, 128, 128),
    }

    for bi, lb in enumerate(lidar_boxes):
        # 박스 지지 점 수 (전처리 좌표계에서 박스 내부 점 개수)
        if pts_pre_all is not None:
            n_support = len(points_in_box7(pts_pre_all, lb["box7"]))
        else:
            n_support = -1

        labeled_recs = [r for r in per_box[bi]["per_image"] if r["has_labels"]]

        n_checked = len(labeled_recs)
        n_visible = sum(1 for r in labeled_recs if r["judgeable"])
        n_match = sum(1 for r in labeled_recs if r["matched"])
        matched_ts = [r["image_ts"] for r in labeled_recs if r["matched"]]
        best_iou = max([r["iou"] for r in labeled_recs], default=0.0)

        viz_rec = per_box[bi]["viz"]
        viz_matched = viz_rec is not None and viz_rec["matched"]

        # 지지 점이 임계값 이하면 anchor ghost로 보고 무조건 FP 처리
        # (점 근거가 거의 없는 박스는 카메라 매칭 여부와 무관하게 신뢰 불가)
        if 0 <= n_support <= args.min_support_points:
            status = "FP_LOW_SUPPORT"
        elif viz_matched:
            status = "MATCHED"
        elif n_match > 0:
            status = "MATCHED_TRAIL"
        elif n_visible >= args.min_fp_evidence:
            status = "FP_CANDIDATE"
        else:
            status = "NOT_VISIBLE"

        counts[status] += 1

        # ---------- FP 리뷰용 크롭 저장 ----------
        # FP_CANDIDATE 박스가 가장 잘 보였던 이미지에서 주변을 잘라 저장.
        # 크롭에 사람이 보이면 YOLO 미검출 문제, 빈 공간이면 GT 측 문제.
        if args.save_fp_crops and status in ("FP_CANDIDATE", "FP_LOW_SUPPORT"):
            cand = [r for r in labeled_recs if r["judgeable"] and r["box2d"] is not None]

            if len(cand) > 0:
                best_rec = max(cand, key=lambda r: r["visible_frac"])
                crop_img = cv2.imread(best_rec["image_path"], cv2.IMREAD_COLOR)

                if crop_img is not None:
                    (uw, uh, fh, fw, yfov, pfov, c0t, c1t, c1x) = best_rec["unwrap_params"]

                    # ----- 박스 근거 LiDAR 포인트를 같은 체인으로 투영 -----
                    # 색 = 카메라 거리 (노랑=가까움, 보라=멈).
                    # 가까운 점은 시선상 천장/벽 '위에' 그려지는 게 정상(깊이 소실).
                    n_drawn = 0

                    if pts_pre_all is not None:
                        pts_in = points_in_box7(pts_pre_all, lb["box7"])

                        if len(pts_in) > 0:
                            pts_in = pts_in[:3000]
                            p_origin = inverse_preprocess_points(pts_in, row)
                            p_world = transform_points(p_origin, T_world_origin)
                            p_lidar = transform_points(p_world, best_rec["T_lidar_target_world"])
                            p_imu = transform_points(p_lidar, T_li)

                            for cam_i, (T_ic, ctop, xoff) in enumerate(
                                    [(T_ic0, c0t, 0), (T_ic1, c1t, c1x)]):
                                p_cam = transform_points(p_imu, T_ic)
                                pu, pv, pvalid = project_cam_points_to_unwrap(
                                    p_cam, uw, uh, yfov, pfov,
                                    crop_top=ctop, final_h=fh)
                                pu = pu + xoff

                                rng = np.linalg.norm(p_cam, axis=1)
                                rng_n = np.clip((rng - 0.5) / (15.0 - 0.5), 0, 1)
                                vals = ((1.0 - rng_n) * 255).astype(np.uint8)

                                for k in np.where(pvalid)[0]:
                                    # 가까움(노랑 0,255,255) -> 멈(보라 255,0,255), BGR
                                    color = (int(255 - vals[k]), int(vals[k]), 255)
                                    cv2.circle(crop_img, (int(pu[k]), int(pv[k])),
                                               3, color, -1)
                                    n_drawn += 1

                    # ----- 그 이미지의 YOLO 박스(파랑) -----
                    for yb in best_rec.get("yolo_boxes", []):
                        cv2.rectangle(crop_img, (int(yb[0]), int(yb[1])),
                                      (int(yb[2]), int(yb[3])), (255, 128, 0), 3)

                    bx1, by1, bx2, by2 = [int(v) for v in best_rec["box2d"]]
                    m = args.fp_crop_margin
                    cx1 = max(bx1 - m, 0)
                    cy1 = max(by1 - m, 0)
                    cx2 = min(bx2 + m, crop_img.shape[1] - 1)
                    cy2 = min(by2 + m, crop_img.shape[0] - 1)

                    crop = crop_img[cy1:cy2, cx1:cx2].copy()
                    cv2.rectangle(crop, (bx1 - cx1, by1 - cy1),
                                  (bx2 - cx1, by2 - cy1), (0, 0, 255), 3)
                    cv2.putText(crop, f"support_pts={n_support}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                (0, 0, 255), 2)

                    crop_dir = os.path.join(output_root, "fp_crops")
                    os.makedirs(crop_dir, exist_ok=True)

                    crop_name = (f"fp_{scene_name}_{submap_id}_b{bi}"
                                 f"_s{lb['score']:.2f}_{best_rec['image_ts']}.jpg")
                    safe_imwrite(os.path.join(crop_dir, crop_name), crop)

        # viz 이미지에서 보이는 박스만 그 위치에 그림
        viz_box2d = None

        if viz_rec is not None and viz_rec["box2d"] is not None and viz_rec["visible"]:
            viz_box2d = [int(v) for v in viz_rec["box2d"]]
            color = status_colors[status]

            cv2.rectangle(out, (viz_box2d[0], viz_box2d[1]),
                          (viz_box2d[2], viz_box2d[3]), color, 3)
            cv2.putText(out, f"{bi}:{lb['score']:.2f}",
                        (viz_box2d[0], max(viz_box2d[1] - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        csv_writer.writerow([
            scene_name, submap_id, frame_stem, viz_ts_raw, bi,
            lb["name"], f"{lb['score']:.4f}",
            *[f"{v:.4f}" for v in lb["box7"]],
            status,
            n_checked, n_visible, n_match,
            ";".join(matched_ts),
            f"{best_iou:.3f}",
            viz_rec["cam"] if viz_rec else -1,
            *(viz_box2d if viz_box2d else ["", "", "", ""]),
            n_support,
        ])

    # ---------- 저장 ----------
    output_name = f"fusion_{scene_name}_{submap_id}_{viz_ts_raw}.jpg"
    output_path = os.path.join(output_root, output_name)

    if not safe_imwrite(output_path, out):
        raise RuntimeError(f"저장 실패: {output_path}")

    print(f"[INFO] MATCHED {counts['MATCHED']} / TRAIL {counts['MATCHED_TRAIL']} / "
          f"FP후보 {counts['FP_CANDIDATE']} / 저지지FP {counts['FP_LOW_SUPPORT']} / "
          f"판정불가 {counts['NOT_VISIBLE']}")
    print(f"[INFO] saved: {output_path}")

    return counts


# ============================================================
# main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="PointPillars 박스를 파노라마에 투영해 YOLO 사람 박스와 매칭, FP 후보 판정")

    parser.add_argument("--submap-id", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--scene-name", default=None)

    parser.add_argument("--raw-submap-root", default="/home/a/glim_data/submap")
    parser.add_argument("--openpcdet-root", default="/home/a/OpenPCDet/data/glim_10m")
    parser.add_argument("--panorama-root", default="/home/a/yolo/dataset/stitched_image")
    parser.add_argument("--output-root", default="/home/a/yolo/fusion_result")
    parser.add_argument("--extrinsic-yaml",
                        default="/home/a/deepinsight/data/260319/학연산_2026-03-19-161259/calib/config/imu_camera0.yaml")

    # LiDAR 박스 입력 (둘 중 하나)
    parser.add_argument("--result-pkl", default=None,
                        help="OpenPCDet result.pkl 경로")
    parser.add_argument("--boxes-root", default=None,
                        help="{frame_stem}.npy 박스 파일 디렉토리")
    parser.add_argument("--lidar-class", action="append", default=None,
                        help="사용할 LiDAR 클래스명 (반복 지정 가능, 기본: Pedestrian)")
    parser.add_argument("--score-thresh", type=float, default=0.3)
    parser.add_argument("--z-bottom", action="store_true",
                        help="박스 z가 중심이 아니라 바닥 기준일 때")

    # YOLO 입력
    parser.add_argument("--yolo-labels-dir", required=True,
                        help="YOLO txt 라벨 디렉토리 (이미지와 같은 stem)")
    parser.add_argument("--yolo-person-class", type=int, default=0)
    parser.add_argument("--yolo-conf", type=float, default=0.25)

    # 매칭 파라미터
    parser.add_argument("--iou-thresh", type=float, default=0.2)
    parser.add_argument("--no-center-match", action="store_true",
                        help="중심 포함 기준 매칭 비활성화 (IoU만 사용)")
    parser.add_argument("--min-visible-frac", type=float, default=0.3,
                        help="박스 샘플 중 이 비율 이상 화면에 보여야 FP 판정 대상")
    parser.add_argument("--edge-samples", type=int, default=3,
                        help="박스 모서리당 보간 샘플 수")
    parser.add_argument("--single-image", action="store_true",
                        help="구간 전체 대신 대표 시각 이미지 한 장과만 매칭 (구버전 동작)")
    parser.add_argument("--max-images", type=int, default=20,
                        help="submap 구간 내에서 매칭에 사용할 최대 이미지 수 (균등 샘플링)")
    parser.add_argument("--min-judge-range", type=float, default=2.0,
                        help="카메라에서 이 거리(m) 미만의 박스는 해당 이미지에서 판정 불가 처리 "
                             "(촬영자/극단 왜곡 가드)")
    parser.add_argument("--seam-guard-px", type=float, default=300.0,
                        help="파노라마 이음새(u=0, cam경계, 우측끝)에서 이 거리(px) 이내로 "
                             "투영된 박스는 해당 이미지에서 FP 근거 제외 (매칭은 수행)")
    parser.add_argument("--min-fp-evidence", type=int, default=2,
                        help="FP_CANDIDATE 판정에 필요한 최소 judgeable 이미지 수. "
                             "이보다 적게 보인 박스는 NOT_VISIBLE로 유지")
    parser.add_argument("--min-support-points", type=int, default=10,
                        help="박스 지지 점이 이 수 이하면 FP_LOW_SUPPORT로 무조건 FP 처리. "
                             "-1이면 비활성화")
    parser.add_argument("--save-fp-crops", action="store_true",
                        help="FP_CANDIDATE 박스의 투영 위치를 이미지에서 잘라 "
                             "output-root/fp_crops/에 저장 (육안 리뷰용)")
    parser.add_argument("--fp-crop-margin", type=int, default=200,
                        help="FP 크롭 시 박스 주변 여백 (px)")

    parser.add_argument("--max-image-time-diff", type=float, default=0.10)
    parser.add_argument("--invert-t-lidar-imu", action="store_true")
    parser.add_argument("--invert-imu-cam", action="store_true")
    parser.add_argument("--yaml-key", default=None)
    parser.add_argument("--yaml-index", type=int, default=None)

    args = parser.parse_args()

    if not args.all and args.submap_id is None:
        parser.error("--submap-id 또는 --all 필요")

    if args.all and args.scene_name is None:
        parser.error("--all 모드에는 --scene-name 필요")

    if (args.result_pkl is None) == (args.boxes_root is None):
        parser.error("--result-pkl 또는 --boxes-root 중 정확히 하나를 지정하세요")

    lidar_classes = args.lidar_class if args.lidar_class else ["Pedestrian"]

    raw_submap_root = os.path.abspath(os.path.expanduser(args.raw_submap_root))
    openpcdet_root = os.path.abspath(os.path.expanduser(args.openpcdet_root))
    panorama_root = os.path.abspath(os.path.expanduser(args.panorama_root))
    output_root = os.path.abspath(os.path.expanduser(args.output_root))

    os.makedirs(output_root, exist_ok=True)

    print("\n========== SETUP ==========")

    mapping_csv = os.path.join(openpcdet_root, "frame_mapping.csv")
    rows = load_mapping_csv(mapping_csv)
    print(f"[INFO] mapping_csv: {mapping_csv} ({len(rows)} rows)")

    T_imu_to_cam0_raw = load_yaml_transform(
        args.extrinsic_yaml, yaml_key=args.yaml_key, yaml_index=args.yaml_index)

    boxes_by_frame = None

    if args.result_pkl is not None:
        boxes_by_frame = load_lidar_boxes_from_pkl(
            args.result_pkl, lidar_classes, args.score_thresh)

    if args.all:
        target_rows = collect_scene_rows(rows, args.scene_name)
        print(f"[INFO] 배치 대상 submap: {len(target_rows)}개")
    else:
        target_rows = [find_mapping_row(rows, args.submap_id, scene_name=args.scene_name)]

    scene_name = args.scene_name if args.scene_name else target_rows[0].get("scene_name", "")

    pano_candidates = build_panorama_candidates(panorama_root, scene_name)

    ctx = {
        "raw_submap_root": raw_submap_root,
        "output_root": output_root,
        "mapping_csv_dir": os.path.dirname(mapping_csv),
        "pano_candidates": pano_candidates,
        "T_imu_to_cam0_raw": T_imu_to_cam0_raw,
        "boxes_by_frame": boxes_by_frame,
    }

    csv_path = os.path.join(output_root, f"fusion_results_{scene_name}.csv")
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "scene", "submap_id", "frame_stem", "viz_image_ts", "box_idx",
        "class", "score",
        "x", "y", "z", "dx", "dy", "dz", "heading",
        "status",
        "n_images_checked", "n_images_visible", "n_images_matched",
        "matched_image_ts", "best_iou",
        "viz_cam", "viz_u1", "viz_v1", "viz_u2", "viz_v2",
        "n_support_points",
    ])

    total = {"MATCHED": 0, "MATCHED_TRAIL": 0, "FP_CANDIDATE": 0,
             "FP_LOW_SUPPORT": 0, "NOT_VISIBLE": 0}
    skipped = []
    failed = []

    for i, row in enumerate(target_rows):
        submap_id = str(row.get("original_frame_name", "")).zfill(6)

        print(f"\n========== [{i + 1}/{len(target_rows)}] submap {submap_id} ==========")

        try:
            counts = process_submap(args, row, scene_name, ctx, csv_writer)

            for k in total:
                total[k] += counts[k]

        except SkipSubmap as e:
            print(f"[SKIP] {submap_id}: {e}")
            skipped.append((submap_id, str(e)))

        except Exception as e:
            print(f"[FAIL] {submap_id}: {type(e).__name__}: {e}")
            failed.append((submap_id, str(e)))

            if not args.all:
                csv_file.close()
                raise

    csv_file.close()

    print("\n========== DONE ==========")
    print(f"scene                : {scene_name}")
    print(f"MATCHED (현재 매칭)  : {total['MATCHED']}")
    print(f"MATCHED_TRAIL (흔적) : {total['MATCHED_TRAIL']}")
    print(f"FP_CANDIDATE         : {total['FP_CANDIDATE']}")
    print(f"FP_LOW_SUPPORT       : {total['FP_LOW_SUPPORT']}")
    print(f"NOT_VISIBLE          : {total['NOT_VISIBLE']}")
    print(f"건너뜀 submap        : {len(skipped)}")
    print(f"실패 submap          : {len(failed)}")
    print(f"결과 CSV             : {csv_path}")
    print(f"시각화 폴더          : {output_root}")

    for sid, reason in skipped:
        print(f"  [skip] {sid}: {reason}")

    for sid, reason in failed:
        print(f"  [fail] {sid}: {reason}")

    print("==========================\n")


if __name__ == "__main__":
    main()