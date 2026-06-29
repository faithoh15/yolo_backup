#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ============================================================
# 실행 방법
# ============================================================
#
# 기본 실행:
#
# python project_submap_to_panorama_auto.py \
#   --submap-id 000020
#
# 특정 시나리오를 강제로 지정:
#
# python project_submap_to_panorama_auto.py \
#   --submap-id 000020 \
#   --scene-name 학연산
#
# 결과가 완전히 어긋나면:
#
# python project_submap_to_panorama_auto.py \
#   --submap-id 000020 \
#   --scene-name 학연산 \
#   --invert-t-lidar-imu
#
# 기본 경로:
#   원본 submap root      : /home/a/glim_data/submap
#   PointPillars 데이터  : /home/a/OpenPCDet/data/glim_10m
#   파노라마 이미지 root : /home/a/yolo/dataset/stitched_image
#   calibration yaml     : /home/a/deepinsight/data/260319/학연산_2026-03-19-161259/calib/config/imu_camera0.yaml
#   결과 저장 root       : /home/a/yolo/projection_result
#
# ============================================================

import os
import re
import csv
import cv2
import yaml
import glob
import argparse
import numpy as np


# ============================================================
# 기본 유틸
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

    # nanosecond
    if ts > 1e17:
        return ts / 1e9

    # microsecond
    if ts > 1e14:
        return ts / 1e6

    return ts


def get_stem(path):
    return os.path.splitext(os.path.basename(str(path)))[0]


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


def find_mapping_row(rows, submap_id, scene_name=None):
    """
    submap_id 해석 방식:

    scene_name이 주어진 경우:
        submap_id = 원본 submap 번호
        즉 frame_mapping.csv의 original_frame_name과 먼저 비교

    scene_name이 없는 경우:
        submap_id = 전처리된 global frame_stem 또는 frame_id로 비교
    """

    submap_id = str(submap_id)
    submap_id_zfill = submap_id.zfill(6)

    try:
        submap_id_int = int(submap_id)
    except Exception:
        submap_id_int = None

    matched_original = []
    matched_frame_stem = []

    for row in rows:
        row_scene = str(row.get("scene_name", ""))
        frame_stem = str(row.get("frame_stem", "")).zfill(6)
        frame_id = str(row.get("frame_id", ""))
        original_frame_name = str(row.get("original_frame_name", "")).zfill(6)

        # scene_name이 있으면 해당 scene만 사용
        if scene_name is not None and scene_name != "":
            if row_scene != scene_name and scene_name not in row_scene:
                continue

        # 1순위: 원본 submap 번호
        if original_frame_name == submap_id_zfill:
            matched_original.append(row)
            continue

        # 2순위: 전처리된 frame_stem 또는 frame_id
        ok_frame = False

        if frame_stem == submap_id_zfill:
            ok_frame = True

        if submap_id_int is not None:
            try:
                if submap_id_int == int(float(frame_id)):
                    ok_frame = True
            except Exception:
                pass

        if ok_frame:
            matched_frame_stem.append(row)

    if len(matched_original) > 0:
        if len(matched_original) > 1:
            print("[WARN] original_frame_name 기준으로 여러 row가 매칭됨. 첫 번째 row 사용.")
        return matched_original[0]

    if len(matched_frame_stem) > 0:
        if len(matched_frame_stem) > 1:
            print("[WARN] frame_stem/frame_id 기준으로 여러 row가 매칭됨. 첫 번째 row 사용.")
        return matched_frame_stem[0]

    raise RuntimeError(
        f"frame_mapping.csv에서 scene_name={scene_name}, submap_id={submap_id}를 찾지 못했습니다.\n"
        f"확인 필요: scene_name 또는 original_frame_name 값이 실제 CSV와 맞는지 확인하세요."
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
        [
            row_float(row, "R_level_00", 1.0),
            row_float(row, "R_level_01", 0.0),
            row_float(row, "R_level_02", 0.0),
        ],
        [
            row_float(row, "R_level_10", 0.0),
            row_float(row, "R_level_11", 1.0),
            row_float(row, "R_level_12", 0.0),
        ],
        [
            row_float(row, "R_level_20", 0.0),
            row_float(row, "R_level_21", 0.0),
            row_float(row, "R_level_22", 1.0),
        ],
    ], dtype=np.float64)

    return R


# ============================================================
# points / data.txt 자동 탐색
# ============================================================

def find_points_file(openpcdet_root, submap_id):
    submap_id = str(submap_id).zfill(6)

    candidates = [
        os.path.join(openpcdet_root, "points", f"{submap_id}.npy"),
        os.path.join(openpcdet_root, "points", f"{submap_id}.bin"),
        os.path.join(openpcdet_root, "training", "velodyne", f"{submap_id}.npy"),
        os.path.join(openpcdet_root, "training", "velodyne", f"{submap_id}.bin"),
    ]

    for p in candidates:
        if os.path.exists(p):
            return p

    matches = []

    for root, _, files in os.walk(openpcdet_root):
        for f in files:
            if f == f"{submap_id}.npy" or f == f"{submap_id}.bin":
                matches.append(os.path.join(root, f))

    if len(matches) == 0:
        raise FileNotFoundError(f"point file을 찾지 못했습니다: {submap_id}")

    return sorted(matches)[0]


def find_data_txt(row, raw_submap_root, mapping_csv_dir):
    """
    우선순위:
      1. frame_mapping.csv 안의 data_txt
      2. /home/a/glim_data/submap/{scene_name}/dump/{original_frame_name}/data.txt
      3. pcd_path 기준 주변 dump 탐색
    """

    csv_data_txt = resolve_path(row.get("data_txt", ""), base_dir=mapping_csv_dir)

    if csv_data_txt is not None and os.path.exists(csv_data_txt):
        return csv_data_txt

    scene_name = row.get("scene_name", "")
    original_frame_name = row.get("original_frame_name", "")

    candidates = []

    if scene_name != "" and original_frame_name != "":
        candidates.append(
            os.path.join(raw_submap_root, scene_name, "dump", original_frame_name, "data.txt")
        )

        candidates.append(
            os.path.join(raw_submap_root, scene_name, "dump", str(original_frame_name).zfill(6), "data.txt")
        )

    pcd_path = resolve_path(row.get("pcd_path", ""), base_dir=mapping_csv_dir)

    if pcd_path is not None:
        parts = pcd_path.split(os.sep)

        for i, part in enumerate(parts):
            if part == "point":
                scene_dir = os.sep.join(parts[:i])
                frame_stem = get_stem(pcd_path)

                candidates.append(os.path.join(scene_dir, "dump", frame_stem, "data.txt"))
                candidates.append(os.path.join(scene_dir, "dump", str(frame_stem).zfill(6), "data.txt"))

    for p in candidates:
        if p is not None and os.path.exists(p):
            return p

    raise FileNotFoundError(
        "data.txt를 찾지 못했습니다.\n"
        f"  csv data_txt: {csv_data_txt}\n"
        f"  raw_submap_root: {raw_submap_root}\n"
        f"  scene_name: {scene_name}\n"
        f"  original_frame_name: {original_frame_name}"
    )


def load_pcd_xyz(pcd_path):
    """
    .pcd 파일에서 x, y, z만 읽는다. (ascii / binary 지원, binary_compressed 미지원)
    open3d 없이 동작하도록 직접 파싱.
    """
    with open(pcd_path, "rb") as f:
        header = {}
        header_lines = 0

        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            header_lines += 1

            if line.startswith("#") or line == "":
                continue

            key, _, value = line.partition(" ")
            header[key.upper()] = value

            if key.upper() == "DATA":
                break

            if header_lines > 100:
                raise RuntimeError(f"pcd header 파싱 실패: {pcd_path}")

        fields = header["FIELDS"].split()
        sizes = [int(v) for v in header["SIZE"].split()]
        types = header["TYPE"].split()
        counts = [int(v) for v in header.get("COUNT", " ".join(["1"] * len(fields))).split()]
        num_points = int(header["POINTS"])
        data_mode = header["DATA"].lower()

        type_map = {("F", 4): "f4", ("F", 8): "f8",
                    ("I", 1): "i1", ("I", 2): "i2", ("I", 4): "i4",
                    ("U", 1): "u1", ("U", 2): "u2", ("U", 4): "u4"}

        if data_mode == "ascii":
            arr = np.loadtxt(f, dtype=np.float64, max_rows=num_points)

            if arr.ndim == 1:
                arr = arr.reshape(1, -1)

            col = 0
            cols = {}

            for name, c in zip(fields, counts):
                cols[name] = col
                col += c

            pts = np.stack([arr[:, cols["x"]], arr[:, cols["y"]], arr[:, cols["z"]]], axis=1)

        elif data_mode == "binary":
            dtype_fields = []

            for name, size, t, c in zip(fields, sizes, types, counts):
                np_t = type_map.get((t, size))

                if np_t is None:
                    raise RuntimeError(f"지원하지 않는 pcd field type: {t}{size}")

                if c == 1:
                    dtype_fields.append((name, np_t))
                else:
                    dtype_fields.append((name, np_t, (c,)))

            dt = np.dtype(dtype_fields)
            raw = np.frombuffer(f.read(dt.itemsize * num_points), dtype=dt, count=num_points)
            pts = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)

        else:
            raise RuntimeError(
                f"pcd DATA={data_mode}는 지원하지 않습니다 (binary_compressed는 "
                f"pcl_convert_pcd_ascii_binary 등으로 변환 필요): {pcd_path}"
            )

    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]

    print(f"[INFO] pcd loaded: {num_points} -> valid {len(pts)} points ({pcd_path})")

    return pts


def load_points_xyz(point_path, bin_dim=4):
    ext = os.path.splitext(point_path)[1].lower()

    if ext == ".pcd":
        return load_pcd_xyz(point_path)

    if ext == ".npy":
        arr = np.load(point_path)

        if arr.ndim != 2 or arr.shape[1] < 3:
            raise RuntimeError(f"npy point cloud shape 오류: {arr.shape}")

        pts = arr[:, :3].astype(np.float64)
        print(f"[INFO] npy loaded: {arr.shape}")

    elif ext == ".bin":
        arr = np.fromfile(point_path, dtype=np.float32)

        if arr.size % bin_dim != 0:
            raise RuntimeError(f"bin size가 bin_dim={bin_dim}으로 나누어 떨어지지 않습니다.")

        arr = arr.reshape(-1, bin_dim)
        pts = arr[:, :3].astype(np.float64)
        print(f"[INFO] bin loaded: {arr.shape}")

    else:
        raise RuntimeError(f"지원하지 않는 point file 형식: {ext}")

    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]

    print(f"[INFO] valid xyz points: {len(pts)}")

    return pts


def inverse_pointpillars_preprocess(points_preprocessed, row):
    """
    전처리 역변환.

    forward:
        points_level[:, :3] = points_lidar[:, :3] @ R_level.T
        points_level[:, 2] -= ground_z_before_shift

    inverse:
        z += ground_z_before_shift
        points = points @ R_level
    """

    pts = points_preprocessed[:, :3].astype(np.float64).copy()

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
# data.txt parsing
# ============================================================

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
    num_frames = None

    i = 0
    current_frame = None

    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("frame_id:") and representative_frame_id is None:
            try:
                representative_frame_id = int(line.split(":", 1)[1].strip())
            except Exception:
                pass

        elif line.startswith("num_frames:") and num_frames is None:
            try:
                num_frames = int(line.split(":", 1)[1].strip())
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
            current_frame = {
                "name": line,
                "id": None,
                "stamp": None,
                "T_world_lidar": None,
            }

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
        print("[WARN] T_world_origin 없음. identity 사용.")
        T_world_origin = np.eye(4, dtype=np.float64)

    if T_lidar_imu is None:
        print("[WARN] T_lidar_imu 없음. identity 사용.")
        T_lidar_imu = np.eye(4, dtype=np.float64)

    if len(frames) == 0:
        raise RuntimeError(f"data.txt에서 frame 정보를 찾지 못했습니다: {data_txt}")

    print(f"[INFO] parsed frames: {len(frames)}")
    print(f"[INFO] representative_frame_id: {representative_frame_id}")
    print(f"[INFO] num_frames: {num_frames}")

    return T_world_origin, T_lidar_imu, frames, representative_frame_id


def find_representative_frame(frames, representative_frame_id):
    if representative_frame_id is not None:
        for f in frames:
            if f["id"] == representative_frame_id:
                return f

    return frames[0]


def find_closest_frame_by_timestamp(frames, target_stamp_sec):
    stamps = np.array([f["stamp"] for f in frames], dtype=np.float64)
    idx = int(np.argmin(np.abs(stamps - target_stamp_sec)))

    frame = frames[idx]
    diff = abs(frame["stamp"] - target_stamp_sec)

    print(f"[INFO] target timestamp sec : {target_stamp_sec:.9f}")
    print(f"[INFO] closest lidar id     : {frame['id']}")
    print(f"[INFO] closest lidar stamp  : {frame['stamp']:.9f}")
    print(f"[INFO] lidar time diff      : {diff:.9f} sec")

    return frame, diff


# ============================================================
# panorama image / meta search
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
    """
    panorama_root 아래의 이미지 후보 목록을 한 번만 스캔해서 캐시.
    배치 모드에서 submap마다 디렉토리를 다시 걷지 않기 위함.
    """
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

                if "projected" in f.lower():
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


def find_closest_panorama_image(panorama_root, target_stamp_sec, scene_name=None):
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

                if "projected" in f.lower():
                    continue

                path = os.path.join(root, f)
                ts_raw = extract_timestamp_from_name(path)

                if ts_raw is None:
                    continue

                ts_sec = timestamp_to_sec(ts_raw)
                real_diff = abs(ts_sec - target_stamp_sec)

                candidates.append({
                    "path": path,
                    "timestamp_raw": ts_raw,
                    "timestamp_sec": ts_sec,
                    "real_diff": real_diff,
                })

    if len(candidates) == 0:
        raise FileNotFoundError(
            f"panorama image를 찾지 못했습니다. panorama_root={panorama_root}, scene_name={scene_name}"
        )

    candidates = sorted(candidates, key=lambda x: x["real_diff"])
    best = candidates[0]

    print("[INFO] closest panorama image")
    print(f"  path      : {best['path']}")
    print(f"  image ts  : {best['timestamp_raw']}")
    print(f"  time diff : {best['real_diff']:.9f} sec")

    return best["path"], best["timestamp_raw"], best["timestamp_sec"], best["real_diff"]


def find_meta_for_panorama(image_path, image_timestamp_raw):
    image_dir = os.path.dirname(image_path)

    exact = os.path.join(image_dir, f"{image_timestamp_raw}_meta.npz")

    if os.path.exists(exact):
        return exact

    matches = glob.glob(os.path.join(image_dir, f"*{image_timestamp_raw}*_meta.npz"))

    if len(matches) > 0:
        return sorted(matches)[0]

    matches = []

    for root, _, files in os.walk(image_dir):
        for f in files:
            if f.endswith(".npz") and image_timestamp_raw in f and "meta" in f:
                matches.append(os.path.join(root, f))

    if len(matches) == 0:
        raise FileNotFoundError(f"meta npz를 찾지 못했습니다: timestamp={image_timestamp_raw}")

    return sorted(matches)[0]


# ============================================================
# coordinate transform
# ============================================================

def transform_points(points, T):
    pts_h = np.hstack([
        points,
        np.ones((points.shape[0], 1), dtype=np.float64)
    ])

    out = (T @ pts_h.T).T

    return out[:, :3]


def filter_points_by_range(points, min_range=0.5, max_range=50.0):
    dist = np.linalg.norm(points, axis=1)

    mask = (
        np.isfinite(points).all(axis=1) &
        (dist >= min_range) &
        (dist <= max_range)
    )

    return points[mask]


# ============================================================
# calibration
# ============================================================

def normalize_se3(T, source=""):
    """
    4x4 변환행렬 정규화.

    1) column-major(전치) 저장 감지:
       마지막 행이 [0,0,0,1]이 아닌데 마지막 열이 [0,0,0,1]이면
       Eigen 스타일 column-major 덤프이므로 transpose.
    2) 회전 부분 직교성 검증 (아니면 경고)
    """
    T = np.asarray(T, dtype=np.float64)

    bottom_ok = np.allclose(T[3, :], [0, 0, 0, 1], atol=1e-5)
    lastcol_ok = np.allclose(T[:, 3], [0, 0, 0, 1], atol=1e-5)

    if not bottom_ok and lastcol_ok:
        print(f"[INFO] {source}: column-major(전치) 레이아웃 감지 -> transpose 적용")
        T = T.T.copy()
    elif not bottom_ok and not lastcol_ok:
        print(f"[WARN] {source}: 마지막 행/열이 모두 [0,0,0,1]이 아닙니다. "
              "올바른 SE(3) 행렬이 아닐 수 있습니다.")

    R = T[:3, :3]

    if not np.allclose(R @ R.T, np.eye(3), atol=1e-3):
        print(f"[WARN] {source}: 회전 부분이 직교행렬이 아닙니다. "
              f"det={np.linalg.det(R):.4f}")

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

            if "rotation" in obj and "translation" in obj:
                R = np.array(obj["rotation"], dtype=np.float64).reshape(3, 3)
                t = np.array(obj["translation"], dtype=np.float64).reshape(3)

                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3] = t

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

    print("[INFO] YAML transform candidates:")

    for i, (p, _) in enumerate(candidates):
        print(f"  [{i}] {p}")

    # 선택 우선순위:
    # 1) --yaml-index 로 직접 지정
    # 2) --yaml-key 문자열이 path에 포함되는 첫 후보
    # 3) T_cam_imu / cam_imu / extrinsic 같은 익숙한 키 우선
    # 4) 그래도 없으면 첫 번째 후보 (기존 동작)
    path, T = None, None

    if yaml_index is not None:
        if yaml_index < 0 or yaml_index >= len(candidates):
            raise RuntimeError(
                f"--yaml-index {yaml_index} 범위 초과 (후보 {len(candidates)}개)"
            )
        path, T = candidates[yaml_index]

    elif yaml_key is not None and yaml_key != "":
        for p, cand_T in candidates:
            if yaml_key.lower() in p.lower():
                path, T = p, cand_T
                break

        if path is None:
            raise RuntimeError(
                f"--yaml-key '{yaml_key}' 와 매칭되는 후보가 없습니다. "
                "위에 출력된 candidates 목록을 확인하세요."
            )

    else:
        preferred_keys = ["t_cam_imu", "t_imu_cam", "cam_imu", "imu_cam", "extrinsic"]

        for key in preferred_keys:
            for p, cand_T in candidates:
                if key in p.lower():
                    path, T = p, cand_T
                    break
            if path is not None:
                break

        if path is None:
            path, T = candidates[0]
            print("[WARN] 익숙한 키를 찾지 못해 첫 번째 후보를 사용합니다. "
                  "--yaml-key 또는 --yaml-index 로 명시하는 것을 권장합니다.")

    print(f"[INFO] selected YAML transform: {path}")

    T = normalize_se3(T, source=path)
    print(T)

    return T


def make_T_imu_to_cam1(T_imu_to_cam0):
    cam0_pose = np.eye(4, dtype=np.float64)

    cam1_pose = np.array([
        -0.99996716046216128, 0.0022443265198163749, 0.0077872328663178116, 0.00066739985531416232,
         0.0019384446072048811, 0.99923469233626983, -0.03906753209692674, -0.001925535560383022,
        -0.0078689535356748774, -0.039051154017673423, -0.99920622843342044, -0.10327724585099531,
         0, 0, 0, 1
    ], dtype=np.float64).reshape(4, 4)

    T_imu_to_cam1 = np.linalg.inv(cam1_pose) @ cam0_pose @ T_imu_to_cam0

    return T_imu_to_cam1


# ============================================================
# projection
# ============================================================

def project_cam_points_to_unwrap(points_cam,
                                 unwrap_w,
                                 unwrap_h,
                                 yaw_fov_deg,
                                 pitch_fov_deg,
                                 crop_top=0,
                                 final_h=None):
    x = points_cam[:, 0]
    y = points_cam[:, 1]
    z = points_cam[:, 2]

    front = z > 0

    yaw = np.arctan2(x, z)
    pitch = np.arctan2(y, np.sqrt(x ** 2 + z ** 2))

    yaw_min = -np.deg2rad(yaw_fov_deg) / 2.0
    yaw_max =  np.deg2rad(yaw_fov_deg) / 2.0

    pitch_min = -np.deg2rad(pitch_fov_deg) / 2.0
    pitch_max =  np.deg2rad(pitch_fov_deg) / 2.0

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


def color_by_depth(points_cam, min_depth=0.5, max_depth=40.0):
    # z(정면 거리)가 아니라 실제 거리(range) 기준으로 색을 칠한다.
    # 180도 파노라마에서는 측면 점들이 멀어도 z가 0에 가까워서
    # z 기준으로 칠하면 전부 같은 색(노란색)이 되어 버림.
    rng = np.linalg.norm(points_cam, axis=1)

    r_clip = np.clip(rng, min_depth, max_depth)
    norm = (r_clip - min_depth) / (max_depth - min_depth)
    norm = 1.0 - norm

    val = (norm * 255).astype(np.uint8)

    colors = np.zeros((len(rng), 3), dtype=np.uint8)
    colors[:, 0] = 255 - val
    colors[:, 1] = val
    colors[:, 2] = 255

    return colors


def print_projection_stats(tag, points_cam):
    """
    extrinsic 방향이 맞는지 판단하기 위한 간단한 진단 출력.
    front ratio가 비정상적으로 낮거나(0.1 이하)
    pitch 분포가 한쪽으로 쏠려 있으면 변환 방향이 틀렸을 가능성이 높다.
    """
    x = points_cam[:, 0]
    y = points_cam[:, 1]
    z = points_cam[:, 2]

    n = len(points_cam)

    if n == 0:
        print(f"[STAT] {tag}: 점 없음")
        return

    front_ratio = np.count_nonzero(z > 0) / n

    yaw = np.rad2deg(np.arctan2(x, z))
    pitch = np.rad2deg(np.arctan2(y, np.sqrt(x ** 2 + z ** 2)))
    rng = np.linalg.norm(points_cam, axis=1)

    print(
        f"[STAT] {tag}: n={n}, front(z>0)={front_ratio:.2%}, "
        f"yaw[{yaw.min():.0f},{yaw.max():.0f}] med={np.median(yaw):.0f}, "
        f"pitch[{pitch.min():.0f},{pitch.max():.0f}] med={np.median(pitch):.0f}, "
        f"range med={np.median(rng):.1f}m"
    )


def euler_deg_to_R(rx_deg, ry_deg, rz_deg):
    """
    Rz @ Ry @ Rx 순서로 적용되는 회전행렬 (degree 입력)
    """
    rx = np.deg2rad(rx_deg)
    ry = np.deg2rad(ry_deg)
    rz = np.deg2rad(rz_deg)

    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx), np.cos(rx)],
    ])
    Ry = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)],
    ])
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz), np.cos(rz), 0],
        [0, 0, 1],
    ])

    return Rz @ Ry @ Rx


def generate_axis_rotations():
    """
    det = +1 인 축 순열 회전행렬 24개 생성.

    IMU/LiDAR(x전방, z위)와 카메라(z전방, y아래)처럼
    좌표축 관례가 다를 때 가능한 모든 '깨끗한' 축 매핑을 의미한다.

    반환: [(label, R(3x3)), ...]
    """
    import itertools

    axis_names = ["x", "y", "z"]
    results = []

    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3), dtype=np.float64)

            for new_axis, (old_axis, s) in enumerate(zip(perm, signs)):
                R[new_axis, old_axis] = s

            if np.linalg.det(R) < 0:
                continue

            label_parts = []

            for new_axis, (old_axis, s) in enumerate(zip(perm, signs)):
                sign_str = "" if s > 0 else "-"
                label_parts.append(
                    f"{axis_names[new_axis]}={sign_str}{axis_names[old_axis]}"
                )

            results.append((",".join(label_parts), R))

    return results


def draw_points(image, u, v, valid, colors, radius=2):
    out = image.copy()

    uu = u[valid].astype(np.int32)
    vv = v[valid].astype(np.int32)
    cc = colors[valid]

    for px, py, color in zip(uu, vv, cc):
        if 0 <= px < out.shape[1] and 0 <= py < out.shape[0]:
            cv2.circle(
                out,
                (int(px), int(py)),
                radius,
                (int(color[0]), int(color[1]), int(color[2])),
                -1
            )

    return out


# ============================================================
# per-submap processing
# ============================================================

class SkipSubmap(Exception):
    """배치 모드에서 해당 submap을 건너뛰어야 할 때 사용"""
    pass


def process_submap(args, row, scene_name, ctx):
    """
    submap 하나를 투영해서 저장.

    ctx (배치에서 재사용하는 공용 리소스):
        raw_submap_root, openpcdet_root, output_root, mapping_csv_dir
        pano_candidates   : build_panorama_candidates() 결과
        T_imu_to_cam0_raw : load_yaml_transform() 결과
        R_manual          : --extra-euler 회전 (없으면 None)

    반환: output_path (str)
    """
    raw_submap_root = ctx["raw_submap_root"]
    openpcdet_root = ctx["openpcdet_root"]
    output_root = ctx["output_root"]
    mapping_csv_dir = ctx["mapping_csv_dir"]
    T_imu_to_cam0_raw = ctx["T_imu_to_cam0_raw"]
    R_manual = ctx["R_manual"]

    submap_id = str(row.get("original_frame_name", "")).zfill(6)
    preprocessed_id = str(row.get("frame_stem", "")).zfill(6)

    print(f"[INFO] submap_id            : {submap_id}")
    print(f"[INFO] frame_stem           : {row.get('frame_stem')}")
    print(f"[INFO] frame_id             : {row.get('frame_id')}")
    print(f"[INFO] input_coord          : {row.get('input_coord')}")

    # ---------- data.txt ----------
    data_txt = find_data_txt(row, raw_submap_root, mapping_csv_dir)
    print(f"[INFO] data_txt: {data_txt}")

    T_world_origin, T_lidar_imu, frames, representative_frame_id = parse_data_txt(data_txt)

    representative_frame = find_representative_frame(frames, representative_frame_id)
    representative_stamp_sec = representative_frame["stamp"]

    print(f"[INFO] representative frame id    : {representative_frame['id']}")
    print(f"[INFO] representative frame stamp : {representative_stamp_sec:.9f}")

    # ---------- panorama image / meta ----------
    image_path, image_ts_raw, image_ts_sec, image_time_diff = find_closest_from_candidates(
        ctx["pano_candidates"],
        target_stamp_sec=representative_stamp_sec
    )

    print(f"[INFO] closest panorama image: {os.path.basename(image_path)}")
    print(f"[INFO] image time diff       : {image_time_diff:.6f} sec")

    if image_time_diff > args.max_image_time_diff:
        msg = (
            f"representative timestamp와 panorama image timestamp 차이가 큽니다: "
            f"{image_time_diff:.6f} sec"
        )

        if args.all:
            # 배치에서는 매칭되는 이미지가 없는 submap으로 보고 건너뜀
            raise SkipSubmap(msg)

        print(f"[WARN] {msg}")

    # 결과 파일이 이미 있으면 건너뜀 (배치 재실행용)
    output_name = f"projected_{scene_name}_{submap_id}_{image_ts_raw}.jpg"
    output_path = os.path.join(output_root, output_name)

    if args.skip_existing and os.path.exists(output_path):
        raise SkipSubmap(f"이미 존재: {output_name}")

    # ---------- point cloud ----------
    if args.raw_pcd is not None:
        point_path = os.path.abspath(os.path.expanduser(args.raw_pcd))
    else:
        point_path = find_points_file(openpcdet_root, preprocessed_id)

    print(f"[INFO] point_path: {point_path}")

    meta_path = find_meta_for_panorama(image_path, image_ts_raw)
    print(f"[INFO] meta_path : {meta_path}")

    image = cv2.imread(image_path, cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(f"이미지 로드 실패: {image_path}")

    meta = np.load(meta_path)

    unwrap_w = int(meta["unwrap_w"])
    unwrap_h = int(meta["unwrap_h"])
    final_w = int(meta["final_w"])
    final_h = int(meta["final_h"])
    yaw_fov_deg = float(meta["yaw_fov_deg"])
    pitch_fov_deg = float(meta["pitch_fov_deg"])
    cam1_x_offset = int(meta["cam1_x_offset"])

    cam0_crop_top = int(meta["cam0_crop_top"]) if "cam0_crop_top" in meta.files else 0
    cam1_crop_top = int(meta["cam1_crop_top"]) if "cam1_crop_top" in meta.files else 0

    print(f"[INFO] image size      : {image.shape[1]} x {image.shape[0]}")
    print(f"[INFO] crop top        : cam0={cam0_crop_top}, cam1={cam1_crop_top}")

    target_lidar_frame, lidar_time_diff = find_closest_frame_by_timestamp(
        frames,
        target_stamp_sec=image_ts_sec
    )

    if lidar_time_diff > args.max_lidar_time_diff:
        print(
            f"[WARN] panorama image timestamp와 data.txt LiDAR timestamp 차이가 큽니다: "
            f"{lidar_time_diff:.6f} sec"
        )

    T_world_lidar_target = target_lidar_frame["T_world_lidar"]
    T_lidar_target_world = np.linalg.inv(T_world_lidar_target)

    # ---------- coordinate transform ----------
    if args.raw_pcd is not None:
        pts_input = load_points_xyz(point_path, bin_dim=args.bin_dim)

        print(f"[INFO] raw pcd 모드, 좌표계: {args.pcd_coord}")

        if args.pcd_coord == "origin":
            pts_world = transform_points(pts_input, T_world_origin)
        elif args.pcd_coord == "world":
            pts_world = pts_input
        elif args.pcd_coord == "rep_lidar":
            pts_world = transform_points(pts_input, representative_frame["T_world_lidar"])
        else:
            raise RuntimeError(f"지원하지 않는 pcd_coord: {args.pcd_coord}")

    else:
        pts_preprocessed = load_points_xyz(point_path, bin_dim=args.bin_dim)
        pts_local_or_rep_lidar = inverse_pointpillars_preprocess(pts_preprocessed, row)

        input_coord = args.force_input_coord if args.force_input_coord is not None else row.get("input_coord", "local")

        print(f"[INFO] input_coord used: {input_coord}")

        if input_coord == "local":
            pts_world = transform_points(pts_local_or_rep_lidar, T_world_origin)

        elif input_coord == "world":
            T_world_lidar_rep = representative_frame["T_world_lidar"]
            pts_world = transform_points(pts_local_or_rep_lidar, T_world_lidar_rep)

        else:
            raise RuntimeError(f"지원하지 않는 input_coord: {input_coord}")

    # 센서(타깃 lidar 프레임) 기준으로 변환 + range filter
    pts_lidar_all = transform_points(pts_world, T_lidar_target_world)

    dist = np.linalg.norm(pts_lidar_all, axis=1)
    range_mask = (
        np.isfinite(pts_lidar_all).all(axis=1) &
        (dist >= args.min_range) &
        (dist <= args.max_range)
    )

    pts_lidar = pts_lidar_all[range_mask]
    heights_world = pts_world[range_mask][:, 2]

    if len(pts_lidar) == 0:
        raise SkipSubmap("range filter 후 남은 점이 없습니다.")

    print(f"[INFO] points after range filter: {len(pts_lidar)}")

    # height 색상 모드
    colors_height = None

    if args.color_mode == "height":
        h_lo = np.percentile(heights_world, 1)
        h_hi = np.percentile(heights_world, 99)
        h_norm = np.clip((heights_world - h_lo) / max(h_hi - h_lo, 1e-6), 0, 1)
        h_u8 = (h_norm * 255).astype(np.uint8)
        colors_height = cv2.applyColorMap(h_u8.reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)

    # ---------- extrinsic 구성 ----------
    if args.invert_t_lidar_imu:
        T_li = np.linalg.inv(T_lidar_imu)
    else:
        T_li = T_lidar_imu

    if args.invert_imu_cam:
        T_imu_to_cam0 = np.linalg.inv(T_imu_to_cam0_raw)
    else:
        T_imu_to_cam0 = T_imu_to_cam0_raw

    if R_manual is not None:
        T_extra = np.eye(4, dtype=np.float64)
        T_extra[:3, :3] = R_manual
        T_imu_to_cam0 = T_extra @ T_imu_to_cam0

    pts_imu = transform_points(pts_lidar, T_li)

    T_imu_to_cam1 = make_T_imu_to_cam1(T_imu_to_cam0)

    pts_cam0 = transform_points(pts_imu, T_imu_to_cam0)
    pts_cam1 = transform_points(pts_imu, T_imu_to_cam1)

    print_projection_stats("cam0", pts_cam0)
    print_projection_stats("cam1", pts_cam1)

    # ---------- projection ----------
    u0, v0, valid0 = project_cam_points_to_unwrap(
        pts_cam0,
        unwrap_w=unwrap_w,
        unwrap_h=unwrap_h,
        yaw_fov_deg=yaw_fov_deg,
        pitch_fov_deg=pitch_fov_deg,
        crop_top=cam0_crop_top,
        final_h=final_h
    )

    u1, v1, valid1 = project_cam_points_to_unwrap(
        pts_cam1,
        unwrap_w=unwrap_w,
        unwrap_h=unwrap_h,
        yaw_fov_deg=yaw_fov_deg,
        pitch_fov_deg=pitch_fov_deg,
        crop_top=cam1_crop_top,
        final_h=final_h
    )

    u1 = u1 + cam1_x_offset

    if colors_height is not None:
        colors0 = colors_height
        colors1 = colors_height
    else:
        colors0 = color_by_depth(pts_cam0, min_depth=args.min_depth, max_depth=args.max_depth)
        colors1 = color_by_depth(pts_cam1, min_depth=args.min_depth, max_depth=args.max_depth)

    print(f"[INFO] cam0 valid projected points: {np.count_nonzero(valid0)}")
    print(f"[INFO] cam1 valid projected points: {np.count_nonzero(valid1)}")

    out = image.copy()
    out = draw_points(out, u0, v0, valid0, colors0, radius=args.point_size)
    out = draw_points(out, u1, v1, valid1, colors1, radius=args.point_size)

    ok = safe_imwrite(output_path, out)

    if not ok:
        raise RuntimeError(f"저장 실패: {output_path}")

    print(f"[INFO] saved: {output_path}")

    # YOLO fusion 등 후속 단계에서 쓸 수 있도록 투영 메타 저장 (옵션)
    if args.save_meta:
        proj_meta_path = os.path.join(
            output_root, f"projmeta_{scene_name}_{submap_id}_{image_ts_raw}.npz"
        )

        np.savez(
            proj_meta_path,
            submap_id=submap_id,
            image_path=image_path,
            image_ts_raw=image_ts_raw,
            T_world_lidar_target=T_world_lidar_target,
            T_lidar_imu_used=T_li,
            T_imu_to_cam0=T_imu_to_cam0,
            T_imu_to_cam1=T_imu_to_cam1,
            unwrap_w=unwrap_w,
            unwrap_h=unwrap_h,
            final_h=final_h,
            yaw_fov_deg=yaw_fov_deg,
            pitch_fov_deg=pitch_fov_deg,
            cam0_crop_top=cam0_crop_top,
            cam1_crop_top=cam1_crop_top,
            cam1_x_offset=cam1_x_offset,
        )

        print(f"[INFO] projection meta saved: {proj_meta_path}")

    return output_path


def collect_scene_rows(rows, scene_name):
    """
    scene_name에 해당하는 row들을 original_frame_name 기준으로 정렬해서 반환.
    중복 original_frame_name은 첫 번째 것만 사용.
    """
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


# ============================================================
# main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="submap을 panorama image에 투영 (단일 / 시나리오 전체 배치)"
    )

    parser.add_argument("--submap-id", default=None, help="예: 000020 (단일 모드)")
    parser.add_argument("--all", action="store_true",
                        help="--scene-name의 모든 submap을 배치 투영")
    parser.add_argument("--skip-existing", action="store_true",
                        help="결과 파일이 이미 있으면 건너뜀 (배치 재실행용)")
    parser.add_argument("--save-meta", action="store_true",
                        help="투영에 사용한 변환행렬/파라미터를 projmeta_*.npz로 저장 "
                             "(YOLO fusion 등 후속 단계용)")

    parser.add_argument(
        "--raw-submap-root",
        default="/home/a/glim_data/submap",
        help="원본 submap root"
    )

    parser.add_argument(
        "--openpcdet-root",
        default="/home/a/OpenPCDet/data/glim_10m",
        help="PointPillars 전처리 결과 root"
    )

    parser.add_argument(
        "--panorama-root",
        default="/home/a/yolo/dataset/stitched_image",
        help="시나리오별 panorama image root"
    )

    parser.add_argument(
        "--output-root",
        default="/home/a/yolo/projection_result",
        help="투영 결과 저장 root"
    )

    parser.add_argument(
        "--extrinsic-yaml",
        default="/home/a/deepinsight/data/260319/학연산_2026-03-19-161259/calib/config/imu_camera0.yaml",
        help="imu_camera0.yaml 경로"
    )

    parser.add_argument("--scene-name", default=None, help="예: 학연산")
    parser.add_argument("--bin-dim", type=int, default=4)

    parser.add_argument("--point-size", type=int, default=2)
    parser.add_argument("--min-range", type=float, default=0.5)
    parser.add_argument("--max-range", type=float, default=50.0)
    parser.add_argument("--min-depth", type=float, default=0.5)
    parser.add_argument("--max-depth", type=float, default=40.0)

    parser.add_argument("--max-image-time-diff", type=float, default=0.20)
    parser.add_argument("--max-lidar-time-diff", type=float, default=0.20)

    parser.add_argument("--invert-t-lidar-imu", action="store_true",
                        help="GLIM dump의 T_lidar_imu는 보통 p_lidar = T * p_imu 이므로 "
                             "이 플래그를 켜는 것이 맞는 경우가 많습니다.")
    parser.add_argument("--invert-imu-cam", action="store_true",
                        help="YAML에서 읽은 IMU-카메라 변환을 역행렬로 사용")
    parser.add_argument("--yaml-key", default=None,
                        help="YAML 후보 중 path에 이 문자열이 포함된 행렬 사용 (예: transform)")
    parser.add_argument("--yaml-index", type=int, default=None,
                        help="YAML 후보 index 직접 지정")
    parser.add_argument("--extra-euler", default=None,
                        help="추가 미세 회전 (deg, 'rx,ry,rz' 형식. Rz@Ry@Rx 순서 적용)")
    parser.add_argument("--raw-pcd", default=None,
                        help="PointPillars 전처리본 대신 직접 투영할 원본 포인트 파일 "
                             "(.pcd/.npy/.bin). 전처리 역변환을 건너뜀. 단일 모드 전용")
    parser.add_argument("--pcd-coord", default="origin",
                        choices=["origin", "world", "rep_lidar"],
                        help="--raw-pcd 점들의 좌표계")
    parser.add_argument("--color-mode", default="range",
                        choices=["range", "height"],
                        help="점 색상 기준: range=카메라 거리(기본), height=월드 높이")
    parser.add_argument("--force-input-coord", default=None, choices=["local", "world"])

    args = parser.parse_args()

    # ---------- 인자 검증 ----------
    if not args.all and args.submap_id is None:
        parser.error("--submap-id 또는 --all 중 하나는 필요합니다.")

    if args.all and args.submap_id is not None:
        parser.error("--all과 --submap-id는 같이 쓸 수 없습니다.")

    if args.all and args.scene_name is None:
        parser.error("--all 모드에는 --scene-name이 필요합니다.")

    if args.all and args.raw_pcd is not None:
        parser.error("--raw-pcd는 단일 모드 전용입니다.")

    raw_submap_root = os.path.abspath(os.path.expanduser(args.raw_submap_root))
    openpcdet_root = os.path.abspath(os.path.expanduser(args.openpcdet_root))
    panorama_root = os.path.abspath(os.path.expanduser(args.panorama_root))
    output_root = os.path.abspath(os.path.expanduser(args.output_root))

    os.makedirs(output_root, exist_ok=True)

    # ---------- 공용 리소스 (1회 로드) ----------
    print("\n========== SETUP ==========")

    mapping_csv = os.path.join(openpcdet_root, "frame_mapping.csv")

    if not os.path.exists(mapping_csv):
        raise FileNotFoundError(f"frame_mapping.csv 없음: {mapping_csv}")

    rows = load_mapping_csv(mapping_csv)
    print(f"[INFO] mapping_csv: {mapping_csv} ({len(rows)} rows)")

    T_imu_to_cam0_raw = load_yaml_transform(
        args.extrinsic_yaml,
        yaml_key=args.yaml_key,
        yaml_index=args.yaml_index
    )

    R_manual = None

    if args.extra_euler is not None and args.extra_euler != "":
        try:
            rx, ry, rz = [float(v) for v in args.extra_euler.split(",")]
        except Exception:
            raise RuntimeError(f"--extra-euler 형식 오류: '{args.extra_euler}' (예: 90,0,-90)")

        R_manual = euler_deg_to_R(rx, ry, rz)
        print(f"[INFO] extra euler rotation (deg): rx={rx}, ry={ry}, rz={rz}")

    # ---------- 처리할 submap row 결정 ----------
    if args.all:
        target_rows = collect_scene_rows(rows, args.scene_name)

        if len(target_rows) == 0:
            raise RuntimeError(f"scene_name={args.scene_name} 에 해당하는 row가 없습니다.")

        print(f"[INFO] 배치 대상 submap: {len(target_rows)}개")
    else:
        row = find_mapping_row(rows, str(args.submap_id).zfill(6), scene_name=args.scene_name)
        target_rows = [row]

    scene_name = args.scene_name if args.scene_name is not None else target_rows[0].get("scene_name", "")

    pano_candidates = build_panorama_candidates(panorama_root, scene_name)

    ctx = {
        "raw_submap_root": raw_submap_root,
        "openpcdet_root": openpcdet_root,
        "output_root": output_root,
        "mapping_csv_dir": os.path.dirname(mapping_csv),
        "pano_candidates": pano_candidates,
        "T_imu_to_cam0_raw": T_imu_to_cam0_raw,
        "R_manual": R_manual,
    }

    # ---------- 실행 ----------
    success = []
    skipped = []
    failed = []

    for i, row in enumerate(target_rows):
        submap_id = str(row.get("original_frame_name", "")).zfill(6)

        print(f"\n========== [{i + 1}/{len(target_rows)}] submap {submap_id} ==========")

        try:
            output_path = process_submap(args, row, scene_name, ctx)
            success.append(submap_id)

        except SkipSubmap as e:
            print(f"[SKIP] {submap_id}: {e}")
            skipped.append((submap_id, str(e)))

        except Exception as e:
            print(f"[FAIL] {submap_id}: {type(e).__name__}: {e}")
            failed.append((submap_id, str(e)))

            if not args.all:
                raise

    # ---------- 요약 ----------
    print("\n========== DONE ==========")
    print(f"scene        : {scene_name}")
    print(f"성공         : {len(success)}개")
    print(f"건너뜀       : {len(skipped)}개")
    print(f"실패         : {len(failed)}개")
    print(f"결과 폴더    : {output_root}")

    if len(skipped) > 0:
        print("\n[건너뛴 submap]")

        for sid, reason in skipped:
            print(f"  {sid}: {reason}")

    if len(failed) > 0:
        print("\n[실패한 submap]")

        for sid, reason in failed:
            print(f"  {sid}: {reason}")

    print("==========================\n")


if __name__ == "__main__":
    main()