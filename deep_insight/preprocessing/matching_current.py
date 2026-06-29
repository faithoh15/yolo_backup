#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import glob
import os
import pickle
import re
from decimal import Decimal, ROUND_HALF_UP

import cv2
import numpy as np
import yaml


def ts_to_sec(ts):
    ts = float(ts)
    if ts > 1e17:
        return ts / 1e9
    if ts > 1e14:
        return ts / 1e6
    return ts


def stamp_to_us(stamp_raw):
    return int((Decimal(str(stamp_raw)) * Decimal("1000000")).to_integral_value(
        rounding=ROUND_HALF_UP
    ))


def extract_ts(path):
    nums = re.findall(r"\d{10,}", os.path.basename(path))
    return nums[-1] if nums else None


def transform_points(pts, T):
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape[0] == 0:
        return pts[:, :3].copy()
    pts_h = np.hstack([pts[:, :3], np.ones((pts.shape[0], 1), dtype=np.float64)])
    return (T @ pts_h.T).T[:, :3]


def safe_imwrite(path, img):
    ext = os.path.splitext(path)[1] or ".jpg"
    if os.path.splitext(path)[1] == "":
        path += ext
    ok, enc = cv2.imencode(ext, img)
    if not ok:
        return False
    enc.tofile(path)
    return os.path.exists(path)


# ============================================================
# mapping / preprocess
# ============================================================

def load_mapping_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"mapping csv가 비어 있습니다: {path}")
    return rows


def collect_scene_rows(rows, scene_name):
    out, seen = [], set()
    for r in rows:
        s = str(r.get("scene_name", ""))
        if scene_name and s != scene_name and scene_name not in s:
            continue
        key = str(r.get("original_frame_name", "")).zfill(6)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    out.sort(key=lambda r: str(r.get("original_frame_name", "")).zfill(6))
    return out


def find_mapping_row(rows, submap_id, scene_name=None):
    sid = str(submap_id).zfill(6)
    for r in rows:
        s = str(r.get("scene_name", ""))
        if scene_name and s != scene_name and scene_name not in s:
            continue
        if str(r.get("original_frame_name", "")).zfill(6) == sid:
            return r
    raise RuntimeError(f"mapping row 없음: scene={scene_name}, submap={submap_id}")


def rf(row, key, default=0.0):
    v = row.get(key, "")
    return default if v == "" or v is None else float(v)


def ri(row, key, default=0):
    v = row.get(key, "")
    return default if v == "" or v is None else int(float(v))


def R_level(row):
    return np.array([
        [rf(row, "R_level_00", 1), rf(row, "R_level_01", 0), rf(row, "R_level_02", 0)],
        [rf(row, "R_level_10", 0), rf(row, "R_level_11", 1), rf(row, "R_level_12", 0)],
        [rf(row, "R_level_20", 0), rf(row, "R_level_21", 0), rf(row, "R_level_22", 1)],
    ], dtype=np.float64)


def inverse_preprocess_points(pts_pp, row):
    pts = pts_pp[:, :3].astype(np.float64).copy()
    if ri(row, "zero_ground", 1):
        pts[:, 2] += rf(row, "ground_z_before_shift", 0.0)
    if ri(row, "level_enabled", 1):
        pts = pts @ R_level(row)
    return pts


def preprocess_origin_points(pts_origin, row):
    pts = pts_origin[:, :3].astype(np.float64).copy()
    if ri(row, "level_enabled", 1):
        pts = pts @ R_level(row).T
    if ri(row, "zero_ground", 1):
        pts[:, 2] -= rf(row, "ground_z_before_shift", 0.0)
    return pts


# ============================================================
# data.txt
# ============================================================

def resolve_path(p, base=None):
    if not p:
        return None
    p = os.path.expanduser(p)
    if os.path.isabs(p):
        return p
    return os.path.abspath(os.path.join(base, p)) if base else os.path.abspath(p)


def find_data_txt(row, raw_submap_root, mapping_dir):
    p = resolve_path(row.get("data_txt", ""), mapping_dir)
    if p and os.path.exists(p):
        return p
    scene = row.get("scene_name", "")
    sid = row.get("original_frame_name", "")
    cand = [
        os.path.join(raw_submap_root, scene, "dump", sid, "data.txt"),
        os.path.join(raw_submap_root, scene, "dump", str(sid).zfill(6), "data.txt"),
    ]
    for p in cand:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"data.txt 없음: scene={scene}, submap={sid}")


def parse_matrix4(lines, i):
    return np.asarray([[float(v) for v in lines[i + k].split()] for k in range(4)], dtype=np.float64)


def parse_data_txt(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    T_world_origin = None
    T_lidar_imu = None
    frames = []
    rep_id = None
    cur = None
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("frame_id:") and rep_id is None:
            try:
                rep_id = int(line.split(":", 1)[1].strip())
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
            cur = {"id": None, "stamp": None, "stamp_raw": None, "stamp_us": None, "T_world_lidar": None}

        elif cur is not None:
            if line.startswith("id:"):
                cur["id"] = int(line.split(":", 1)[1].strip())
            elif line.startswith("stamp:"):
                raw = line.split(":", 1)[1].strip()
                cur["stamp_raw"] = raw
                cur["stamp"] = float(raw)
                cur["stamp_us"] = stamp_to_us(raw)
            elif line.startswith("T_world_lidar"):
                cur["T_world_lidar"] = parse_matrix4(lines, i + 1)
                if cur["id"] is not None and cur["stamp"] is not None:
                    frames.append(cur)
                cur = None
                i += 5
                continue
        i += 1

    if T_world_origin is None:
        T_world_origin = np.eye(4, dtype=np.float64)
    if T_lidar_imu is None:
        T_lidar_imu = np.eye(4, dtype=np.float64)
    if not frames:
        raise RuntimeError(f"frame 정보 없음: {path}")
    return T_world_origin, T_lidar_imu, frames, rep_id


def closest_frame(frames, ts):
    arr = np.array([f["stamp"] for f in frames], dtype=np.float64)
    idx = int(np.argmin(np.abs(arr - ts)))
    return frames[idx], abs(frames[idx]["stamp"] - ts)


def find_representative_frame(frames, T_world_origin):
    """submap 좌표 기준(origin)에 가장 가까운 = 중앙 키프레임을 대표 프레임으로 반환.

    GLIM은 submap origin을 중앙 키프레임 pose로 잡으므로, inv(T_world_origin) @ T_world_lidar
    의 평행이동이 0에 가장 가까운 프레임이 그 submap의 대표(기준) 프레임이다.
    헤더의 frame_id 값에 의존하지 않으므로 모든 submap에서 견고하게 동작한다.
    """
    inv = np.linalg.inv(T_world_origin)

    def origin_dist(f):
        t = (inv @ f["T_world_lidar"])[:3, 3]
        return float(np.dot(t, t))

    return min(frames, key=origin_dist)


# ============================================================
# panorama / YOLO
# ============================================================

def build_panorama_candidates(root, scene):
    search_dirs = []
    direct = os.path.join(root, scene) if scene else None
    if direct and os.path.isdir(direct):
        search_dirs.append(direct)
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            p = os.path.join(root, name)
            if os.path.isdir(p) and (not scene or scene in name) and p not in search_dirs:
                search_dirs.append(p)
    if not search_dirs:
        search_dirs = [root]

    print("[INFO] panorama search dirs:")
    for d in search_dirs:
        print(" ", d)

    out = []
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for cur, _, files in os.walk(d):
            for fn in files:
                ext = os.path.splitext(fn)[1].lower()
                if ext not in [".jpg", ".jpeg", ".png"]:
                    continue
                if "projected" in fn.lower() or "fusion" in fn.lower():
                    continue
                p = os.path.join(cur, fn)
                raw = extract_ts(p)
                if raw is None:
                    continue
                out.append({"path": p, "timestamp_raw": raw, "timestamp_sec": ts_to_sec(raw)})
    out.sort(key=lambda x: x["timestamp_sec"])
    print(f"[INFO] panorama candidates: {len(out)}")
    return out


def select_images(cands, frames, margin, mode, max_images):
    stamps = np.array([f["stamp"] for f in frames], dtype=np.float64)
    t0, t1 = float(stamps.min()), float(stamps.max())
    win = [c for c in cands if t0 - margin <= c["timestamp_sec"] <= t1 + margin]
    if not win:
        return [], t0, t1
    if mode == "all_in_submap":
        if max_images > 0 and len(win) > max_images:
            idx = np.linspace(0, len(win) - 1, max_images).round().astype(int)
            win = [win[i] for i in sorted(set(idx.tolist()))]
        return win, t0, t1
    target = {"closest_to_first": t0, "closest_to_last": t1}.get(mode, (t0 + t1) / 2)
    return [min(win, key=lambda c: abs(c["timestamp_sec"] - target))], t0, t1


def find_meta(image_path, ts_raw):
    d = os.path.dirname(image_path)
    exact = os.path.join(d, f"{ts_raw}_meta.npz")
    if os.path.exists(exact):
        return exact
    m = glob.glob(os.path.join(d, f"*{ts_raw}*_meta.npz"))
    if m:
        return sorted(m)[0]
    raise FileNotFoundError(f"meta npz 없음: {ts_raw}")


def load_yolo_boxes(labels_dir, image_path, w, h, person_class, conf_thresh):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    path = os.path.join(labels_dir, f"{stem}.txt")
    if not os.path.exists(path):
        return [], path, False
    boxes = []
    with open(path, "r") as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 5:
                continue
            cls = int(float(p[0]))
            if cls != person_class:
                continue
            cx, cy, bw, bh = [float(v) for v in p[1:5]]
            conf = float(p[5]) if len(p) >= 6 else 1.0
            if conf < conf_thresh:
                continue
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, conf])
    return boxes, path, True


# ============================================================
# calibration
# ============================================================

def normalize_se3(T, name=""):
    T = np.asarray(T, dtype=np.float64)
    if not np.allclose(T[3, :], [0, 0, 0, 1], atol=1e-5) and np.allclose(T[:, 3], [0, 0, 0, 1], atol=1e-5):
        print(f"[INFO] {name}: transpose 적용")
        T = T.T.copy()
    return T


def load_yaml_transform(yaml_path, yaml_key=None, yaml_index=None):
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    cand = []

    def rec(obj, path="root"):
        if isinstance(obj, dict):
            if all(k in obj for k in ["rows", "cols", "data"]):
                r, c = obj["rows"], obj["cols"]
                arr = np.array(obj["data"], dtype=np.float64).reshape(r, c)
                if (r, c) == (4, 4):
                    cand.append((path, arr))
                elif (r, c) == (3, 4):
                    T = np.eye(4)
                    T[:3, :4] = arr
                    cand.append((path, T))
            for k, v in obj.items():
                if isinstance(v, list):
                    try:
                        arr = np.array(v, dtype=np.float64)
                        if arr.size == 16:
                            cand.append((f"{path}.{k}", arr.reshape(4, 4)))
                        elif arr.size == 12:
                            T = np.eye(4)
                            T[:3, :4] = arr.reshape(3, 4)
                            cand.append((f"{path}.{k}", T))
                    except Exception:
                        pass
            for k, v in obj.items():
                rec(v, f"{path}.{k}")

    rec(data)
    if not cand:
        raise RuntimeError(f"YAML에서 transform 못 찾음: {yaml_path}")
    if yaml_index is not None:
        name, T = cand[yaml_index]
    elif yaml_key:
        found = [(n, T) for n, T in cand if yaml_key.lower() in n.lower()]
        if not found:
            raise RuntimeError(f"yaml-key 매칭 없음: {yaml_key}")
        name, T = found[0]
    else:
        name, T = cand[0]
        for key in ["t_cam_imu", "t_imu_cam", "cam_imu", "imu_cam", "extrinsic", "transform"]:
            found = [(n, T) for n, T in cand if key in n.lower()]
            if found:
                name, T = found[0]
                break
    print(f"[INFO] selected YAML transform: {name}")
    return normalize_se3(T, name)


def make_T_imu_to_cam1(T_imu_to_cam0):
    cam1_pose = np.array([
        -0.99996716046216128, 0.0022443265198163749, 0.0077872328663178116, 0.00066739985531416232,
         0.0019384446072048811, 0.99923469233626983, -0.03906753209692674, -0.001925535560383022,
        -0.0078689535356748774, -0.039051154017673423, -0.99920622843342044, -0.10327724585099531,
         0, 0, 0, 1,
    ], dtype=np.float64).reshape(4, 4)
    return np.linalg.inv(cam1_pose) @ T_imu_to_cam0


# ============================================================
# PointPillars result / PLY
# ============================================================

def load_result_pkl(path, classes, score_thresh):
    with open(path, "rb") as f:
        res = pickle.load(f)
    by_frame = {}
    for det in res:
        fid = str(det.get("frame_id", "")).zfill(6)
        boxes = np.asarray(det.get("boxes_lidar", np.zeros((0, 7))), dtype=np.float64)
        scores = np.asarray(det.get("score", np.zeros(len(boxes))), dtype=np.float64)
        names = det.get("name", np.array(["Pedestrian"] * len(boxes)))
        items = []
        for i in range(len(boxes)):
            name = str(names[i])
            if classes and name not in classes:
                continue
            if scores[i] < score_thresh:
                continue
            items.append({"box7": boxes[i, :7], "score": float(scores[i]), "name": name})
        by_frame[fid] = items
    print(f"[INFO] result.pkl frames: {len(res)}")
    return by_frame


def get_boxes(boxes_by_frame, frame_stem):
    boxes = boxes_by_frame.get(str(frame_stem).zfill(6))
    if boxes is None:
        try:
            boxes = boxes_by_frame.get(str(int(frame_stem)).zfill(6))
        except Exception:
            boxes = None
    return boxes if boxes is not None else []


def load_ply_xyz(path):
    type_map = {
        "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
        "short": "i2", "ushort": "u2", "int16": "i2", "uint16": "u2",
        "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
        "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
    }
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"PLY header 오류: {path}")
            s = line.decode("utf-8", errors="ignore").strip()
            header.append(s)
            if s == "end_header":
                break
        fmt, n, props, in_vertex = None, None, [], False
        for line in header:
            p = line.split()
            if not p:
                continue
            if p[0] == "format":
                fmt = p[1]
            elif p[0] == "element":
                if len(p) >= 3 and p[1] == "vertex":
                    n = int(p[2]); in_vertex = True
                else:
                    in_vertex = False
            elif p[0] == "property" and in_vertex and len(p) >= 3 and p[1] != "list":
                props.append((p[2], p[1]))
        names = [x[0] for x in props]
        if fmt is None or n is None or not all(k in names for k in ["x", "y", "z"]):
            raise RuntimeError(f"PLY x/y/z 파싱 실패: {path}")
        if fmt == "ascii":
            pts = []
            for _ in range(n):
                vals = f.readline().decode("utf-8", errors="ignore").strip().split()
                if len(vals) < len(props):
                    continue
                row = {name: float(vals[i]) for i, (name, _) in enumerate(props)}
                pts.append([row["x"], row["y"], row["z"]])
            return np.asarray(pts, dtype=np.float64)
        if fmt == "binary_little_endian":
            dtype = np.dtype([(name, "<" + type_map[typ]) for name, typ in props])
            data = np.fromfile(f, dtype=dtype, count=n)
            return np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
        raise RuntimeError(f"지원하지 않는 PLY format: {fmt}")


def load_current_points(args, frame, row=None, scene=None):
    """
    current point 파일을 읽는다.

    지원 입력:
      1) raw LiDAR .ply
         - 이 경우 이후 current_points_to_pp()로 PP 좌표계 변환 필요
      2) 이미 전처리된 .npy
         - --current-points-preprocessed 사용 시 그대로 PP 좌표계 point로 사용

    current_points_template에서 사용할 수 있는 placeholder:
      {stamp_us}, {stamp_raw}, {frame_id}, {frame_id6},
      {scene_name}, {scene}, {frame_stem}, {submap_id}, {original_frame_name}
    """
    if row is None:
        row = {}

    scene_name = scene or row.get("scene_name", "")
    frame_stem = str(row.get("frame_stem", "")).zfill(6) if row.get("frame_stem", "") != "" else ""
    original = str(row.get("original_frame_name", ""))
    submap_id = original.zfill(6) if original != "" else ""

    path = args.current_points_template.format(
        stamp_us=frame["stamp_us"],
        stamp_raw=frame["stamp_raw"],
        frame_id=frame["id"],
        frame_id6=f"{int(frame['id']):06d}",
        scene_name=scene_name,
        scene=scene_name,
        frame_stem=frame_stem,
        submap_id=submap_id,
        original_frame_name=original,
    )
    path = os.path.expanduser(path)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"current point file 없음: {path} "
            f"(stamp={frame['stamp_raw']}, stamp_us={frame['stamp_us']})"
        )

    ext = os.path.splitext(path)[1].lower()

    if ext == ".ply":
        pts = load_ply_xyz(path)
    elif ext == ".npy":
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise RuntimeError(f"npy point shape 오류: {arr.shape}, path={path}")
        pts = arr[:, :3].astype(np.float64)
    elif ext == ".bin":
        arr = np.fromfile(path, dtype=np.float32)
        if arr.size % 4 == 0:
            arr = arr.reshape(-1, 4)
        elif arr.size % 3 == 0:
            arr = arr.reshape(-1, 3)
        else:
            raise RuntimeError(f"bin point dim 추정 실패: {path}")
        pts = arr[:, :3].astype(np.float64)
    else:
        raise RuntimeError(f"지원하지 않는 current point 확장자: {ext}, path={path}")

    if pts.shape[0] == 0:
        raise RuntimeError(f"current point 비어 있음: {path}")

    return pts, path


def current_points_to_pp(points_lidar, frame, T_world_origin, row):
    pts_world = transform_points(points_lidar, frame["T_world_lidar"])
    pts_origin = transform_points(pts_world, np.linalg.inv(T_world_origin))
    return preprocess_origin_points(pts_origin, row)


# ============================================================
# box / projection / matching
# ============================================================

def points_in_box(points, box, margin):
    x, y, z, dx, dy, dz, yaw = box[:7]
    local = points[:, :3] - np.array([x, y, z])
    c, s = np.cos(-yaw), np.sin(-yaw)
    lx = local[:, 0] * c - local[:, 1] * s
    ly = local[:, 0] * s + local[:, 1] * c
    lz = local[:, 2]
    m = (np.abs(lx) <= dx / 2 + margin) & (np.abs(ly) <= dy / 2 + margin) & (np.abs(lz) <= dz / 2 + margin)
    return points[m]


def box_samples(box, n_edge=3, z_bottom=False):
    x, y, z, dx, dy, dz, yaw = box[:7]
    if z_bottom:
        z += dz / 2
    xs = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * dx / 2
    ys = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * dy / 2
    zs = np.array([1, -1, 1, -1, 1, -1, 1, -1]) * dz / 2
    corners = np.stack([xs, ys, zs], axis=1)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    corners = corners @ R.T + np.array([x, y, z])
    edges = [(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(4,6),(5,7),(0,4),(1,5),(2,6),(3,7)]
    out = [corners]
    for a, b in edges:
        for t in np.linspace(0, 1, n_edge + 2)[1:-1]:
            out.append(((1 - t) * corners[a] + t * corners[b]).reshape(1, 3))
    out.append(corners.mean(axis=0, keepdims=True))
    return np.vstack(out)


def project_cam(points_cam, uw, uh, yaw_deg, pitch_deg, crop_top, final_h):
    x, y, z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]
    front = z > 0
    yaw = np.arctan2(x, z)
    pitch = np.arctan2(y, np.sqrt(x*x + z*z))
    ymin, ymax = -np.deg2rad(yaw_deg)/2, np.deg2rad(yaw_deg)/2
    pmin, pmax = -np.deg2rad(pitch_deg)/2, np.deg2rad(pitch_deg)/2
    u = (yaw - ymin) / (ymax - ymin) * (uw - 1)
    v = (pitch - pmin) / (pmax - pmin) * (uh - 1) - crop_top
    valid = front & (u >= 0) & (u < uw) & (v >= 0) & (v < final_h)
    return u, v, valid


def project_box(box_pp, row, T_world_origin, frame, T_lidar_imu, T_ic0, T_ic1, meta, args):
    pts_pp = box_samples(box_pp, args.edge_samples, args.z_bottom)
    pts_origin = inverse_preprocess_points(pts_pp, row)
    pts_world = transform_points(pts_origin, T_world_origin)
    pts_lidar = transform_points(pts_world, np.linalg.inv(frame["T_world_lidar"]))
    pts_imu = transform_points(pts_lidar, T_lidar_imu)

    uw, uh = int(meta["unwrap_w"]), int(meta["unwrap_h"])
    fh, fw = int(meta["final_h"]), int(meta["final_w"])
    yaw_deg, pitch_deg = float(meta["yaw_fov_deg"]), float(meta["pitch_fov_deg"])
    xoff1 = int(meta["cam1_x_offset"])
    c0top = int(meta["cam0_crop_top"]) if "cam0_crop_top" in meta.files else 0
    c1top = int(meta["cam1_crop_top"]) if "cam1_crop_top" in meta.files else 0

    results = []
    for cam, T_ic, top, xoff in [(0, T_ic0, c0top, 0), (1, T_ic1, c1top, xoff1)]:
        pc = transform_points(pts_imu, T_ic)
        u, v, valid = project_cam(pc, uw, uh, yaw_deg, pitch_deg, top, fh)
        u = u + xoff
        frac = float(np.count_nonzero(valid)) / max(len(valid), 1)
        if np.count_nonzero(valid) == 0:
            continue
        uu, vv = u[valid], v[valid]
        box2d = [float(np.clip(uu.min(), 0, fw - 1)), float(np.clip(vv.min(), 0, fh - 1)),
                 float(np.clip(uu.max(), 0, fw - 1)), float(np.clip(vv.max(), 0, fh - 1))]
        results.append({"cam": cam, "box2d": box2d, "visible_frac": frac, "visible": frac >= args.min_visible_frac})
    return None if not results else max(results, key=lambda r: r["visible_frac"])


def iou2d(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return 0.0 if aa + bb - inter <= 0 else inter / (aa + bb - inter)


def expand(box, ratio, w, h):
    x1, y1, x2, y2 = box[:4]
    bw, bh = x2-x1, y2-y1
    return [max(0, x1-bw*ratio), max(0, y1-bh*ratio), min(w-1, x2+bw*ratio), min(h-1, y2+bh*ratio)]


def match_yolo(lidar_box, yolo_boxes, w, h, args):
    if lidar_box is None or not yolo_boxes:
        return False, 0.0, -1, "", "NO_YOLO"
    lx, ly = (lidar_box[0]+lidar_box[2])/2, (lidar_box[1]+lidar_box[3])/2
    best_iou, best_idx, best_dist = 0.0, -1, 1e9
    for i, y in enumerate(yolo_boxes):
        yb = y[:4]
        io = iou2d(lidar_box, yb)
        yx, yy = (yb[0]+yb[2])/2, (yb[1]+yb[3])/2
        dist = float(np.sqrt((lx-yx)**2 + (ly-yy)**2))
        if io > best_iou:
            best_iou, best_idx = io, i
        if dist < best_dist:
            best_dist = dist
            if best_idx < 0:
                best_idx = i
        ex = expand(yb, args.yolo_expand_ratio, w, h)
        if io >= args.iou_thresh:
            return True, io, i, f"{dist:.3f}", "IOU_MATCH"
        if ex[0] <= lx <= ex[2] and ex[1] <= ly <= ex[3]:
            return True, io, i, f"{dist:.3f}", "CENTER_IN_EXPANDED_YOLO"
        if dist <= args.center_distance_px:
            return True, io, i, f"{dist:.3f}", "CENTER_DISTANCE_MATCH"
    return False, best_iou, best_idx, f"{best_dist:.3f}" if best_dist < 1e8 else "", "NO_MATCH"


# ============================================================
# processing
# ============================================================

def process_image(args, row, scene, ctx, writer, img_info, img_idx):
    sid = str(row.get("original_frame_name", "")).zfill(6)
    frame_stem = str(row.get("frame_stem", "")).zfill(6)
    data_txt = find_data_txt(row, ctx["raw_submap_root"], ctx["mapping_dir"])
    T_world_origin, T_lidar_imu_raw, frames, _ = parse_data_txt(data_txt)

    img_path, img_raw, img_sec = img_info["path"], img_info["timestamp_raw"], img_info["timestamp_sec"]
    frame, dt = closest_frame(frames, img_sec)
    if dt > args.max_lidar_camera_time_diff:
        raise SkipSubmap(f"LiDAR-camera 시간 차이 초과: {dt:.3f}s")

    print(f"[INFO] image={img_raw}, current_lidar_id={frame['id']}, stamp={frame['stamp_raw']}, stamp_us={frame['stamp_us']}, dt={dt:.6f}")

    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"image 로드 실패: {img_path}")
    meta = np.load(find_meta(img_path, img_raw))
    yolo_boxes, yolo_path, has_yolo = load_yolo_boxes(args.yolo_labels_dir, img_path, img.shape[1], img.shape[0], args.yolo_person_class, args.yolo_conf)
    pp_boxes = get_boxes(ctx["boxes_by_frame"], frame_stem)

    out = img.copy()
    for y in yolo_boxes:
        cv2.rectangle(out, (int(y[0]), int(y[1])), (int(y[2]), int(y[3])), (255, 128, 0), 3)

    if not pp_boxes:
        writer.writerow([scene, sid, frame_stem, img_idx, img_raw, f"{img_sec:.6f}", frame["id"], frame["stamp_raw"], frame["stamp_us"], f"{dt:.6f}", "", "", -1, "", "", "", "", "", "", "", "", "", 0, 0, "NO_PP_BOX", 0, "NO_POINTPILLARS_BOX", "", "", "", "", "", "", "", "", ""])
        return {"KEEP_PERSON":0, "REMOVE_NON_PERSON":0, "REMOVE_NOT_CURRENT":0, "NO_PP_BOX":1}

    pts_lidar, pts_path = load_current_points(args, frame, row=row, scene=scene)

    if args.current_points_preprocessed:
        # 이미 PointPillars 입력 좌표계(전처리된 submap 좌표계)로 저장된 point.
        # 다시 T_world_lidar / T_world_origin / R_level을 적용하면 좌표가 두 번 변환되므로 그대로 사용한다.
        pts_pp = pts_lidar[:, :3].astype(np.float64)
    else:
        # raw LiDAR frame point. current LiDAR -> world -> submap origin -> PP 좌표계 변환.
        pts_pp = current_points_to_pp(pts_lidar, frame, T_world_origin, row)

    T_lidar_imu = np.linalg.inv(T_lidar_imu_raw) if args.invert_t_lidar_imu else T_lidar_imu_raw
    T_ic0 = np.linalg.inv(ctx["T_imu_to_cam0_raw"]) if args.invert_imu_cam else ctx["T_imu_to_cam0_raw"]
    T_ic1 = make_T_imu_to_cam1(T_ic0)

    counts = {"KEEP_PERSON":0, "REMOVE_NON_PERSON":0, "REMOVE_NOT_CURRENT":0, "NO_PP_BOX":0}

    for bi, item in enumerate(pp_boxes):
        box = item["box7"]
        inside = points_in_box(pts_pp, box, args.box_point_margin)
        n_inside = len(inside)
        is_current = n_inside >= args.min_current_points_in_box
        box2d, cam, vis, best_iou, yidx, cdist, mreason = None, "", "", 0.0, -1, "", ""

        if not is_current:
            status, remove, reason = "REMOVE_NOT_CURRENT", 1, "NO_CURRENT_FRAME_POINTS_IN_PP_BOX"
        else:
            proj = project_box(box, row, T_world_origin, frame, T_lidar_imu, T_ic0, T_ic1, meta, args)
            if proj is None:
                status, remove, reason = "REMOVE_NON_PERSON", 1, "CURRENT_BOX_NOT_PROJECTED_TO_CAMERA"
            elif not proj["visible"]:
                status, remove, reason = "REMOVE_NON_PERSON", 1, "CURRENT_BOX_LOW_VISIBLE_FRAC"
                box2d, cam, vis = proj["box2d"], proj["cam"], f"{proj['visible_frac']:.6f}"
            elif not has_yolo:
                status, remove, reason = "REMOVE_NON_PERSON", 1, "NO_YOLO_LABEL_FILE"
                box2d, cam, vis = proj["box2d"], proj["cam"], f"{proj['visible_frac']:.6f}"
            else:
                box2d, cam, vis = proj["box2d"], proj["cam"], f"{proj['visible_frac']:.6f}"
                matched, best_iou, yidx, cdist, mreason = match_yolo(box2d, yolo_boxes, img.shape[1], img.shape[0], args)
                if matched:
                    status, remove, reason = "KEEP_PERSON", 0, mreason
                else:
                    status, remove, reason = "REMOVE_NON_PERSON", 1, "CURRENT_BOX_NO_NEAR_YOLO_PERSON"

        counts[status] += 1
        if box2d is not None:
            color = (0, 220, 0) if status == "KEEP_PERSON" else (0, 0, 255)
            x1, y1, x2, y2 = [int(v) for v in box2d]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
            cv2.putText(out, f"{bi}:{status} pts={n_inside}", (x1, max(y1-8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            u1, v1, u2, v2 = [f"{v:.2f}" for v in box2d]
        else:
            u1, v1, u2, v2 = "", "", "", ""

        writer.writerow([scene, sid, frame_stem, img_idx, img_raw, f"{img_sec:.6f}", frame["id"], frame["stamp_raw"], frame["stamp_us"], f"{dt:.6f}", pts_path, len(pts_pp), bi, item["name"], f"{item['score']:.6f}", *[f"{v:.6f}" for v in box], n_inside, int(is_current), status, remove, reason, f"{best_iou:.6f}", yidx, cdist, mreason, cam, vis, u1, v1, u2, v2])

    os.makedirs(os.path.join(ctx["output_root"], "vis"), exist_ok=True)
    vis_path = os.path.join(ctx["output_root"], "vis", f"current_points_{scene}_{sid}_{img_raw}.jpg")
    safe_imwrite(vis_path, out)
    print(f"[INFO] saved vis: {vis_path}")
    print(f"[INFO] KEEP={counts['KEEP_PERSON']} / REMOVE_NON_PERSON={counts['REMOVE_NON_PERSON']} / REMOVE_NOT_CURRENT={counts['REMOVE_NOT_CURRENT']}")
    return counts


def process_submap(args, row, scene, ctx, writer):
    data_txt = find_data_txt(row, ctx["raw_submap_root"], ctx["mapping_dir"])
    _, _, frames, _ = parse_data_txt(data_txt)
    imgs, t0, t1 = select_images(ctx["pano_candidates"], frames, args.max_image_time_diff, args.image_mode, args.max_images_per_submap)
    if not imgs:
        raise SkipSubmap(f"submap 시간 구간 내 panorama 없음: {t0:.6f}~{t1:.6f}")
    total = {"KEEP_PERSON":0, "REMOVE_NON_PERSON":0, "REMOVE_NOT_CURRENT":0, "NO_PP_BOX":0}
    for i, img in enumerate(imgs):
        c = process_image(args, row, scene, ctx, writer, img, i)
        for k in total:
            total[k] += c.get(k, 0)
    return total


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--submap-id", default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--scene-name", default=None)
    p.add_argument("--raw-submap-root", default="/home/a/glim_data/submap")
    p.add_argument("--openpcdet-root", default="/home/a/OpenPCDet/data/glim_10m")
    p.add_argument("--panorama-root", default="/home/a/yolo/dataset/stitched_image")
    p.add_argument("--output-root", default="/home/a/yolo/fusion_current_points_result")
    p.add_argument("--extrinsic-yaml", default="/home/a/deepinsight/data/260319/학연산_2026-03-19-161259/calib/config/imu_camera0.yaml")
    p.add_argument("--result-pkl", required=True)
    p.add_argument("--lidar-class", action="append", default=None)
    p.add_argument("--score-thresh", type=float, default=0.30)
    p.add_argument("--z-bottom", action="store_true")
    p.add_argument("--current-points-template", default="/home/a/deepinsight/data/260319/학연산_2026-03-19-161259/lidar/{stamp_us}.ply")
    p.add_argument("--current-points-preprocessed", action="store_true",
                   help="current-points-template으로 읽는 point가 이미 PointPillars 입력 좌표계로 전처리된 .npy인 경우 사용")
    p.add_argument("--yolo-labels-dir", required=True)
    p.add_argument("--yolo-person-class", type=int, default=0)
    p.add_argument("--yolo-conf", type=float, default=0.25)
    p.add_argument("--image-mode", default="closest_to_mid", choices=["closest_to_mid", "closest_to_first", "closest_to_last", "all_in_submap"])
    p.add_argument("--max-images-per-submap", type=int, default=1)
    p.add_argument("--max-image-time-diff", type=float, default=0.10)
    p.add_argument("--max-lidar-camera-time-diff", type=float, default=0.10)
    p.add_argument("--min-current-points-in-box", type=int, default=1)
    p.add_argument("--box-point-margin", type=float, default=0.15)
    p.add_argument("--edge-samples", type=int, default=3)
    p.add_argument("--min-visible-frac", type=float, default=0.30)
    p.add_argument("--iou-thresh", type=float, default=0.10)
    p.add_argument("--yolo-expand-ratio", type=float, default=0.30)
    p.add_argument("--center-distance-px", type=float, default=120.0)
    p.add_argument("--invert-t-lidar-imu", action="store_true")
    p.add_argument("--invert-imu-cam", action="store_true")
    p.add_argument("--yaml-key", default=None)
    p.add_argument("--yaml-index", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if not args.all and args.submap_id is None:
        raise SystemExit("--submap-id 또는 --all 필요")
    if args.all and args.scene_name is None:
        raise SystemExit("--all 모드에는 --scene-name 필요")

    raw_root = os.path.abspath(os.path.expanduser(args.raw_submap_root))
    openpcdet_root = os.path.abspath(os.path.expanduser(args.openpcdet_root))
    pano_root = os.path.abspath(os.path.expanduser(args.panorama_root))
    out_root = os.path.abspath(os.path.expanduser(args.output_root))
    os.makedirs(out_root, exist_ok=True)

    mapping_csv = os.path.join(openpcdet_root, "frame_mapping.csv")
    rows = load_mapping_csv(mapping_csv)
    T_cam = load_yaml_transform(args.extrinsic_yaml, args.yaml_key, args.yaml_index)
    classes = args.lidar_class if args.lidar_class else ["Pedestrian"]
    boxes_by_frame = load_result_pkl(args.result_pkl, classes, args.score_thresh)

    target_rows = collect_scene_rows(rows, args.scene_name) if args.all else [find_mapping_row(rows, args.submap_id, args.scene_name)]
    scene = args.scene_name if args.scene_name else target_rows[0].get("scene_name", "")
    pano = build_panorama_candidates(pano_root, scene)

    ctx = {"raw_submap_root": raw_root, "output_root": out_root, "mapping_dir": os.path.dirname(mapping_csv), "pano_candidates": pano, "T_imu_to_cam0_raw": T_cam, "boxes_by_frame": boxes_by_frame}

    csv_path = os.path.join(out_root, f"fusion_current_points_results_{scene}.csv")
    f = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(f)
    writer.writerow(["scene","submap_id","frame_stem","image_index","camera_image_ts","camera_image_ts_sec","current_lidar_frame_id","current_lidar_stamp","current_lidar_stamp_us","lidar_camera_dt","current_points_path","num_current_points","box_idx","class","score","x","y","z","dx","dy","dz","heading","num_current_points_in_box","is_current_box","status","remove_flag","reason","best_yolo_iou","best_yolo_idx","center_distance_px","match_reason","projected_cam","visible_frac","u1","v1","u2","v2"])

    total = {"KEEP_PERSON":0, "REMOVE_NON_PERSON":0, "REMOVE_NOT_CURRENT":0, "NO_PP_BOX":0}
    skipped, failed = [], []
    for i, row in enumerate(target_rows):
        sid = str(row.get("original_frame_name", "")).zfill(6)
        print(f"\n========== [{i+1}/{len(target_rows)}] submap {sid} ==========")
        try:
            c = process_submap(args, row, scene, ctx, writer)
            for k in total:
                total[k] += c.get(k, 0)
        except SkipSubmap as e:
            print(f"[SKIP] {sid}: {e}")
            skipped.append((sid, str(e)))
        except Exception as e:
            print(f"[FAIL] {sid}: {type(e).__name__}: {e}")
            failed.append((sid, str(e)))
            if not args.all:
                f.close()
                raise
    f.close()

    print("\n========== DONE ==========")
    print(f"scene              : {scene}")
    print(f"KEEP_PERSON        : {total['KEEP_PERSON']}")
    print(f"REMOVE_NON_PERSON  : {total['REMOVE_NON_PERSON']}")
    print(f"REMOVE_NOT_CURRENT : {total['REMOVE_NOT_CURRENT']}")
    print(f"NO_PP_BOX          : {total['NO_PP_BOX']}")
    print(f"skipped            : {len(skipped)}")
    print(f"failed             : {len(failed)}")
    print(f"result CSV         : {csv_path}")
    print(f"vis dir            : {os.path.join(out_root, 'vis')}")


if __name__ == "__main__":
    main()
