#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
raw current LiDAR frame point cloud(.ply)를
PointPillars/OpenPCDet 입력 좌표계로 변환하는 스크립트.

변환 순서:
    raw current LiDAR frame point
    -> world 좌표계
    -> submap origin 좌표계
    -> x-y/radius crop
    -> R_level 수평화
    -> ground_z_before_shift 만큼 z shift
    -> final x-y-z/radius crop
    -> .npy 저장
    -> 선택적으로 x-z 평면 시각화 이미지 저장

출력:
    output_root/
        by_submap/<scene_name>/<frame_stem>/<stamp_us>.npy
        flat/<stamp_us>.npy
        vis_xz/<scene_name>/<frame_stem>/<stamp_us>_xz.png
        manifest_current_points_pp.csv
"""

import argparse
import csv
import glob
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def normalize_frame_id(x):
    s = str(x).strip()

    if s == "":
        return s

    try:
        return str(int(float(s))).zfill(6)
    except Exception:
        return s.zfill(6)


def stamp_to_us(stamp_raw):
    return int((Decimal(str(stamp_raw)) * Decimal("1000000")).to_integral_value(
        rounding=ROUND_HALF_UP
    ))


def transform_points(points_xyz, T):
    points_xyz = np.asarray(points_xyz, dtype=np.float64)

    if points_xyz.shape[0] == 0:
        return points_xyz[:, :3].copy()

    pts_h = np.hstack([
        points_xyz[:, :3],
        np.ones((points_xyz.shape[0], 1), dtype=np.float64),
    ])

    return (T @ pts_h.T).T[:, :3]


def row_float(row, key, default=0.0):
    v = row.get(key, "")

    if v is None or str(v).strip() == "":
        return default

    return float(v)


def row_int(row, key, default=0):
    v = row.get(key, "")

    if v is None or str(v).strip() == "":
        return default

    return int(float(v))


def get_R_level(row):
    return np.array([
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


def load_ply_xyz_i(path):
    """
    ASCII 또는 binary_little_endian PLY에서 x, y, z, intensity를 읽는다.
    intensity가 없으면 0으로 채운다.

    return:
        [N, 4] = x, y, z, intensity
    """
    type_map = {
        "char": "i1",
        "uchar": "u1",
        "int8": "i1",
        "uint8": "u1",
        "short": "i2",
        "ushort": "u2",
        "int16": "i2",
        "uint16": "u2",
        "int": "i4",
        "uint": "u4",
        "int32": "i4",
        "uint32": "u4",
        "float": "f4",
        "float32": "f4",
        "double": "f8",
        "float64": "f8",
    }

    with open(path, "rb") as f:
        header = []

        while True:
            line = f.readline()

            if not line:
                raise RuntimeError(f"PLY header end not found: {path}")

            s = line.decode("utf-8", errors="ignore").strip()
            header.append(s)

            if s == "end_header":
                break

        fmt = None
        n = None
        props = []
        in_vertex = False

        for line in header:
            p = line.split()

            if not p:
                continue

            if p[0] == "format":
                fmt = p[1]

            elif p[0] == "element":
                if len(p) >= 3 and p[1] == "vertex":
                    n = int(p[2])
                    in_vertex = True
                else:
                    in_vertex = False

            elif p[0] == "property" and in_vertex and len(p) >= 3 and p[1] != "list":
                props.append((p[2], p[1]))

        names = [x[0] for x in props]

        if fmt is None or n is None or not all(k in names for k in ["x", "y", "z"]):
            raise RuntimeError(f"PLY x/y/z parse failed: {path}")

        intensity_name = None

        for cand in ["intensity", "reflectance", "reflectivity", "i"]:
            if cand in names:
                intensity_name = cand
                break

        if fmt == "ascii":
            pts = []

            for _ in range(n):
                vals = f.readline().decode("utf-8", errors="ignore").strip().split()

                if len(vals) < len(props):
                    continue

                row = {}

                for i, (name, _) in enumerate(props):
                    row[name] = float(vals[i])

                inten = row[intensity_name] if intensity_name else 0.0
                pts.append([row["x"], row["y"], row["z"], inten])

            return np.asarray(pts, dtype=np.float64)

        if fmt == "binary_little_endian":
            dtype = np.dtype([
                (name, "<" + type_map[typ])
                for name, typ in props
            ])

            data = np.fromfile(f, dtype=dtype, count=n)

            if intensity_name:
                inten = data[intensity_name].astype(np.float64)
            else:
                inten = np.zeros((n,), dtype=np.float64)

            return np.stack([
                data["x"].astype(np.float64),
                data["y"].astype(np.float64),
                data["z"].astype(np.float64),
                inten,
            ], axis=1)

        raise RuntimeError(f"Unsupported PLY format: {fmt}, path={path}")


def load_raw_points(path):
    path = os.path.expanduser(path)
    ext = os.path.splitext(path)[1].lower()

    if ext == ".ply":
        return load_ply_xyz_i(path)

    if ext == ".npy":
        arr = np.load(path)

        if arr.shape[1] >= 4:
            return arr[:, :4].astype(np.float64)

        return np.hstack([
            arr[:, :3].astype(np.float64),
            np.zeros((arr.shape[0], 1), dtype=np.float64),
        ])

    if ext == ".bin":
        arr = np.fromfile(path, dtype=np.float32)

        if arr.size % 4 == 0:
            arr = arr.reshape(-1, 4)
        elif arr.size % 3 == 0:
            arr = arr.reshape(-1, 3)
        else:
            raise RuntimeError(f"Cannot infer .bin point dim: {path}")

        if arr.shape[1] >= 4:
            return arr[:, :4].astype(np.float64)

        return np.hstack([
            arr[:, :3].astype(np.float64),
            np.zeros((arr.shape[0], 1), dtype=np.float64),
        ])

    raise RuntimeError(f"Unsupported raw point extension: {ext}, path={path}")


def load_mapping_csv(path):
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    by_frame = {}

    for row in rows:
        if str(row.get("frame_stem", "")).strip() != "":
            key = normalize_frame_id(row["frame_stem"])
        else:
            key = normalize_frame_id(row.get("original_frame_name", ""))

        by_frame[key] = row

    return rows, by_frame


def resolve_path(path_str, base_dir=None):
    if path_str is None or str(path_str).strip() == "":
        return None

    p = os.path.expanduser(str(path_str))

    if os.path.isabs(p):
        return p

    if base_dir:
        return os.path.abspath(os.path.join(base_dir, p))

    return os.path.abspath(p)


def find_data_txt(row, raw_submap_root, mapping_dir):
    p = resolve_path(row.get("data_txt", ""), mapping_dir)

    if p and os.path.exists(p):
        return p

    scene = str(row.get("scene_name", ""))
    original = str(row.get("original_frame_name", ""))

    candidates = [
        os.path.join(raw_submap_root, scene, "dump", original, "data.txt"),
        os.path.join(raw_submap_root, scene, "dump", original.zfill(6), "data.txt"),
    ]

    for p in candidates:
        if os.path.exists(p):
            return p

    raise FileNotFoundError(f"data.txt not found: scene={scene}, original={original}")


def parse_matrix4(lines, i):
    return np.asarray([
        [float(v) for v in lines[i + k].strip().split()]
        for k in range(4)
    ], dtype=np.float64)


def parse_data_txt(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    T_world_origin = None
    frames = []
    cur = None
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("T_world_origin"):
            T_world_origin = parse_matrix4(lines, i + 1)
            i += 5
            continue

        if line.startswith("frame_"):
            cur = {
                "id": None,
                "stamp": None,
                "stamp_raw": None,
                "stamp_us": None,
                "T_world_lidar": None,
            }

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

    if len(frames) == 0:
        raise RuntimeError(f"No frame info in data.txt: {path}")

    return T_world_origin, frames


def select_frame(frames, current_lidar_frame_id=None, current_lidar_stamp=None):
    if current_lidar_frame_id not in [None, ""]:
        try:
            tid = int(float(current_lidar_frame_id))

            for fr in frames:
                if int(fr["id"]) == tid:
                    return fr

        except Exception:
            pass

    if current_lidar_stamp not in [None, ""]:
        try:
            ts = float(current_lidar_stamp)
            return min(frames, key=lambda f: abs(float(f["stamp"]) - ts))

        except Exception:
            pass

    raise RuntimeError("current lidar frame id/stamp not provided")


def crop_xy(points_xyzi, x_min, x_max, y_min, y_max, radius):
    p = points_xyzi

    mask = (
        (p[:, 0] >= x_min) &
        (p[:, 0] <= x_max) &
        (p[:, 1] >= y_min) &
        (p[:, 1] <= y_max)
    )

    if radius is not None and radius > 0:
        mask &= (p[:, 0] ** 2 + p[:, 1] ** 2 <= radius ** 2)

    return p[mask]


def crop_xyz(points_xyzi, x_min, x_max, y_min, y_max, z_min, z_max, radius):
    p = points_xyzi

    mask = (
        (p[:, 0] >= x_min) &
        (p[:, 0] <= x_max) &
        (p[:, 1] >= y_min) &
        (p[:, 1] <= y_max) &
        (p[:, 2] >= z_min) &
        (p[:, 2] <= z_max)
    )

    if radius is not None and radius > 0:
        mask &= (p[:, 0] ** 2 + p[:, 1] ** 2 <= radius ** 2)

    return p[mask]


def preprocess_raw_current_points_to_pp(raw_xyzi, current_frame, T_world_origin, mapping_row, args):
    """
    raw current LiDAR coordinates -> PointPillars sample coordinates.

    return:
        [N, 4] = x, y, z, intensity
    """
    xyz_lidar = raw_xyzi[:, :3]

    if raw_xyzi.shape[1] >= 4:
        intensity = raw_xyzi[:, 3:4]
    else:
        intensity = np.zeros((raw_xyzi.shape[0], 1), dtype=np.float64)

    # 1. current LiDAR -> world
    xyz_world = transform_points(xyz_lidar, current_frame["T_world_lidar"])

    # 2. world -> submap origin
    xyz_origin = transform_points(xyz_world, np.linalg.inv(T_world_origin))

    pts = np.hstack([xyz_origin, intensity]).astype(np.float64)

    # 3. 수평화 전 x-y/radius crop
    x_min, x_max = -args.range_x, args.range_x
    y_min, y_max = -args.range_y, args.range_y
    radius = args.range_x if args.cylinder else None

    pts = crop_xy(
        pts,
        x_min,
        x_max,
        y_min,
        y_max,
        radius,
    )

    if pts.shape[0] == 0:
        return pts.astype(np.float32)

    # 4. R_level 수평화
    if row_int(mapping_row, "level_enabled", 1):
        R_level = get_R_level(mapping_row)
        pts[:, :3] = pts[:, :3] @ R_level.T

    # 5. ground z=0 shift
    if row_int(mapping_row, "zero_ground", 1):
        ground_z = row_float(mapping_row, "ground_z_before_shift", 0.0)
        pts[:, 2] -= ground_z

    # 6. 수평화 이후 final x-y-z/radius crop
    if args.crop_after_level:
        pts = crop_xyz(
            pts,
            x_min,
            x_max,
            y_min,
            y_max,
            args.z_min,
            args.z_max,
            radius,
        )

    return pts.astype(np.float32)


def save_xz_visualization(points_xyzi, save_path, scene, frame_stem, current_frame, raw_path, args):
    """
    전처리 완료된 PointPillars 입력 좌표계 point를 x-z 평면으로 저장한다.

    - x축: 전처리 후 x [m]
    - z축: 전처리 후 z [m]
    - z=0, z_min, z_max 보조선을 같이 표시한다.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(points_xyzi, dtype=np.float32)
    stride = max(int(args.xz_vis_stride), 1)

    fig, ax = plt.subplots(figsize=(9, 5))

    if pts.shape[0] > 0:
        vis_pts = pts[::stride]
        ax.scatter(
            vis_pts[:, 0],
            vis_pts[:, 2],
            s=float(args.xz_point_size),
            alpha=float(args.xz_alpha),
            marker=".",
            linewidths=0,
        )

        z = pts[:, 2]
        title_stats = (
            f"N={pts.shape[0]}, z=[{float(z.min()):.3f}, {float(z.max()):.3f}], "
            f"median={float(np.median(z)):.3f}"
        )
    else:
        title_stats = "N=0"

    ax.axhline(0.0, linestyle="-", linewidth=1.0, label="z=0 ground")
    ax.axhline(float(args.z_min), linestyle="--", linewidth=1.0, label=f"z_min={args.z_min}")
    ax.axhline(float(args.z_max), linestyle="--", linewidth=1.0, label=f"z_max={args.z_max}")

    ax.set_xlim(-float(args.range_x), float(args.range_x))
    ax.set_ylim(float(args.z_min) - 0.3, float(args.z_max) + 0.3)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.grid(True, linewidth=0.3)
    ax.legend(loc="upper right", fontsize=8)

    ax.set_title(
        f"preprocessed current point X-Z | scene={scene} | frame={frame_stem} | "
        f"stamp={current_frame['stamp_us']}\n{title_stats}"
    )

    raw_name = os.path.basename(str(raw_path))
    ax.text(
        0.01,
        0.01,
        f"raw: {raw_name}",
        transform=ax.transAxes,
        fontsize=7,
        va="bottom",
        ha="left",
    )

    fig.tight_layout()
    fig.savefig(save_path, dpi=int(args.xz_vis_dpi))
    plt.close(fig)


def expand_csv_paths(paths):
    out = []

    for p in paths:
        p = os.path.expanduser(p)

        if os.path.isdir(p):
            out.extend(sorted(glob.glob(os.path.join(p, "*.csv"))))

        elif "*" in p:
            out.extend(sorted(glob.glob(p)))

        else:
            out.append(p)

    result = []
    seen = set()

    for p in out:
        ap = os.path.abspath(p)

        if ap not in seen:
            seen.add(ap)
            result.append(ap)

    return result


def load_jobs_from_fusion_csv(paths, mapping_by_frame):
    """
    fusion_current_points_results_*.csv에서
    frame_stem, current_lidar_frame_id, current_lidar_stamp를 읽어
    실제 current frame 전처리 job을 만든다.
    """
    jobs = {}

    required = {
        "frame_stem",
        "current_lidar_frame_id",
        "current_lidar_stamp",
    }

    for path in expand_csv_paths(paths):
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])

            if not required.issubset(fields):
                print(f"[SKIP] not a current fusion csv: {path}")
                continue

            for row in reader:
                frame_stem = normalize_frame_id(row.get("frame_stem", ""))

                if frame_stem == "" or frame_stem not in mapping_by_frame:
                    continue

                current_id = str(row.get("current_lidar_frame_id", "")).strip()
                current_stamp = str(row.get("current_lidar_stamp", "")).strip()

                if current_id == "" and current_stamp == "":
                    continue

                key = (frame_stem, current_id, current_stamp)

                if key not in jobs:
                    jobs[key] = {
                        "frame_stem": frame_stem,
                        "current_lidar_frame_id": current_id,
                        "current_lidar_stamp": current_stamp,
                        "raw_hint": str(row.get("current_points_path", "")).strip(),
                    }

    return list(jobs.values())


def format_template(template, mapping_row, frame):
    scene = str(mapping_row.get("scene_name", ""))
    frame_stem = normalize_frame_id(
        mapping_row.get("frame_stem", mapping_row.get("original_frame_name", ""))
    )
    original = str(mapping_row.get("original_frame_name", ""))

    return template.format(
        scene=scene,
        scene_name=scene,
        frame_stem=frame_stem,
        submap_id=original,
        original_frame_name=original,
        stamp_raw=frame["stamp_raw"],
        stamp_us=frame["stamp_us"],
        frame_id=frame["id"],
        frame_id6=f"{int(frame['id']):06d}",
    )


def choose_raw_path(args, job, mapping_row, frame):
    # 주의:
    # fusion CSV의 current_points_path가 raw .ply일 때만 --use-current-points-path-from-fusion을 켜서 사용한다.
    # 이미 전처리된 /current_points_pp/.../*.npy이면 여기서 다시 전처리하면 좌표계가 꼬인다.
    if args.use_current_points_path_from_fusion and job.get("raw_hint"):
        p = os.path.expanduser(job["raw_hint"])

        if os.path.exists(p):
            ext = os.path.splitext(p)[1].lower()
            if ext == ".npy" and "current_points_pp" in p:
                print(f"[WARN] fusion current_points_path가 이미 전처리된 npy로 보임. raw-lidar-template 사용: {p}")
            else:
                return p

    p = os.path.expanduser(
        format_template(args.raw_lidar_template, mapping_row, frame)
    )

    if not os.path.exists(p):
        raise FileNotFoundError(f"raw lidar file not found: {p}")

    return p


def parse_args():
    p = argparse.ArgumentParser(
        description="Preprocess raw current LiDAR PLY files to PointPillars sample coordinates"
    )

    p.add_argument(
        "--frame-mapping-csv",
        required=True,
        help="/home/a/OpenPCDet/data/glim_10m/frame_mapping.csv",
    )

    p.add_argument(
        "--raw-submap-root",
        default="/home/a/glim_data/submap",
    )

    p.add_argument(
        "--fusion-csv",
        nargs="+",
        required=True,
        help="fusion_current_points_results_*.csv",
    )

    p.add_argument(
        "--raw-lidar-template",
        default="/home/a/deepinsight/data/260319/학연산_2026-03-19-161259/lidar/{stamp_us}.ply",
        help="raw current LiDAR path template",
    )

    p.add_argument(
        "--use-current-points-path-from-fusion",
        action="store_true",
        default=False,
        help="fusion CSV의 current_points_path를 raw point 경로로 사용. current_points_path가 이미 전처리된 .npy이면 사용하면 안 됨",
    )

    p.add_argument(
        "--output-root",
        default="/home/a/yolo/current_points_pp",
    )

    p.add_argument(
        "--write-flat",
        action="store_true",
        help="also write output_root/flat/{stamp_us}.npy",
    )

    p.add_argument("--overwrite", action="store_true")

    # original preprocessing defaults
    p.add_argument("--range-x", type=float, default=10.0)
    p.add_argument("--range-y", type=float, default=10.0)
    p.add_argument("--z-min", type=float, default=-0.3)
    p.add_argument("--z-max", type=float, default=3.0)

    p.add_argument("--cylinder", dest="cylinder", action="store_true", default=True)
    p.add_argument("--no-cylinder", dest="cylinder", action="store_false")

    p.add_argument("--crop-after-level", action="store_true", default=True)
    p.add_argument("--no-crop-after-level", dest="crop_after_level", action="store_false")

    p.add_argument(
        "--save-xz-vis",
        action="store_true",
        help="전처리된 current point를 x-z 평면 이미지로 저장",
    )

    p.add_argument(
        "--xz-vis-root",
        default=None,
        help="x-z 시각화 저장 root. 기본값: output_root/vis_xz",
    )

    p.add_argument("--xz-vis-stride", type=int, default=1, help="x-z 시각화 point stride")
    p.add_argument("--xz-point-size", type=float, default=0.5, help="x-z 시각화 point 크기")
    p.add_argument("--xz-alpha", type=float, default=0.35, help="x-z 시각화 point 투명도")
    p.add_argument("--xz-vis-dpi", type=int, default=160, help="x-z 시각화 저장 DPI")

    return p.parse_args()


def main():
    args = parse_args()

    output_root = Path(args.output_root).expanduser().resolve()
    by_submap_root = output_root / "by_submap"
    flat_root = output_root / "flat"

    by_submap_root.mkdir(parents=True, exist_ok=True)

    if args.write_flat:
        flat_root.mkdir(parents=True, exist_ok=True)

    if args.save_xz_vis:
        if args.xz_vis_root is None:
            xz_vis_root = output_root / "vis_xz"
        else:
            xz_vis_root = Path(args.xz_vis_root).expanduser().resolve()
        xz_vis_root.mkdir(parents=True, exist_ok=True)
    else:
        xz_vis_root = None

    mapping_csv = Path(args.frame_mapping_csv).expanduser().resolve()
    mapping_rows, mapping_by_frame = load_mapping_csv(mapping_csv)
    mapping_dir = str(mapping_csv.parent)

    jobs = load_jobs_from_fusion_csv(args.fusion_csv, mapping_by_frame)

    print("========== Current-frame point preprocessing ==========")
    print(f"frame_mapping_csv : {mapping_csv}")
    print(f"raw_submap_root   : {args.raw_submap_root}")
    print(f"raw_lidar_template: {args.raw_lidar_template}")
    print(f"output_root       : {output_root}")
    print(f"jobs              : {len(jobs)}")
    print(f"range             : x/y=±{args.range_x}, z=[{args.z_min},{args.z_max}], cylinder={args.cylinder}")
    print(f"save_xz_vis       : {args.save_xz_vis}")
    if args.save_xz_vis:
        print(f"xz_vis_root       : {xz_vis_root}")
    print("======================================================")

    manifest = []
    n_ok = 0
    n_fail = 0
    flat_seen = {}

    for idx, job in enumerate(jobs, start=1):
        frame_stem = normalize_frame_id(job["frame_stem"])
        row = mapping_by_frame.get(frame_stem)

        if row is None:
            print(f"[WARN] no mapping row: frame_stem={frame_stem}")
            n_fail += 1
            continue

        try:
            data_txt = find_data_txt(row, args.raw_submap_root, mapping_dir)
            T_world_origin, frames = parse_data_txt(data_txt)

            current_frame = select_frame(
                frames,
                current_lidar_frame_id=job.get("current_lidar_frame_id"),
                current_lidar_stamp=job.get("current_lidar_stamp"),
            )

            raw_path = choose_raw_path(args, job, row, current_frame)

            raw_points = load_raw_points(raw_path)

            pp_points = preprocess_raw_current_points_to_pp(
                raw_points,
                current_frame,
                T_world_origin,
                row,
                args,
            )

            scene = str(row.get("scene_name", "unknown_scene"))

            subdir = by_submap_root / scene / frame_stem
            subdir.mkdir(parents=True, exist_ok=True)

            out_path = subdir / f"{current_frame['stamp_us']}.npy"

            if not out_path.exists() or args.overwrite:
                np.save(out_path, pp_points.astype(np.float32))

            flat_path = ""

            if args.write_flat:
                fp = flat_root / f"{current_frame['stamp_us']}.npy"
                stamp_key = str(current_frame["stamp_us"])

                if stamp_key in flat_seen and flat_seen[stamp_key] != str(out_path):
                    print(f"[WARN] flat collision for stamp_us={stamp_key}; keep first flat file")

                else:
                    if not fp.exists() or args.overwrite:
                        np.save(fp, pp_points.astype(np.float32))

                    flat_seen[stamp_key] = str(out_path)
                    flat_path = str(fp)

            xz_vis_path = ""

            if args.save_xz_vis:
                vis_subdir = xz_vis_root / scene / frame_stem
                vis_subdir.mkdir(parents=True, exist_ok=True)

                xz_path = vis_subdir / f"{current_frame['stamp_us']}_xz.png"

                save_xz_visualization(
                    pp_points,
                    xz_path,
                    scene,
                    frame_stem,
                    current_frame,
                    raw_path,
                    args,
                )

                xz_vis_path = str(xz_path)

            manifest.append({
                "frame_stem": frame_stem,
                "scene_name": scene,
                "original_frame_name": row.get("original_frame_name", ""),
                "current_lidar_frame_id": current_frame["id"],
                "current_lidar_stamp": current_frame["stamp_raw"],
                "current_lidar_stamp_us": current_frame["stamp_us"],
                "raw_points_path": raw_path,
                "preprocessed_points_path": str(out_path),
                "xz_vis_path": xz_vis_path,
                "flat_points_path": flat_path,
                "num_raw_points": int(raw_points.shape[0]),
                "num_preprocessed_points": int(pp_points.shape[0]),
                "data_txt": data_txt,
            })

            n_ok += 1

            if idx % 20 == 0 or idx == len(jobs):
                print(f"[INFO] {idx}/{len(jobs)} done, ok={n_ok}, fail={n_fail}")

        except Exception as e:
            print(f"[FAIL] job={job}: {type(e).__name__}: {e}")
            n_fail += 1

    manifest_path = output_root / "manifest_current_points_pp.csv"

    if manifest:
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
            writer.writeheader()
            writer.writerows(manifest)

    print("\n========== DONE ==========")
    print(f"ok                       : {n_ok}")
    print(f"fail                     : {n_fail}")
    print(f"manifest                 : {manifest_path}")
    print(f"by_submap template       : {output_root}/by_submap/{{scene_name}}/{{frame_stem}}/{{stamp_us}}.npy")

    if args.write_flat:
        print(f"flat template            : {output_root}/flat/{{stamp_us}}.npy")

    if args.save_xz_vis:
        print(f"x-z visualization root   : {xz_vis_root}")

    print("==========================")


if __name__ == "__main__":
    main()