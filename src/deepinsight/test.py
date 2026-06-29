# import os
# import cv2
# import yaml
# import numpy as np
# import open3d as o3d


# def get_pcd_from_fisheye(img, config, sampling_step=4, sphere_radius=1.0):
#     h, w = img.shape[:2]
#     K = np.array([
#         [config['intrinsic'][0], 0, config['intrinsic'][2]],
#         [0, config['intrinsic'][1], config['intrinsic'][3]],
#         [0, 0, 1]
#     ], dtype=np.float32)
#     D = np.array(config['distortion'], dtype=np.float32)

#     u = np.arange(0, w, sampling_step)
#     v = np.arange(0, h, sampling_step)
#     uu, vv = np.meshgrid(u, v)
#     points_2d = np.stack((uu, vv), axis=-1).reshape(-1, 1, 2).astype(np.float32)

#     undistorted = cv2.fisheye.undistortPoints(points_2d, K, D)
#     undistorted = undistorted.reshape(-1, 2)

#     x_c = undistorted[:, 0]
#     y_c = undistorted[:, 1]
#     z_c = np.ones_like(x_c)

#     norm = np.sqrt(x_c**2 + y_c**2 + z_c**2)
#     points_cam = np.stack((x_c / norm, y_c / norm, z_c / norm), axis=-1)
#     points_cam = points_cam * sphere_radius

#     pose = np.array(config['camera_pose'], dtype=np.float64).reshape(4, 4)
#     R = pose[:3, :3]
#     t = pose[:3, 3]

#     points_world = (R @ points_cam.T).T + t

#     colors = img[vv.reshape(-1), uu.reshape(-1)]
#     colors = colors[:, ::-1] / 255.0

#     return points_world, colors


# def load_yaml_transform(yaml_path):
#     with open(yaml_path, "r") as f:
#         data = yaml.safe_load(f)

#     candidates = []

#     def recurse(obj, path="root"):
#         if isinstance(obj, dict):
#             if all(k in obj for k in ["rows", "cols", "data"]):
#                 rows, cols = obj["rows"], obj["cols"]
#                 arr = np.array(obj["data"], dtype=np.float64).reshape(rows, cols)
#                 if (rows, cols) == (4, 4):
#                     candidates.append((path, arr))
#                 elif (rows, cols) == (3, 4):
#                     T = np.eye(4, dtype=np.float64)
#                     T[:3, :4] = arr
#                     candidates.append((path, T))

#             if "rotation" in obj and "translation" in obj:
#                 R = np.array(obj["rotation"], dtype=np.float64).reshape(3, 3)
#                 t = np.array(obj["translation"], dtype=np.float64).reshape(3)
#                 T = np.eye(4, dtype=np.float64)
#                 T[:3, :3] = R
#                 T[:3, 3] = t
#                 candidates.append((path, T))

#             for k, v in obj.items():
#                 if isinstance(v, list):
#                     arr = np.array(v, dtype=np.float64)
#                     if arr.size == 16:
#                         candidates.append((f"{path}.{k}", arr.reshape(4, 4)))
#                     elif arr.size == 12:
#                         T = np.eye(4, dtype=np.float64)
#                         T[:3, :4] = arr.reshape(3, 4)
#                         candidates.append((f"{path}.{k}", T))

#             for k, v in obj.items():
#                 recurse(v, f"{path}.{k}")

#         elif isinstance(obj, list):
#             try:
#                 arr = np.array(obj, dtype=np.float64)
#                 if arr.shape == (4, 4):
#                     candidates.append((path, arr))
#                 elif arr.shape == (3, 4):
#                     T = np.eye(4, dtype=np.float64)
#                     T[:3, :4] = arr
#                     candidates.append((path, T))
#             except Exception:
#                 pass

#             for i, item in enumerate(obj):
#                 recurse(item, f"{path}[{i}]")

#     recurse(data)

#     if len(candidates) == 0:
#         raise RuntimeError(f"YAML에서 변환행렬을 찾지 못했습니다: {yaml_path}")

#     print("\n[INFO] YAML에서 찾은 변환행렬 후보:")
#     for i, (p, T) in enumerate(candidates):
#         print(f"[{i}] {p}")
#         print(T)

#     path, T = candidates[0]
#     print(f"\n[INFO] 선택된 변환행렬: {path}")
#     return T


# def load_ply_points_and_intensity(ply_path):
#     if not os.path.exists(ply_path):
#         raise FileNotFoundError(f"PLY 파일 없음: {ply_path}")

#     try:
#         pcd_t = o3d.t.io.read_point_cloud(ply_path)

#         if "positions" not in pcd_t.point:
#             raise RuntimeError("positions 속성이 없습니다.")

#         xyz = pcd_t.point["positions"].numpy()

#         intensity = None
#         for key in ["intensity", "intensities", "reflectivity", "scalar_intensity"]:
#             if key in pcd_t.point:
#                 intensity = pcd_t.point[key].numpy().reshape(-1)
#                 print(f"[INFO] intensity key 사용: {key}")
#                 break

#         if intensity is None:
#             if "colors" in pcd_t.point:
#                 colors = pcd_t.point["colors"].numpy()
#                 if colors.max() > 1.0:
#                     colors = colors / 255.0
#                 intensity = colors.mean(axis=1)
#                 print("[WARN] intensity가 없어 color 평균값을 사용합니다.")
#             else:
#                 raise RuntimeError("intensity/color 속성이 없습니다.")

#         return xyz.astype(np.float64), intensity.astype(np.float64)

#     except Exception as e:
#         print(f"[WARN] open3d.t 로드 실패: {e}")

#     pcd = o3d.io.read_point_cloud(ply_path)
#     xyz = np.asarray(pcd.points, dtype=np.float64)
#     if len(pcd.colors) > 0:
#         colors = np.asarray(pcd.colors, dtype=np.float64)
#         intensity = colors.mean(axis=1)
#         print("[WARN] legacy open3d: color 평균값을 intensity로 사용합니다.")
#         return xyz, intensity
#     else:
#         raise RuntimeError("PLY에서 intensity를 읽지 못했습니다.")


# def filter_high_intensity(points, intensity, percentile=95):
#     thr = np.percentile(intensity, percentile)
#     mask = intensity >= thr
#     return points[mask], intensity[mask], thr


# def transform_points(points, T):
#     pts_h = np.hstack([points, np.ones((points.shape[0], 1), dtype=np.float64)])
#     pts_out = (T @ pts_h.T).T
#     return pts_out[:, :3]


# def rotx(deg):
#     th = np.deg2rad(deg)
#     c, s = np.cos(th), np.sin(th)
#     return np.array([
#         [1, 0, 0],
#         [0, c, -s],
#         [0, s,  c]
#     ], dtype=np.float64)


# def roty(deg):
#     th = np.deg2rad(deg)
#     c, s = np.cos(th), np.sin(th)
#     return np.array([
#         [ c, 0, s],
#         [ 0, 1, 0],
#         [-s, 0, c]
#     ], dtype=np.float64)


# def rotz(deg):
#     th = np.deg2rad(deg)
#     c, s = np.cos(th), np.sin(th)
#     return np.array([
#         [c, -s, 0],
#         [s,  c, 0],
#         [0,  0, 1]
#     ], dtype=np.float64)


# def apply_manual_rotation_offset(points, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0):
#     R_offset = rotz(roll_deg) @ roty(yaw_deg) @ rotx(pitch_deg)
#     return (R_offset @ points.T).T


# def project_points_to_sphere(points_cam, sphere_radius=1.0, positive_z_only=True):
#     pts = points_cam.copy()

#     valid = np.isfinite(pts).all(axis=1)
#     norm = np.linalg.norm(pts, axis=1)
#     valid &= (norm > 1e-8)

#     if positive_z_only:
#         valid &= (pts[:, 2] > 0)

#     pts_valid = pts[valid]
#     norm_valid = np.linalg.norm(pts_valid, axis=1, keepdims=True)
#     pts_sphere = pts_valid / norm_valid
#     pts_sphere *= sphere_radius

#     return pts_sphere, valid


# def make_lidar_sphere_pcd(points_sphere, intensity, mode="rg"):
#     inten = intensity.copy()
#     imin, imax = inten.min(), inten.max()

#     if imax - imin < 1e-12:
#         norm = np.zeros_like(inten)
#     else:
#         norm = (inten - imin) / (imax - imin)

#     if mode == "rg":
#         colors = np.stack([np.ones_like(norm), norm, np.zeros_like(norm)], axis=1)
#     else:
#         colors = np.stack([np.zeros_like(norm), norm, np.ones_like(norm)], axis=1)

#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(points_sphere)
#     pcd.colors = o3d.utility.Vector3dVector(colors)
#     return pcd


# def make_axis(size=0.3):
#     return o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)


# def make_sphere_wireframe(radius=1.0, color=[0.7, 0.7, 0.7]):
#     mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=30)
#     mesh.compute_vertex_normals()
#     ls = o3d.geometry.LineSet.create_from_triangle_mesh(mesh)
#     ls.paint_uniform_color(color)
#     return ls


# def directions_to_equirectangular(points_unit, width, height):
#     x = points_unit[:, 0]
#     y = points_unit[:, 1]
#     z = points_unit[:, 2]

#     lon = np.arctan2(x, z)
#     lat = np.arcsin(np.clip(y, -1.0, 1.0))

#     x_eq = (lon + np.pi) / (2 * np.pi) * width
#     y_eq = (np.pi / 2 - lat) / np.pi * height
#     return x_eq, y_eq


# def render_sphere_to_equirectangular(points, colors, width=2048, height=1024, point_size=1, bg_color=(0, 0, 0)):
#     img = np.zeros((height, width, 3), dtype=np.uint8)
#     img[:] = np.array(bg_color, dtype=np.uint8)

#     norm = np.linalg.norm(points, axis=1, keepdims=True)
#     points_unit = points / np.maximum(norm, 1e-12)

#     x_eq, y_eq = directions_to_equirectangular(points_unit, width, height)
#     xi = np.round(x_eq).astype(np.int32)
#     yi = np.round(y_eq).astype(np.int32)

#     valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
#     xi = xi[valid]
#     yi = yi[valid]
#     cols = (colors[valid][:, ::-1] * 255.0).astype(np.uint8)

#     for x, y, c in zip(xi, yi, cols):
#         cv2.circle(img, (x, y), point_size, tuple(int(v) for v in c.tolist()), -1, lineType=cv2.LINE_AA)

#     return img


# def camera_pose_apply(points_cam_on_sphere, camera_pose):
#     pose = np.array(camera_pose, dtype=np.float64).reshape(4, 4)
#     R = pose[:3, :3]
#     t = pose[:3, 3]
#     return (R @ points_cam_on_sphere.T).T + t


# def process_lidar_for_camera(
#     lidar_points_imu,
#     lidar_intensity,
#     T_imu_to_cam,
#     camera_pose,
#     pitch_deg=0.0,
#     yaw_deg=0.0,
#     roll_deg=0.0,
#     sphere_radius=1.0,
#     positive_z_only=True,
# ):
#     lidar_cam = transform_points(lidar_points_imu, T_imu_to_cam)
#     lidar_cam = apply_manual_rotation_offset(
#         lidar_cam,
#         pitch_deg=pitch_deg,
#         yaw_deg=yaw_deg,
#         roll_deg=roll_deg
#     )

#     ranges = np.linalg.norm(lidar_cam, axis=1)

#     lidar_sphere_cam, valid_mask = project_points_to_sphere(
#         lidar_cam,
#         sphere_radius=sphere_radius,
#         positive_z_only=positive_z_only
#     )
#     intensity_valid = lidar_intensity[valid_mask]
#     lidar_cam_valid = lidar_cam[valid_mask]
#     ranges_valid = ranges[valid_mask]

#     lidar_sphere_world = camera_pose_apply(lidar_sphere_cam, camera_pose)

#     metadata = {
#         "points_cam": lidar_cam_valid,
#         "ranges": ranges_valid,
#         "intensity": intensity_valid,
#         "sphere_points_cam": lidar_sphere_cam,
#         "valid_mask": valid_mask
#     }
#     return lidar_sphere_world, intensity_valid, metadata


# def main():
#     cam0_config = {
#         'camera_pose': [1, 0, 0, 0,
#                         0, 1, 0, 0,
#                         0, 0, 1, 0,
#                         0, 0, 0, 1],
#         'intrinsic': [965.90877944670967, 965.97471560145709,
#                       1999.094729352269, 1492.228296927573],
#         'distortion': [-0.03306199681585157, 0.0047174528175672322,
#                        -0.00507784114571482, 0.00089811741537667992]
#     }

#     cam1_config = {
#         'camera_pose': [-0.99996716046216128, 0.0022443265198163749, 0.0077872328663178116, 0.00066739985531416232,
#                          0.0019384446072048811, 0.99923469233626983, -0.03906753209692674, -0.001925535560383022,
#                         -0.0078689535356748774, -0.039051154017673423, -0.99920622843342044, -0.10327724585099531,
#                          0, 0, 0, 1],
#         'intrinsic': [969.73113540017061, 968.31457975362196,
#                       1984.415193052632, 1505.5329016480209],
#         'distortion': [-0.035216226015143043, 0.0018545308431676571,
#                        -0.0016414704267239319, 7.4939302041152216E-05]
#     }

#     img0_path = 'src/deepinsight/data/cam0_1775526793069655.jpg'
#     img1_path = 'src/deepinsight/data/cam1_1775526793069638.jpg'
#     ply_path = 'src/deepinsight/data/1775526793062113.ply'
#     yaml_cam0_path = '/home/a/deepinsight/data/cali_test/2026-04-07-095200/calib/config/imu_camera0.yaml'

#     out_dir = 'output'
#     os.makedirs(out_dir, exist_ok=True)

#     sphere_radius = 1.0
#     intensity_percentile = 0
#     sampling_step = 4

#     # cam0 보정
#     pitch0 = -1.0
#     yaw0 = 3.0
#     roll0 = -3.5

#     # cam1 보정
#     pitch1 = 0.0
#     yaw1 = 0.0
#     roll1 = 0.0

#     eq_width = 2048
#     eq_height = 1024
#     point_size = 1

#     img0 = cv2.imread(img0_path)
#     img1 = cv2.imread(img1_path)

#     if img0 is None or img1 is None:
#         print("이미지 경로를 확인하세요.")
#         return

#     print("[1] 카메라 이미지 구면 점군 생성 중...")
#     p0, c0 = get_pcd_from_fisheye(img0, cam0_config, sampling_step=sampling_step, sphere_radius=sphere_radius)
#     p1, c1 = get_pcd_from_fisheye(img1, cam1_config, sampling_step=sampling_step, sphere_radius=sphere_radius)

#     cam_pcd = o3d.geometry.PointCloud()
#     cam_pcd.points = o3d.utility.Vector3dVector(np.vstack((p0, p1)))
#     cam_pcd.colors = o3d.utility.Vector3dVector(np.vstack((c0, c1)))

#     print("[2] PLY 로드 중...")
#     lidar_points_imu, lidar_intensity = load_ply_points_and_intensity(ply_path)
#     print(f"[INFO] 전체 LiDAR 점 수: {len(lidar_points_imu)}")

#     print("[3] intensity 필터 적용 중...")
#     lidar_hi, intensity_hi, thr = filter_high_intensity(
#         lidar_points_imu, lidar_intensity, percentile=intensity_percentile
#     )
#     print(f"[INFO] intensity threshold: {thr}")
#     print(f"[INFO] 선택된 점 수: {len(lidar_hi)}")

#     print("[4] imu-camera0 외부파라미터 로드 중...")
#     T_imu_to_cam0 = load_yaml_transform(yaml_cam0_path)

#     cam0_pose = np.array(cam0_config['camera_pose'], dtype=np.float64).reshape(4, 4)
#     cam1_pose = np.array(cam1_config['camera_pose'], dtype=np.float64).reshape(4, 4)

#     # world == cam0 이라는 현재 설정을 일반형으로 표현
#     T_imu_to_cam1 = np.linalg.inv(cam1_pose) @ cam0_pose @ T_imu_to_cam0

#     print("[INFO] T_imu_to_cam0:")
#     print(T_imu_to_cam0)
#     print("[INFO] T_imu_to_cam1 (camera1 pose로 계산):")
#     print(T_imu_to_cam1)

#     print("[5] cam0 LiDAR 구면 투영...")
#     lidar0_world, intensity0, meta0 = process_lidar_for_camera(
#         lidar_hi, intensity_hi,
#         T_imu_to_cam0,
#         cam0_config['camera_pose'],
#         pitch_deg=pitch0,
#         yaw_deg=yaw0,
#         roll_deg=roll0,
#         sphere_radius=sphere_radius,
#         positive_z_only=True
#     )

#     print("[6] cam1 LiDAR 구면 투영...")
#     lidar1_world, intensity1, meta1 = process_lidar_for_camera(
#         lidar_hi, intensity_hi,
#         T_imu_to_cam1,
#         cam1_config['camera_pose'],
#         pitch_deg=pitch1,
#         yaw_deg=yaw1,
#         roll_deg=roll1,
#         sphere_radius=sphere_radius,
#         positive_z_only=True
#     )

#     lidar0_pcd = make_lidar_sphere_pcd(lidar0_world, intensity0, mode="rg")
#     lidar1_pcd = make_lidar_sphere_pcd(lidar1_world, intensity1, mode="gb")

#     axis = make_axis(size=0.3)
#     sphere_wire = make_sphere_wireframe(radius=sphere_radius)

#     print("[7] Open3D 시각화...")
#     o3d.visualization.draw_geometries(
#         [cam_pcd, lidar0_pcd, lidar1_pcd, sphere_wire, axis],
#         window_name="cam0+cam1 Fisheye Sphere + LiDAR",
#         width=1280,
#         height=720
#     )

#     print("[8] equirectangular 저장 중...")
#     cam_eq = render_sphere_to_equirectangular(
#         np.vstack([p0, p1]),
#         np.vstack([c0, c1]),
#         width=eq_width,
#         height=eq_height,
#         point_size=point_size,
#         bg_color=(0, 0, 0)
#     )

#     lidar0_colors = np.stack([
#         np.ones_like(intensity0),
#         (intensity0 - intensity0.min()) / (max(intensity0.max() - intensity0.min(), 1e-12)),
#         np.zeros_like(intensity0)
#     ], axis=1)

#     lidar1_colors = np.stack([
#         np.zeros_like(intensity1),
#         (intensity1 - intensity1.min()) / (max(intensity1.max() - intensity1.min(), 1e-12)),
#         np.ones_like(intensity1)
#     ], axis=1)

#     lidar0_eq = render_sphere_to_equirectangular(
#         lidar0_world, lidar0_colors,
#         width=eq_width, height=eq_height,
#         point_size=2, bg_color=(0, 0, 0)
#     )

#     lidar1_eq = render_sphere_to_equirectangular(
#         lidar1_world, lidar1_colors,
#         width=eq_width, height=eq_height,
#         point_size=2, bg_color=(0, 0, 0)
#     )

#     overlay_eq = cam_eq.copy()
#     overlay_eq = cv2.addWeighted(overlay_eq, 1.0, lidar0_eq, 0.9, 0)
#     overlay_eq = cv2.addWeighted(overlay_eq, 1.0, lidar1_eq, 0.9, 0)

#     cv2.imwrite(os.path.join(out_dir, "cam_sphere_equirectangular.png"), cam_eq)
#     cv2.imwrite(os.path.join(out_dir, "lidar_cam0_equirectangular.png"), lidar0_eq)
#     cv2.imwrite(os.path.join(out_dir, "lidar_cam1_equirectangular.png"), lidar1_eq)
#     cv2.imwrite(os.path.join(out_dir, "overlay_cam_lidar_equirectangular.png"), overlay_eq)

#     print("[9] box용 metadata 저장 중...")
#     x0, y0 = directions_to_equirectangular(
#         meta0["sphere_points_cam"] / np.maximum(np.linalg.norm(meta0["sphere_points_cam"], axis=1, keepdims=True), 1e-12),
#         eq_width, eq_height
#     )
#     x1, y1 = directions_to_equirectangular(
#         meta1["sphere_points_cam"] / np.maximum(np.linalg.norm(meta1["sphere_points_cam"], axis=1, keepdims=True), 1e-12),
#         eq_width, eq_height
#     )

#     np.savez(
#         os.path.join(out_dir, "projected_lidar_metadata.npz"),
#         cam0_eq_x=x0.astype(np.float32),
#         cam0_eq_y=y0.astype(np.float32),
#         cam0_points_cam=meta0["points_cam"].astype(np.float32),
#         cam0_ranges=meta0["ranges"].astype(np.float32),
#         cam0_intensity=meta0["intensity"].astype(np.float32),

#         cam1_eq_x=x1.astype(np.float32),
#         cam1_eq_y=y1.astype(np.float32),
#         cam1_points_cam=meta1["points_cam"].astype(np.float32),
#         cam1_ranges=meta1["ranges"].astype(np.float32),
#         cam1_intensity=meta1["intensity"].astype(np.float32),
#     )

#     print("[DONE]")
#     print(f"저장 폴더: {out_dir}")
#     print(" - cam_sphere_equirectangular.png")
#     print(" - lidar_cam0_equirectangular.png")
#     print(" - lidar_cam1_equirectangular.png")
#     print(" - overlay_cam_lidar_equirectangular.png")
#     print(" - projected_lidar_metadata.npz")


# if __name__ == "__main__":
#     main()

import os
import cv2
import yaml
import numpy as np
import open3d as o3d


def load_yaml_transform(yaml_path):
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    candidates = []

    def recurse(obj, path="root"):
        if isinstance(obj, dict):
            if all(k in obj for k in ["rows", "cols", "data"]):
                rows, cols = obj["rows"], obj["cols"]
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
                    arr = np.array(v, dtype=np.float64)
                    if arr.size == 16:
                        candidates.append((f"{path}.{k}", arr.reshape(4, 4)))
                    elif arr.size == 12:
                        T = np.eye(4, dtype=np.float64)
                        T[:3, :4] = arr.reshape(3, 4)
                        candidates.append((f"{path}.{k}", T))

            for k, v in obj.items():
                recurse(v, f"{path}.{k}")

        elif isinstance(obj, list):
            try:
                arr = np.array(obj, dtype=np.float64)
                if arr.shape == (4, 4):
                    candidates.append((path, arr))
                elif arr.shape == (3, 4):
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :4] = arr
                    candidates.append((path, T))
            except Exception:
                pass

            for i, item in enumerate(obj):
                recurse(item, f"{path}[{i}]")

    recurse(data)

    if len(candidates) == 0:
        raise RuntimeError(f"YAML에서 변환행렬을 찾지 못했습니다: {yaml_path}")

    print("\n[INFO] YAML에서 찾은 변환행렬 후보:")
    for i, (p, T) in enumerate(candidates):
        print(f"[{i}] {p}")
        print(T)

    path, T = candidates[0]
    print(f"\n[INFO] 선택된 변환행렬: {path}")
    return T


def load_ply_points_and_intensity(ply_path):
    if not os.path.exists(ply_path):
        raise FileNotFoundError(f"PLY 파일 없음: {ply_path}")

    try:
        pcd_t = o3d.t.io.read_point_cloud(ply_path)

        if "positions" not in pcd_t.point:
            raise RuntimeError("positions 속성이 없습니다.")

        xyz = pcd_t.point["positions"].numpy()

        intensity = None
        for key in ["intensity", "intensities", "reflectivity", "scalar_intensity"]:
            if key in pcd_t.point:
                intensity = pcd_t.point[key].numpy().reshape(-1)
                print(f"[INFO] intensity key 사용: {key}")
                break

        if intensity is None:
            if "colors" in pcd_t.point:
                colors = pcd_t.point["colors"].numpy()
                if colors.max() > 1.0:
                    colors = colors / 255.0
                intensity = colors.mean(axis=1)
                print("[WARN] intensity가 없어 color 평균값을 사용합니다.")
            else:
                raise RuntimeError("intensity/color 속성이 없습니다.")

        return xyz.astype(np.float64), intensity.astype(np.float64)

    except Exception as e:
        print(f"[WARN] open3d.t 로드 실패: {e}")

    pcd = o3d.io.read_point_cloud(ply_path)
    xyz = np.asarray(pcd.points, dtype=np.float64)
    if len(pcd.colors) > 0:
        colors = np.asarray(pcd.colors, dtype=np.float64)
        intensity = colors.mean(axis=1)
        print("[WARN] legacy open3d: color 평균값을 intensity로 사용합니다.")
        return xyz, intensity
    else:
        raise RuntimeError("PLY에서 intensity를 읽지 못했습니다.")


def filter_high_intensity(points, intensity, percentile=0):
    thr = np.percentile(intensity, percentile)
    mask = intensity >= thr
    return points[mask], intensity[mask], thr


def transform_points(points, T):
    pts_h = np.hstack([points, np.ones((points.shape[0], 1), dtype=np.float64)])
    pts_out = (T @ pts_h.T).T
    return pts_out[:, :3]


def rotx(deg):
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([
        [1, 0, 0],
        [0, c, -s],
        [0, s,  c]
    ], dtype=np.float64)


def roty(deg):
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([
        [ c, 0, s],
        [ 0, 1, 0],
        [-s, 0, c]
    ], dtype=np.float64)


def rotz(deg):
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ], dtype=np.float64)


def apply_manual_rotation_offset(points, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0):
    R_offset = rotz(roll_deg) @ roty(yaw_deg) @ rotx(pitch_deg)
    return (R_offset @ points.T).T


def create_panorama_maps(config, pano_w, pano_h, crop_h=15, crop_v=25, yaw_shift=np.pi / 2):
    """
    img_test.py와 동일한 파노라마 맵 생성 로직.
    """
    theta_start = np.radians(crop_h)
    theta_end = 2 * np.pi - np.radians(crop_h)
    phi_start = np.pi - np.radians(crop_v)
    phi_end = np.radians(crop_v)

    theta = np.linspace(theta_start, theta_end, pano_w)
    phi = np.linspace(phi_start, phi_end, pano_h)
    theta_g, phi_g = np.meshgrid(theta, phi)

    vx = np.sin(phi_g) * np.sin(theta_g - np.pi + yaw_shift)
    vy = np.cos(phi_g)
    vz = np.sin(phi_g) * np.cos(theta_g - np.pi + yaw_shift)

    points_3d = np.stack((vx, vy, vz), axis=-1).reshape(-1, 3).astype(np.float32)

    K = np.array([
        [config['intrinsic'][0], 0, config['intrinsic'][2]],
        [0, config['intrinsic'][1], config['intrinsic'][3]],
        [0, 0, 1]
    ], dtype=np.float32)
    D = np.array(config['distortion'], dtype=np.float32)

    pose = np.array(config['camera_pose'], dtype=np.float32).reshape(4, 4)
    R = pose[:3, :3]
    t = pose[:3, 3]

    R_inv = R.T
    t_inv = -R_inv @ t
    rotated_points = (points_3d @ R_inv.T) + t_inv

    rotated_points_res = rotated_points.reshape(-1, 1, 3)
    img_points, _ = cv2.fisheye.projectPoints(
        rotated_points_res,
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        K, D
    )

    map_x = img_points[:, 0, 0].reshape(pano_h, pano_w).astype(np.float32)
    map_y = img_points[:, 0, 1].reshape(pano_h, pano_w).astype(np.float32)

    z_in_cam = rotated_points[:, 2].reshape(pano_h, pano_w)
    mask = (z_in_cam > 0).astype(np.uint8)
    return map_x, map_y, mask


def build_panorama_from_fisheyes(img0, img1, cam0_config, cam1_config, pano_w, pano_h):
    map0_x, map0_y, mask0 = create_panorama_maps(cam0_config, pano_w, pano_h)
    map1_x, map1_y, mask1 = create_panorama_maps(cam1_config, pano_w, pano_h)

    res0 = cv2.remap(img0, map0_x, map0_y, cv2.INTER_LINEAR)
    res1 = cv2.remap(img1, map1_x, map1_y, cv2.INTER_LINEAR)

    mask0_f = mask0.astype(np.float32)[:, :, np.newaxis]
    mask1_f = mask1.astype(np.float32)[:, :, np.newaxis]
    combined_mask = mask0_f + mask1_f
    combined_mask[combined_mask == 0] = 1

    final_pano = (res0.astype(np.float32) * mask0_f + res1.astype(np.float32) * mask1_f) / combined_mask
    final_pano = final_pano.astype(np.uint8)
    return final_pano, (mask0, mask1)


def camera_dirs_to_panorama_pixels(points_cam, camera_pose, pano_w, pano_h, crop_h=15, crop_v=25, yaw_shift=np.pi/2):
    """
    LiDAR 점(카메라 좌표계)을 img_test.py와 같은 파노라마 좌표계로 변환.
    이미지 remap과 동일한 파노라마 방향계를 따르도록 camera_pose의 회전만 적용한다.
    """
    valid = np.isfinite(points_cam).all(axis=1)
    valid &= (np.linalg.norm(points_cam, axis=1) > 1e-8)
    valid &= (points_cam[:, 2] > 0)

    pts = points_cam[valid]
    dirs_cam = pts / np.linalg.norm(pts, axis=1, keepdims=True)

    pose = np.array(camera_pose, dtype=np.float64).reshape(4, 4)
    R = pose[:3, :3]

    dirs_pano = (R @ dirs_cam.T).T
    dirs_pano /= np.maximum(np.linalg.norm(dirs_pano, axis=1, keepdims=True), 1e-12)

    vx = dirs_pano[:, 0]
    vy = np.clip(dirs_pano[:, 1], -1.0, 1.0)
    vz = dirs_pano[:, 2]

    theta = np.arctan2(vx, vz) + np.pi - yaw_shift
    theta = np.mod(theta, 2 * np.pi)

    theta_start = np.radians(crop_h)
    theta_end = 2 * np.pi - np.radians(crop_h)
    theta_span = theta_end - theta_start

    # theta를 [theta_start, theta_end] 범위로 이동
    theta_adj = theta.copy()
    theta_adj[theta_adj < theta_start] += 2 * np.pi

    phi = np.arccos(vy)
    phi_start = np.pi - np.radians(crop_v)
    phi_end = np.radians(crop_v)

    x = (theta_adj - theta_start) / theta_span * (pano_w - 1)
    y = (phi - phi_start) / (phi_end - phi_start) * (pano_h - 1)

    in_bounds = (
        (theta_adj >= theta_start) & (theta_adj <= theta_end) &
        (phi >= min(phi_start, phi_end)) & (phi <= max(phi_start, phi_end)) &
        np.isfinite(x) & np.isfinite(y)
    )

    valid_indices = np.where(valid)[0][in_bounds]
    return x[in_bounds], y[in_bounds], valid_indices, pts[in_bounds]


def intensity_to_colors(intensity, mode="rg"):
    inten = intensity.astype(np.float64)
    imin, imax = inten.min(), inten.max()
    if imax - imin < 1e-12:
        norm = np.zeros_like(inten)
    else:
        norm = (inten - imin) / (imax - imin)

    if mode == "rg":
        colors = np.stack([np.ones_like(norm), norm, np.zeros_like(norm)], axis=1)
    elif mode == "gb":
        colors = np.stack([np.zeros_like(norm), norm, np.ones_like(norm)], axis=1)
    else:
        colors = np.stack([norm, norm, norm], axis=1)
    return colors


def render_points_on_panorama(base_img, x, y, colors_rgb, point_size=4, alpha=1.0, use_cross=True):
    overlay = np.zeros_like(base_img, dtype=np.uint8)
    xi = np.round(x).astype(np.int32)
    yi = np.round(y).astype(np.int32)

    valid = (xi >= 0) & (xi < base_img.shape[1]) & (yi >= 0) & (yi < base_img.shape[0])
    xi = xi[valid]
    yi = yi[valid]
    colors_bgr = (colors_rgb[valid][:, ::-1] * 255.0).astype(np.uint8)

    for px, py, c in zip(xi, yi, colors_bgr):
        color = tuple(int(v) for v in c.tolist())
        cv2.circle(overlay, (px, py), point_size, color, -1, lineType=cv2.LINE_8)
        if use_cross:
            arm = max(1, point_size - 1)
            cv2.line(overlay, (px - arm, py), (px + arm, py), color, 1, lineType=cv2.LINE_8)
            cv2.line(overlay, (px, py - arm), (px, py + arm), color, 1, lineType=cv2.LINE_8)

    if base_img is None:
        return overlay
    return cv2.addWeighted(base_img, 1.0, overlay, alpha, 0)


def process_lidar_for_camera(lidar_points_imu, lidar_intensity, T_imu_to_cam, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0):
    lidar_cam = transform_points(lidar_points_imu, T_imu_to_cam)
    lidar_cam = apply_manual_rotation_offset(
        lidar_cam,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        roll_deg=roll_deg
    )
    ranges = np.linalg.norm(lidar_cam, axis=1)
    return lidar_cam, ranges, lidar_intensity


def main():
    cam0_config = {
        'camera_pose': [1, 0, 0, 0,
                        0, 1, 0, 0,
                        0, 0, 1, 0,
                        0, 0, 0, 1],
        'intrinsic': [965.90877944670967, 965.97471560145709,
                      1999.094729352269, 1492.228296927573],
        'distortion': [-0.03306199681585157, 0.0047174528175672322,
                       -0.00507784114571482, 0.00089811741537667992]
    }

    cam1_config = {
        'camera_pose': [-0.99996716046216128, 0.0022443265198163749, 0.0077872328663178116, 0.00066739985531416232,
                         0.0019384446072048811, 0.99923469233626983, -0.03906753209692674, -0.001925535560383022,
                        -0.0078689535356748774, -0.039051154017673423, -0.99920622843342044, -0.10327724585099531,
                         0, 0, 0, 1],
        'intrinsic': [969.73113540017061, 968.31457975362196,
                      1984.415193052632, 1505.5329016480209],
        'distortion': [-0.035216226015143043, 0.0018545308431676571,
                       -0.0016414704267239319, 7.4939302041152216E-05]
    }

    img0_path = 'src/deepinsight/data/cam0_1775526793069655.jpg'
    img1_path = 'src/deepinsight/data/cam1_1775526793069638.jpg'
    ply_path = 'src/deepinsight/data/1775526793062113.ply'
    yaml_cam0_path = '/home/a/deepinsight/data/cali_test/2026-04-07-095200/calib/config/imu_camera0.yaml'

    out_dir = 'output'
    os.makedirs(out_dir, exist_ok=True)

    intensity_percentile = 0

    # 필요하면 수동 보정값 조정
    pitch0, yaw0, roll0 = -1.0, 3.0, -3.5
    pitch1, yaw1, roll1 = 0.0, 0.0, 0.0

    pano_w, pano_h = 8000, 3000
    point_size = 5

    img0 = cv2.imread(img0_path)
    img1 = cv2.imread(img1_path)
    if img0 is None or img1 is None:
        raise FileNotFoundError("카메라 이미지 경로를 확인하세요.")

    print("[1] 파노라마 이미지 생성 중...")
    pano_img, _ = build_panorama_from_fisheyes(img0, img1, cam0_config, cam1_config, pano_w, pano_h)

    print("[2] PLY 로드 중...")
    lidar_points_imu, lidar_intensity = load_ply_points_and_intensity(ply_path)
    print(f"[INFO] 전체 LiDAR 점 수: {len(lidar_points_imu)}")

    print("[3] intensity 필터 적용 중...")
    lidar_hi, intensity_hi, thr = filter_high_intensity(lidar_points_imu, lidar_intensity, percentile=intensity_percentile)
    print(f"[INFO] intensity threshold: {thr}")
    print(f"[INFO] 선택된 점 수: {len(lidar_hi)}")

    print("[4] imu-camera0 외부파라미터 로드 중...")
    T_imu_to_cam0 = load_yaml_transform(yaml_cam0_path)
    cam0_pose = np.array(cam0_config['camera_pose'], dtype=np.float64).reshape(4, 4)
    cam1_pose = np.array(cam1_config['camera_pose'], dtype=np.float64).reshape(4, 4)
    T_imu_to_cam1 = np.linalg.inv(cam1_pose) @ cam0_pose @ T_imu_to_cam0

    print("[5] LiDAR를 각 카메라 좌표계로 변환 중...")
    lidar0_cam, ranges0, intensity0_all = process_lidar_for_camera(
        lidar_hi, intensity_hi, T_imu_to_cam0, pitch_deg=pitch0, yaw_deg=yaw0, roll_deg=roll0
    )
    lidar1_cam, ranges1, intensity1_all = process_lidar_for_camera(
        lidar_hi, intensity_hi, T_imu_to_cam1, pitch_deg=pitch1, yaw_deg=yaw1, roll_deg=roll1
    )

    print("[6] 파노라마 좌표로 LiDAR 투영 중...")
    x0, y0, idx0, pts0_cam_valid = camera_dirs_to_panorama_pixels(
        lidar0_cam, cam0_config['camera_pose'], pano_w, pano_h
    )
    x1, y1, idx1, pts1_cam_valid = camera_dirs_to_panorama_pixels(
        lidar1_cam, cam1_config['camera_pose'], pano_w, pano_h
    )

    intensity0 = intensity0_all[idx0]
    intensity1 = intensity1_all[idx1]
    ranges0 = ranges0[idx0]
    ranges1 = ranges1[idx1]

    lidar0_colors = intensity_to_colors(intensity0, mode="rg")
    lidar1_colors = intensity_to_colors(intensity1, mode="gb")

    lidar0_only = render_points_on_panorama(np.zeros_like(pano_img), x0, y0, lidar0_colors, point_size=point_size, alpha=1.0)
    lidar1_only = render_points_on_panorama(np.zeros_like(pano_img), x1, y1, lidar1_colors, point_size=point_size, alpha=1.0)

    overlay = pano_img.copy()
    overlay = render_points_on_panorama(overlay, x0, y0, lidar0_colors, point_size=point_size, alpha=1.0)
    overlay = render_points_on_panorama(overlay, x1, y1, lidar1_colors, point_size=point_size, alpha=1.0)

    cv2.imwrite(os.path.join(out_dir, "panorama_image.png"), pano_img)
    cv2.imwrite(os.path.join(out_dir, "lidar_cam0_on_panorama.png"), lidar0_only)
    cv2.imwrite(os.path.join(out_dir, "lidar_cam1_on_panorama.png"), lidar1_only)
    cv2.imwrite(os.path.join(out_dir, "overlay_panorama_lidar.png"), overlay)

    print("[7] metadata 저장 중...")
    np.savez(
        os.path.join(out_dir, "projected_lidar_panorama_metadata.npz"),
        cam0_pano_x=x0.astype(np.float32),
        cam0_pano_y=y0.astype(np.float32),
        cam0_points_cam=pts0_cam_valid.astype(np.float32),
        cam0_ranges=ranges0.astype(np.float32),
        cam0_intensity=intensity0.astype(np.float32),
        cam1_pano_x=x1.astype(np.float32),
        cam1_pano_y=y1.astype(np.float32),
        cam1_points_cam=pts1_cam_valid.astype(np.float32),
        cam1_ranges=ranges1.astype(np.float32),
        cam1_intensity=intensity1.astype(np.float32),
        pano_width=np.array([pano_w], dtype=np.int32),
        pano_height=np.array([pano_h], dtype=np.int32),
    )

    print("[DONE]")
    print(f"저장 폴더: {out_dir}")
    print(" - panorama_image.png")
    print(" - lidar_cam0_on_panorama.png")
    print(" - lidar_cam1_on_panorama.png")
    print(" - overlay_panorama_lidar.png")
    print(" - projected_lidar_panorama_metadata.npz")


if __name__ == "__main__":
    main()