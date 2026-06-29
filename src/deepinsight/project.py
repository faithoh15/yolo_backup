
import os
import cv2
import yaml
import numpy as np
import open3d as o3d


def get_pcd_from_fisheye(img, config, sampling_step=4, sphere_radius=1.0):
    """
    어안 이미지의 픽셀을 구면 표면 위의 3D 점군으로 변환
    """
    h, w = img.shape[:2]
    K = np.array([
        [config['intrinsic'][0], 0, config['intrinsic'][2]],
        [0, config['intrinsic'][1], config['intrinsic'][3]],
        [0, 0, 1]
    ], dtype=np.float32)
    D = np.array(config['distortion'], dtype=np.float32)

    u = np.arange(0, w, sampling_step)
    v = np.arange(0, h, sampling_step)
    uu, vv = np.meshgrid(u, v)
    points_2d = np.stack((uu, vv), axis=-1).reshape(-1, 1, 2).astype(np.float32)

    undistorted = cv2.fisheye.undistortPoints(points_2d, K, D)
    undistorted = undistorted.reshape(-1, 2)

    x_c = undistorted[:, 0]
    y_c = undistorted[:, 1]
    z_c = np.ones_like(x_c)

    norm = np.sqrt(x_c**2 + y_c**2 + z_c**2)
    points_cam = np.stack((x_c / norm, y_c / norm, z_c / norm), axis=-1)

    points_cam = points_cam * sphere_radius

    pose = np.array(config['camera_pose'], dtype=np.float64).reshape(4, 4)
    R = pose[:3, :3]
    t = pose[:3, 3]

    points_world = (R @ points_cam.T).T + t

    colors = img[vv.reshape(-1), uu.reshape(-1)]
    colors = colors[:, ::-1] / 255.0

    return points_world, colors


def load_yaml_transform(yaml_path):
    """
    yaml에서 4x4 또는 3x4 변환행렬을 찾아 반환
    """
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
    """
    PLY에서 xyz와 intensity 추출
    intensity가 없으면 color 평균값 사용
    """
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


def filter_high_intensity(points, intensity, percentile=95):
    thr = np.percentile(intensity, percentile)
    mask = intensity >= thr
    return points[mask], intensity[mask], thr


def transform_points(points, T):
    pts_h = np.hstack([points, np.ones((points.shape[0], 1), dtype=np.float64)])
    pts_out = (T @ pts_h.T).T
    return pts_out[:, :3]


def project_points_to_sphere(points_cam, sphere_radius=1.0, positive_z_only=True):
    """
    카메라 좌표계의 3D 점들을 거리 정보 제거 후
    방향만 남겨 구면 표면 위로 정규화
    """
    pts = points_cam.copy()

    valid = np.isfinite(pts).all(axis=1)
    norm = np.linalg.norm(pts, axis=1)
    valid &= (norm > 1e-8)

    if positive_z_only:
        valid &= (pts[:, 2] > 0)

    pts_valid = pts[valid]
    norm_valid = np.linalg.norm(pts_valid, axis=1, keepdims=True)
    pts_sphere = pts_valid / norm_valid
    pts_sphere *= sphere_radius

    return pts_sphere, valid


def make_lidar_sphere_pcd(points_sphere, intensity):
    inten = intensity.copy()
    imin, imax = inten.min(), inten.max()

    if imax - imin < 1e-12:
        norm = np.zeros_like(inten)
    else:
        norm = (inten - imin) / (imax - imin)

    colors = np.stack([np.ones_like(norm), norm, np.zeros_like(norm)], axis=1)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_sphere)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def make_axis(size=0.3):
    return o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)


def make_sphere_wireframe(radius=1.0, color=[0.7, 0.7, 0.7]):
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=30)
    mesh.compute_vertex_normals()
    ls = o3d.geometry.LineSet.create_from_triangle_mesh(mesh)
    ls.paint_uniform_color(color)
    return ls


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
    """
    points: (N, 3) in camera frame

    pitch: x축 회전
    yaw  : y축 회전
    roll : z축 회전
    """
    R_offset = rotz(roll_deg) @ roty(yaw_deg) @ rotx(pitch_deg)
    return (R_offset @ points.T).T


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
    yaml_path = '/home/a/deepinsight/data/cali_test/2026-04-07-095200/calib/config/imu_camera0.yaml'

    sphere_radius = 1.0
    intensity_percentile = 0
    sampling_step = 4

    # ------------ 수동 보정값 ------------
    pitch_offset_deg = -1.0   # 위/아래
    yaw_offset_deg = 3.0     # 좌/우
    roll_offset_deg = -3.5    # 기울어짐
    # -----------------------------------

    img0 = cv2.imread(img0_path)
    img1 = cv2.imread(img1_path)

    if img0 is None or img1 is None:
        print("이미지 경로를 확인하세요.")
        return

    print("[1] 카메라 이미지 구면 점군 생성 중...")
    p0, c0 = get_pcd_from_fisheye(img0, cam0_config, sampling_step=sampling_step, sphere_radius=sphere_radius)
    p1, c1 = get_pcd_from_fisheye(img1, cam1_config, sampling_step=sampling_step, sphere_radius=sphere_radius)

    cam_pcd = o3d.geometry.PointCloud()
    cam_pcd.points = o3d.utility.Vector3dVector(np.vstack((p0, p1)))
    cam_pcd.colors = o3d.utility.Vector3dVector(np.vstack((c0, c1)))

    print("[2] PLY 로드 중...")
    lidar_points_imu, lidar_intensity = load_ply_points_and_intensity(ply_path)
    print(f"[INFO] 전체 LiDAR 점 수: {len(lidar_points_imu)}")

    print("[3] intensity 높은 점 선택 중...")
    lidar_hi, intensity_hi, thr = filter_high_intensity(
        lidar_points_imu, lidar_intensity, percentile=intensity_percentile
    )
    print(f"[INFO] intensity threshold: {thr}")
    print(f"[INFO] 선택된 점 수: {len(lidar_hi)}")

    print("[4] imu_camera0.yaml 로드 중...")
    T_yaml = load_yaml_transform(yaml_path)

    # 역행렬하지 않고 그대로 사용
    T_imu_to_cam0 = T_yaml
    print("[INFO] T_imu_to_cam0:")
    print(T_imu_to_cam0)

    lidar_cam0 = transform_points(lidar_hi, T_imu_to_cam0)

    # 수동 미세 보정
    lidar_cam0 = apply_manual_rotation_offset(
        lidar_cam0,
        pitch_deg=pitch_offset_deg,
        yaw_deg=yaw_offset_deg,
        roll_deg=roll_offset_deg
    )

    print("[5] LiDAR 점을 구면 표면 위로 투영 중...")
    lidar_sphere_cam0, valid_mask = project_points_to_sphere(
        lidar_cam0,
        sphere_radius=sphere_radius,
        positive_z_only=True
    )
    intensity_valid = intensity_hi[valid_mask]

    print(f"[INFO] 구면에 올라간 LiDAR 점 수: {len(lidar_sphere_cam0)}")

    cam0_pose = np.array(cam0_config['camera_pose'], dtype=np.float64).reshape(4, 4)
    R0 = cam0_pose[:3, :3]
    t0 = cam0_pose[:3, 3]
    lidar_sphere_world = (R0 @ lidar_sphere_cam0.T).T + t0

    lidar_sphere_pcd = make_lidar_sphere_pcd(lidar_sphere_world, intensity_valid)

    axis = make_axis(size=0.3)
    sphere_wire = make_sphere_wireframe(radius=sphere_radius)

    print("[6] Open3D 시각화 실행...")
    print(f"    pitch_offset_deg = {pitch_offset_deg}")
    print(f"    yaw_offset_deg   = {yaw_offset_deg}")
    print(f"    roll_offset_deg  = {roll_offset_deg}")

    o3d.visualization.draw_geometries(
        [cam_pcd, lidar_sphere_pcd, sphere_wire, axis],
        window_name="Fisheye Sphere Surface + LiDAR on Sphere",
        width=1280,
        height=720
    )


if __name__ == "__main__":
    main()