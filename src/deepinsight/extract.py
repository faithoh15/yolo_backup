import os
import cv2
import yaml
import argparse
import numpy as np
import open3d as o3d


# =========================
# 기본 유틸
# =========================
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

    path, T = candidates[0]
    print(f"[INFO] 선택된 변환행렬: {path}")
    return T


def transform_points(points, T):
    pts_h = np.hstack([points, np.ones((points.shape[0], 1), dtype=np.float64)])
    pts_out = (T @ pts_h.T).T
    return pts_out[:, :3]


def rotx(deg):
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def roty(deg):
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rotz(deg):
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def get_manual_rotation_matrix(pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0):
    return rotz(roll_deg) @ roty(yaw_deg) @ rotx(pitch_deg)


def load_ply_points_and_intensity(ply_path):
    if not os.path.exists(ply_path):
        raise FileNotFoundError(f"PLY 파일 없음: {ply_path}")

    try:
        pcd_t = o3d.t.io.read_point_cloud(ply_path)
        xyz = pcd_t.point["positions"].numpy()

        intensity = None
        for key in ["intensity", "intensities", "reflectivity", "scalar_intensity"]:
            if key in pcd_t.point:
                intensity = pcd_t.point[key].numpy().reshape(-1)
                break

        if intensity is None:
            if "colors" in pcd_t.point:
                colors = pcd_t.point["colors"].numpy()
                if colors.max() > 1.0:
                    colors = colors / 255.0
                intensity = colors.mean(axis=1)
            else:
                intensity = np.ones((xyz.shape[0],), dtype=np.float64)

        return xyz.astype(np.float64), intensity.astype(np.float64)

    except Exception as e:
        print(f"[WARN] open3d.t 로드 실패: {e}")

    pcd = o3d.io.read_point_cloud(ply_path)
    xyz = np.asarray(pcd.points, dtype=np.float64)
    if len(pcd.colors) > 0:
        colors = np.asarray(pcd.colors, dtype=np.float64)
        intensity = colors.mean(axis=1)
    else:
        intensity = np.ones((xyz.shape[0],), dtype=np.float64)
    return xyz, intensity


# =========================
# 박스 저장/로딩
# =========================
def save_boxes_txt(boxes, txt_path):
    os.makedirs(os.path.dirname(txt_path) or ".", exist_ok=True)
    with open(txt_path, "w") as f:
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            xa, xb = sorted([int(round(x1)), int(round(x2))])
            ya, yb = sorted([int(round(y1)), int(round(y2))])
            f.write(f"box{i} {xa} {ya} {xb} {yb}\n")
    print(f"[INFO] 박스 저장 완료: {txt_path}")


def load_boxes_txt(txt_path):
    boxes = []
    with open(txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 5:
                label, x1, y1, x2, y2 = parts
            elif len(parts) == 4:
                label = f"box{len(boxes)}"
                x1, y1, x2, y2 = parts
            else:
                raise ValueError(f"박스 txt 형식 오류: {line}")
            boxes.append({
                "label": label,
                "x1": int(float(x1)),
                "y1": int(float(y1)),
                "x2": int(float(x2)),
                "y2": int(float(y2)),
            })
    return boxes


# =========================
# 박스 그리기 UI
# =========================
class BoxDrawer:
    def __init__(self, image, window_name="Draw Boxes"):
        self.window_name = window_name
        self.base = image.copy()
        self.view = image.copy()
        self.boxes = []
        self.drawing = False
        self.start_pt = None
        self.end_pt = None

    def _redraw(self):
        self.view = self.base.copy()
        for i, (x1, y1, x2, y2) in enumerate(self.boxes):
            xa, xb = sorted([x1, x2])
            ya, yb = sorted([y1, y2])
            cv2.rectangle(self.view, (xa, ya), (xb, yb), (0, 255, 255), 2, lineType=cv2.LINE_8)
            cv2.putText(self.view, f"box{i}", (xa, max(0, ya - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_8)

        if self.drawing and self.start_pt is not None and self.end_pt is not None:
            cv2.rectangle(self.view, self.start_pt, self.end_pt, (0, 0, 255), 2, lineType=cv2.LINE_8)

        guide = "drag: draw | s: save | r: undo | c: clear | q: quit"
        cv2.putText(self.view, guide, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_8)

    def mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_pt = (x, y)
            self.end_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end_pt = (x, y)
            self._redraw()
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            self.end_pt = (x, y)
            self.boxes.append((self.start_pt[0], self.start_pt[1], self.end_pt[0], self.end_pt[1]))
            self.start_pt = None
            self.end_pt = None
            self._redraw()

    def run(self, save_txt_path):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_cb)
        self._redraw()

        while True:
            cv2.imshow(self.window_name, self.view)
            key = cv2.waitKey(20) & 0xFF

            if key == ord('r'):
                if self.boxes:
                    self.boxes.pop()
                    self._redraw()
            elif key == ord('c'):
                self.boxes = []
                self._redraw()
            elif key == ord('s'):
                save_boxes_txt(self.boxes, save_txt_path)
                print(f"[INFO] 저장된 박스 개수: {len(self.boxes)}")
            elif key == ord('q'):
                break

        cv2.destroyAllWindows()
        return self.boxes


# =========================
# 포인트 추출
# =========================
def points_in_boxes(x, y, boxes):
    selected = np.zeros((len(x),), dtype=bool)
    hit_box_ids = -np.ones((len(x),), dtype=np.int32)

    for bi, box in enumerate(boxes):
        xa, xb = sorted([box["x1"], box["x2"]])
        ya, yb = sorted([box["y1"], box["y2"]])
        mask = (x >= xa) & (x <= xb) & (y >= ya) & (y <= yb)
        update = mask & (~selected)
        hit_box_ids[update] = bi
        selected |= mask

    return selected, hit_box_ids


def cam_points_to_imu(points_cam, T_imu_to_cam, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0):
    R_off = get_manual_rotation_matrix(pitch_deg, yaw_deg, roll_deg)
    pts_cam_nominal = (R_off.T @ points_cam.T).T
    T_cam_to_imu = np.linalg.inv(T_imu_to_cam)
    return transform_points(pts_cam_nominal, T_cam_to_imu)


# =========================
# Open3D 시각화
# =========================
def make_pcd(points, colors=None):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if colors is not None and len(colors) == len(points):
        pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def visualize_selected_points(full_points_imu, selected_points_imu, selected_box_ids=None):
    geoms = []

    if full_points_imu is not None and len(full_points_imu) > 0:
        full_colors = np.tile(np.array([[0.35, 0.35, 0.35]], dtype=np.float64), (len(full_points_imu), 1))
        geoms.append(make_pcd(full_points_imu, full_colors))

    if selected_points_imu is not None and len(selected_points_imu) > 0:
        if selected_box_ids is None:
            sel_colors = np.tile(np.array([[1.0, 0.1, 0.1]], dtype=np.float64), (len(selected_points_imu), 1))
        else:
            palette = np.array([
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.5, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
            ], dtype=np.float64)
            sel_colors = palette[selected_box_ids % len(palette)]
        geoms.append(make_pcd(selected_points_imu, sel_colors))

    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0))
    o3d.visualization.draw_geometries(geoms, window_name="Selected LiDAR points in IMU frame", width=1400, height=900)


# =========================
# 메인 로직
# =========================
def annotate_mode(args):
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"이미지 로드 실패: {args.image}")

    drawer = BoxDrawer(img, window_name="Panorama Box Drawer")
    drawer.run(args.box_txt)


def extract_mode(args):
    meta = np.load(args.metadata_npz)
    boxes = load_boxes_txt(args.box_txt)
    if len(boxes) == 0:
        raise RuntimeError("박스가 비어 있습니다.")

    T_imu_to_cam0 = load_yaml_transform(args.extrinsic_yaml)

    cam0_pose = np.array([
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    ], dtype=np.float64).reshape(4, 4)

    cam1_pose = np.array([
        -0.99996716046216128, 0.0022443265198163749, 0.0077872328663178116, 0.00066739985531416232,
         0.0019384446072048811, 0.99923469233626983, -0.03906753209692674, -0.001925535560383022,
        -0.0078689535356748774, -0.039051154017673423, -0.99920622843342044, -0.10327724585099531,
         0, 0, 0, 1
    ], dtype=np.float64).reshape(4, 4)

    T_imu_to_cam1 = np.linalg.inv(cam1_pose) @ cam0_pose @ T_imu_to_cam0

    x0 = meta["cam0_pano_x"].astype(np.float64)
    y0 = meta["cam0_pano_y"].astype(np.float64)
    pts0_cam = meta["cam0_points_cam"].astype(np.float64)

    x1 = meta["cam1_pano_x"].astype(np.float64)
    y1 = meta["cam1_pano_y"].astype(np.float64)
    pts1_cam = meta["cam1_points_cam"].astype(np.float64)

    mask0, box_ids0 = points_in_boxes(x0, y0, boxes)
    mask1, box_ids1 = points_in_boxes(x1, y1, boxes)

    sel0_cam = pts0_cam[mask0]
    sel1_cam = pts1_cam[mask1]
    sel0_box_ids = box_ids0[mask0]
    sel1_box_ids = box_ids1[mask1]

    sel0_imu = cam_points_to_imu(sel0_cam, T_imu_to_cam0, args.pitch0, args.yaw0, args.roll0)
    sel1_imu = cam_points_to_imu(sel1_cam, T_imu_to_cam1, args.pitch1, args.yaw1, args.roll1)

    all_selected_imu = np.vstack([sel0_imu, sel1_imu]) if (len(sel0_imu) + len(sel1_imu)) > 0 else np.zeros((0, 3), dtype=np.float64)
    all_box_ids = np.concatenate([sel0_box_ids, sel1_box_ids]) if (len(sel0_box_ids) + len(sel1_box_ids)) > 0 else np.zeros((0,), dtype=np.int32)

    print(f"[INFO] cam0 박스 내 포인트 수: {len(sel0_imu)}")
    print(f"[INFO] cam1 박스 내 포인트 수: {len(sel1_imu)}")
    print(f"[INFO] 총 선택 포인트 수: {len(all_selected_imu)}")

    os.makedirs(args.output_dir, exist_ok=True)
    np.savez(
        os.path.join(args.output_dir, "selected_points_in_boxes.npz"),
        selected_points_imu=all_selected_imu.astype(np.float32),
        selected_box_ids=all_box_ids.astype(np.int32),
        cam0_selected_points_imu=sel0_imu.astype(np.float32),
        cam1_selected_points_imu=sel1_imu.astype(np.float32),
    )

    if args.save_ply:
        pcd = make_pcd(all_selected_imu, np.tile(np.array([[1.0, 0.1, 0.1]]), (len(all_selected_imu), 1)))
        o3d.io.write_point_cloud(os.path.join(args.output_dir, "selected_points_in_boxes.ply"), pcd)
        print(f"[INFO] PLY 저장 완료: {os.path.join(args.output_dir, 'selected_points_in_boxes.ply')}")

    full_points_imu = None
    if args.full_ply is not None:
        full_points_imu, _ = load_ply_points_and_intensity(args.full_ply)

    if args.visualize:
        visualize_selected_points(full_points_imu, all_selected_imu, all_box_ids)


def main():
    parser = argparse.ArgumentParser(description="파노라마 박스 그리기 + 박스 내 LiDAR 포인트 추출 + IMU 좌표계 Open3D 시각화")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    p_annot = subparsers.add_parser("annotate", help="파노라마 이미지에 박스를 그리고 txt로 저장")
    p_annot.add_argument("--image", required=True, help="파노라마 이미지 경로")
    p_annot.add_argument("--box-txt", required=True, help="저장할 박스 txt 경로")

    p_ext = subparsers.add_parser("extract", help="박스 txt를 읽어 박스 내 포인트를 IMU 좌표계로 추출")
    p_ext.add_argument("--metadata-npz", required=True, help="test.py가 저장한 projected_lidar_panorama_metadata.npz 경로")
    p_ext.add_argument("--box-txt", required=True, help="annotate 단계에서 저장한 박스 txt 경로")
    p_ext.add_argument("--extrinsic-yaml", required=True, help="imu_camera0.yaml 경로")
    p_ext.add_argument("--output-dir", default="output_box_extract", help="출력 폴더")
    p_ext.add_argument("--full-ply", default=None, help="전체 IMU 포인트와 함께 보고 싶을 때 원본 PLY 경로")
    p_ext.add_argument("--save-ply", action="store_true", help="선택된 포인트를 ply로 저장")
    p_ext.add_argument("--visualize", action="store_true", help="Open3D로 시각화")
    p_ext.add_argument("--pitch0", type=float, default=-1.0)
    p_ext.add_argument("--yaw0", type=float, default=3.0)
    p_ext.add_argument("--roll0", type=float, default=-3.5)
    p_ext.add_argument("--pitch1", type=float, default=0.0)
    p_ext.add_argument("--yaw1", type=float, default=0.0)
    p_ext.add_argument("--roll1", type=float, default=0.0)

    args = parser.parse_args()

    if args.mode == "annotate":
        annotate_mode(args)
    elif args.mode == "extract":
        extract_mode(args)


if __name__ == "__main__":
    main()