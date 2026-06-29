import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

def segment_and_cluster(ply_path):
    # 1. 데이터 로드
    pcd = o3d.io.read_point_cloud(ply_path)
    if not pcd.has_points(): return

    # 2. 법선 벡터 추정 및 수평면(바닥/천장) 분리
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.2, max_nn=30))
    normals = np.asarray(pcd.normals)
    z_normals = np.abs(normals[:, 2]) 
    
    is_horizontal = z_normals > 0.85 
    horizontal_indices = np.where(is_horizontal)[0]
    
    pcd_horizontal = pcd.select_by_index(horizontal_indices)
    pcd_vertical = pcd.select_by_index(horizontal_indices, invert=True)

    # 3. 바닥/천장 색상 지정
    if len(pcd_horizontal.points) > 0:
        points_h = np.asarray(pcd_horizontal.points)
        z_mean = np.mean(points_h[:, 2])
        ground_indices = np.where(points_h[:, 2] < z_mean)[0]
        pcd_ground = pcd_horizontal.select_by_index(ground_indices)
        pcd_ceiling = pcd_horizontal.select_by_index(ground_indices, invert=True)
        
        pcd_ground.paint_uniform_color([0.5, 0.5, 0.5]) # 바닥: 회색
        pcd_ceiling.paint_uniform_color([0.8, 0.2, 0.2]) # 천장: 연한 빨강
    else:
        pcd_ground = o3d.geometry.PointCloud()
        pcd_ceiling = o3d.geometry.PointCloud()

    # 4. 객체(Vertical) 클러스터링 진행
    # eps: 점 사이의 최대 거리 (0.2m = 20cm). 사람이 멀리 있다면 이 값을 0.25~0.3으로 키우세요.
    # min_points: 하나의 뭉치로 인정할 최소 점 개수.
    if len(pcd_vertical.points) > 0:
        with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
            labels = np.array(pcd_vertical.cluster_dbscan(eps=0.2, min_points=8, print_progress=True))

        max_label = labels.max()
        print(f"발견된 객체 개수: {max_label + 1}")

        # 클러스터별로 랜덤 색상 부여
        colors = plt.get_cmap("tab20")(labels / (max_label if max_label > 0 else 1))
        colors[labels < 0] = 0  # 노이즈는 검정색
        pcd_vertical.colors = o3d.utility.Vector3dVector(colors[:, :3])
    else:
        print("클러스터링할 객체 포인트가 없습니다.")

    # 5. 결과 시각화
    print("시각화: 회색(바닥), 연빨강(천장), 유색(개별 객체), 검정(노이즈)")
    o3d.visualization.draw_geometries([pcd_ground, pcd_ceiling, pcd_vertical],
                                      window_name="Final Clustering Results",
                                      width=1280, height=720)

# 실행
segment_and_cluster("/home/a/deepinsight/data/학연산_2026-03-19-161259/lidar/1773904414576479.ply")