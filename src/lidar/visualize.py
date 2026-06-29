import open3d as o3d
import os
import glob
import numpy as np

def visualize_lidar_one_by_one(folder_path):
    file_pattern = os.path.join(folder_path, "*.ply")
    ply_files = sorted(glob.glob(file_pattern))

    if not ply_files:
        print(f"파일을 찾을 수 없습니다: {folder_path}")
        return

    state = {"index": 0}

    def set_front_view(vis, pcd):
        """포인트클라우드를 정면에서 보도록 카메라 시점 설정"""
        ctr = vis.get_view_control()
        
        # 뷰포트 초기화 및 설정 (필요에 따라 방향 조절)
        ctr.set_front([-1.0, 0.0, 0.0])  # 카메라가 바라보는 방향
        ctr.set_up([0.0, 0.0, 1.0])     # Z축을 위로
        ctr.set_zoom(0.5)

    def load_pcd(vis, index):
        """인덱스에 해당하는 파일을 로드하여 화면에 업데이트"""
        file_path = ply_files[index]
        pcd = o3d.io.read_point_cloud(file_path)

        # 기존 데이터를 지우고 새 데이터를 추가
        vis.clear_geometries()
        
        # 1. 포인트 클라우드 추가
        vis.add_geometry(pcd)
        
        # 2. 좌표축 추가 (size는 데이터 크기에 맞춰 조절하세요. 1.0 ~ 5.0 추천)
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0, origin=[0, 0, 0])
        vis.add_geometry(axes)

        # 시점 설정
        set_front_view(vis, pcd)

        print(f"[{index + 1}/{len(ply_files)}] 현재 파일: {os.path.basename(file_path)}")

    def next_callback(vis):
        if state["index"] < len(ply_files) - 1:
            state["index"] += 1
            load_pcd(vis, state["index"])
        else:
            print("마지막 파일입니다.")
        return True # 업데이트를 위해 True 반환

    def prev_callback(vis):
        if state["index"] > 0:
            state["index"] -= 1
            load_pcd(vis, state["index"])
        else:
            print("첫 번째 파일입니다.")
        return True

    # 시각화 윈도우 설정
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="LiDAR Viewer (<- Prev, Next ->)", width=1280, height=720)

    # 키 콜백 등록
    vis.register_key_callback(262, next_callback) # 오른쪽 화살표
    vis.register_key_callback(263, prev_callback) # 왼쪽 화살표

    # 첫 번째 파일 표시
    load_pcd(vis, 0)

    print("\n--- 조작 방법 ---")
    print("▶ 오른쪽 화살표 (→): 다음 파일")
    print("◀ 왼쪽 화살표 (←): 이전 파일")
    print("■ Q 또는 ESC: 종료")
    print("※ RGB 축 안내: 빨강(X), 초록(Y), 파랑(Z)")

    vis.run()
    vis.destroy_window()

# 실행
target_path = "/home/a/deepinsight/data/cali_test/2026-04-07-095200/lidar"
visualize_lidar_one_by_one(target_path)