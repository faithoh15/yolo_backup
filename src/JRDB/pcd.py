# pcd 파일 위치 이름 변경

import os
import shutil

# --- 설정 구간 ---
# JRDB 데이터셋 원본 pointclouds 폴더 경로 (자신의 환경에 맞게 수정하세요)
SOURCE_BASE_DIR = '/home/a/data/JRDB/train_dataset_with_activity/pointclouds'

# 이름이 변경된 PCD 파일들이 모일 새로운 폴더 경로
TARGET_LOWER_DIR = 'dataset/pointclouds/lower_velodyne'
TARGET_UPPER_DIR = 'dataset/pointclouds/upper_velodyne'

# 추출하고 싶은 씬(Scene) 이름 리스트
# (원하는 씬의 이름을 리스트에 추가하거나 빼시면 됩니다)
TARGET_SCENES = [
    'forbes-cafe-2019-01-22_0',
    'gates-basement-elevators-2019-01-17_1',
    'huang-basement-2019-01-25_0',
    'packard-poster-session-2019-03-20_2',
    'svl-meeting-gates-2-2019-04-08_1'
    # 필요한 씬 이름들을 여기에 계속 추가하세요!
]
# -----------------

def flatten_and_rename_pcd(lidar_type, target_dir):
    """지정된 씬 폴더들에서 pcd 파일을 읽어 '씬이름_프레임.pcd' 형태로 한 폴더에 복사합니다."""
    # 결과가 저장될 대상 폴더 생성
    os.makedirs(target_dir, exist_ok=True)
    
    # 원본 upper 또는 lower 벨로다인 폴더 경로
    source_lidar_dir = os.path.join(SOURCE_BASE_DIR, lidar_type)
    
    for scene in TARGET_SCENES:
        scene_dir = os.path.join(source_lidar_dir, scene)
        
        # 씬 폴더가 실제로 존재하는지 확인
        if not os.path.exists(scene_dir):
            print(f"⚠️ 경고: '{scene_dir}' 경로를 찾을 수 없습니다. 건너뜁니다.")
            continue
            
        # 해당 씬 폴더 안의 모든 .pcd 파일 목록 가져오기
        pcd_files = [f for f in os.listdir(scene_dir) if f.endswith('.pcd')]
        
        print(f"[{lidar_type}] '{scene}' 씬에서 {len(pcd_files)}개의 파일을 처리 중...")
        
        for pcd_file in pcd_files:
            # 원본 파일 경로 (예: .../bytes-cafe-2019-02-07_0/000000.pcd)
            src_path = os.path.join(scene_dir, pcd_file)
            
            # 새 파일명 생성: 씬이름_기존파일명 (예: bytes-cafe-2019-02-07_0_000000.pcd)
            new_filename = f"{scene}_{pcd_file}"
            dst_path = os.path.join(target_dir, new_filename)
            
            # 파일 복사 (원본은 그대로 유지됨)
            shutil.copy2(src_path, dst_path)

if __name__ == '__main__':
    print("🚀 작업을 시작합니다...\n")
    
    print("--- 1. Lower Velodyne 데이터 처리 ---")
    flatten_and_rename_pcd('lower_velodyne', TARGET_LOWER_DIR)
    
    print("\n--- 2. Upper Velodyne 데이터 처리 ---")
    flatten_and_rename_pcd('upper_velodyne', TARGET_UPPER_DIR)
    
    print("\n✅ 모든 파일 복사 및 이름 변경이 완료되었습니다!")