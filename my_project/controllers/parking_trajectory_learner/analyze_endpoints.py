"""
分析现有CSV文件的终点位置，确定合理的停车目标
"""
import pandas as pd
import numpy as np
import glob
import os
import math

def analyze_endpoints():
    """分析所有CSV文件的终点位置"""
    
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    csv_files = glob.glob(os.path.join(csv_folder, "car_path_*.csv"))
    csv_files.sort()
    
    print("🎯 分析现有轨迹的终点位置")
    print("=" * 60)
    
    endpoints = []
    startpoints = []
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, encoding='utf-8-sig')
            filename = os.path.basename(csv_file)
            
            # 起点和终点
            start_x, start_y, start_yaw = df.iloc[0]['x'], df.iloc[0]['y'], df.iloc[0]['yaw']
            end_x, end_y, end_yaw = df.iloc[-1]['x'], df.iloc[-1]['y'], df.iloc[-1]['yaw']
            
            startpoints.append((start_x, start_y, start_yaw))
            endpoints.append((end_x, end_y, end_yaw))
            
            # 计算轨迹总长度
            total_distance = 0
            for i in range(1, len(df)):
                dx = df.iloc[i]['x'] - df.iloc[i-1]['x']
                dy = df.iloc[i]['y'] - df.iloc[i-1]['y']
                total_distance += math.sqrt(dx*dx + dy*dy)
            
            print(f"{filename}:")
            print(f"  起点: ({start_x:.2f}, {start_y:.2f}, {start_yaw:.2f})")
            print(f"  终点: ({end_x:.2f}, {end_y:.2f}, {end_yaw:.2f})")
            print(f"  距离: {total_distance:.2f}m, 点数: {len(df)}")
            
            # 分析最后几个点的运动状态
            last_keys = df['key'].tail(10).values
            print(f"  终点前操作: {list(last_keys)}")
            print()
            
        except Exception as e:
            print(f"分析 {csv_file} 时出错: {e}")
    
    return startpoints, endpoints

def cluster_points(points, max_distance=2.0):
    """将相近的点聚类"""
    
    clusters = []
    used = [False] * len(points)
    
    for i, point in enumerate(points):
        if used[i]:
            continue
        
        cluster = [point]
        used[i] = True
        
        for j, other_point in enumerate(points):
            if used[j]:
                continue
            
            distance = math.sqrt((point[0] - other_point[0])**2 + (point[1] - other_point[1])**2)
            if distance <= max_distance:
                cluster.append(other_point)
                used[j] = True
        
        clusters.append(cluster)
    
    return clusters

def analyze_parking_zones(startpoints, endpoints):
    """分析停车区域"""
    
    print("🅿️ 停车区域分析")
    print("=" * 60)
    
    # 分析起点聚类
    start_clusters = cluster_points(startpoints, max_distance=1.5)
    print(f"发现 {len(start_clusters)} 个起点区域:")
    for i, cluster in enumerate(start_clusters):
        center_x = sum(p[0] for p in cluster) / len(cluster)
        center_y = sum(p[1] for p in cluster) / len(cluster)
        center_yaw = sum(p[2] for p in cluster) / len(cluster)
        print(f"  起点区域{i+1}: 中心({center_x:.2f}, {center_y:.2f}, {center_yaw:.2f}) - {len(cluster)}条轨迹")
    
    # 分析终点聚类
    end_clusters = cluster_points(endpoints, max_distance=2.0)
    print(f"\n发现 {len(end_clusters)} 个停车区域:")
    
    recommended_targets = []
    for i, cluster in enumerate(end_clusters):
        center_x = sum(p[0] for p in cluster) / len(cluster)
        center_y = sum(p[1] for p in cluster) / len(cluster)
        center_yaw = sum(p[2] for p in cluster) / len(cluster)
        
        # 计算区域范围
        x_coords = [p[0] for p in cluster]
        y_coords = [p[1] for p in cluster]
        x_range = max(x_coords) - min(x_coords)
        y_range = max(y_coords) - min(y_coords)
        
        print(f"  停车区域{i+1}: 中心({center_x:.2f}, {center_y:.2f}, {center_yaw:.2f})")
        print(f"    包含 {len(cluster)} 条轨迹")
        print(f"    范围: X±{x_range/2:.1f}m, Y±{y_range/2:.1f}m")
        
        recommended_targets.append((center_x, center_y, center_yaw))
    
    return recommended_targets

def find_optimal_targets():
    """找出最佳的训练目标点"""
    
    startpoints, endpoints = analyze_endpoints()
    recommended_targets = analyze_parking_zones(startpoints, endpoints)
    
    print("🎯 推荐的训练目标")
    print("=" * 60)
    
    # 选择最有代表性的起点
    start_x = sum(p[0] for p in startpoints) / len(startpoints)
    start_y = sum(p[1] for p in startpoints) / len(startpoints)
    start_yaw = sum(p[2] for p in startpoints) / len(startpoints)
    
    print(f"推荐起点: ({start_x:.2f}, {start_y:.2f}, {start_yaw:.2f})")
    print(f"(基于 {len(startpoints)} 条轨迹的平均起点)")
    
    print(f"\n推荐目标停车位:")
    for i, (tx, ty, tyaw) in enumerate(recommended_targets):
        # 计算从平均起点到目标的距离
        distance = math.sqrt((tx - start_x)**2 + (ty - start_y)**2)
        print(f"  目标{i+1}: ({tx:.2f}, {ty:.2f}, {tyaw:.2f}) - 距离: {distance:.1f}m")
    
    return (start_x, start_y, start_yaw), recommended_targets

def generate_test_with_realistic_targets():
    """使用真实目标位置测试轨迹生成"""
    
    print("\n🚗 使用真实目标位置测试")
    print("=" * 60)
    
    optimal_start, targets = find_optimal_targets()
    
    # 保存推荐配置到文件
    config_content = f"""# 基于现有轨迹数据分析的推荐配置
# 生成时间: {pd.Timestamp.now()}

# 推荐起点 (基于{len(glob.glob(r'e:\\my_project V4(1)\\my_project\\car_path\\car_path_*.csv'))}条轨迹分析)
RECOMMENDED_START_POINT = {optimal_start}

# 推荐目标停车位 (基于轨迹终点聚类分析)
RECOMMENDED_TARGETS = {targets}

# 使用示例:
# learner = ParkingTrajectoryLearner(RECOMMENDED_START_POINT)
# for i, target in enumerate(RECOMMENDED_TARGETS):
#     trajectory = learner.generate_optimal_trajectory(target)
"""
    
    with open("recommended_config.py", "w", encoding="utf-8") as f:
        f.write(config_content)
    
    print("✅ 配置已保存到 recommended_config.py")
    
    # 生成测试脚本
    test_script = f"""
# 使用真实目标的测试脚本
import sys
import os
sys.path.append(os.path.dirname(__file__))

from parking_trajectory_learner import ParkingTrajectoryLearner
from recommended_config import RECOMMENDED_START_POINT, RECOMMENDED_TARGETS

def test_with_realistic_targets():
    print("🎯 使用基于真实数据分析的目标进行测试")
    
    # 使用推荐的起点
    learner = ParkingTrajectoryLearner(RECOMMENDED_START_POINT)
    
    # 训练模型
    csv_folder = r"e:\\my_project V4(1)\\my_project\\car_path"
    learner.train_model(csv_folder)
    
    # 测试每个推荐目标
    for i, target in enumerate(RECOMMENDED_TARGETS):
        print(f"\\n测试目标 {{i+1}}: {{target}}")
        trajectory = learner.generate_optimal_trajectory(target, max_steps=200)
        
        if trajectory and len(trajectory) > 5:
            output_file = f"realistic_trajectory_{{i+1}}.csv"
            learner.save_trajectory_to_csv(trajectory, output_file)
            print(f"✅ 生成成功: {{len(trajectory)}} 个点, 保存到 {{output_file}}")
        else:
            print("❌ 生成失败")

if __name__ == "__main__":
    test_with_realistic_targets()
"""
    
    with open("test_realistic_targets.py", "w", encoding="utf-8") as f:
        f.write(test_script)
    
    print("✅ 测试脚本已保存到 test_realistic_targets.py")
    print("\n💡 运行 'python test_realistic_targets.py' 来测试真实目标")

if __name__ == "__main__":
    find_optimal_targets()
    generate_test_with_realistic_targets()
