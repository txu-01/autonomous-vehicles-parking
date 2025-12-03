"""
重新分析16个CSV文件的终点位置和路线模式
"""
import pandas as pd
import numpy as np
import glob
import os
import math
import sys

def analyze_all_trajectories():
    """分析所有16个CSV文件"""
    
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    csv_files = glob.glob(os.path.join(csv_folder, "car_path_*.csv"))
    csv_files.sort()
    
    print("🔍 重新分析16个CSV文件的终点位置和路线模式")
    print("=" * 70)
    print(f"发现 {len(csv_files)} 个CSV文件")
    
    all_data = {
        'filenames': [],
        'start_points': [],
        'end_points': [],
        'trajectory_lengths': [],
        'total_distances': [],
        'key_distributions': [],
        'speed_profiles': []
    }
    
    for i, csv_file in enumerate(csv_files):
        try:
            df = pd.read_csv(csv_file, encoding='utf-8-sig')
            filename = os.path.basename(csv_file)
            
            # 基本信息
            start_point = (df.iloc[0]['x'], df.iloc[0]['y'], df.iloc[0]['yaw'])
            end_point = (df.iloc[-1]['x'], df.iloc[-1]['y'], df.iloc[-1]['yaw'])
            
            # 计算轨迹总距离
            total_distance = 0
            speeds = []
            for j in range(1, len(df)):
                dx = df.iloc[j]['x'] - df.iloc[j-1]['x']
                dy = df.iloc[j]['y'] - df.iloc[j-1]['y']
                dist = math.sqrt(dx*dx + dy*dy)
                total_distance += dist
                speed = dist / 0.032  # 假设32ms采样
                speeds.append(speed)
            
            # Key分布
            key_dist = df['key'].value_counts().to_dict()
            
            # 存储数据
            all_data['filenames'].append(filename)
            all_data['start_points'].append(start_point)
            all_data['end_points'].append(end_point)
            all_data['trajectory_lengths'].append(len(df))
            all_data['total_distances'].append(total_distance)
            all_data['key_distributions'].append(key_dist)
            all_data['speed_profiles'].append(speeds)
            
            print(f"{i+1:2d}. {filename}:")
            print(f"    起点: ({start_point[0]:7.2f}, {start_point[1]:7.2f}, {start_point[2]:6.2f})")
            print(f"    终点: ({end_point[0]:7.2f}, {end_point[1]:7.2f}, {end_point[2]:6.2f})")
            print(f"    长度: {len(df):3d}点, 距离: {total_distance:6.2f}m")
            print(f"    Keys: {dict(sorted(key_dist.items()))}")
            
        except Exception as e:
            print(f"❌ 分析 {csv_file} 时出错: {e}")
    
    return all_data

def find_parking_zones(all_data):
    """聚类分析找出停车区域"""
    
    print(f"\n🅿️ 停车区域聚类分析")
    print("=" * 70)
    
    end_points = all_data['end_points']
    
    # 简单聚类 - 基于距离
    clusters = []
    used = [False] * len(end_points)
    cluster_threshold = 3.0  # 3米内认为是同一停车区域
    
    for i, point in enumerate(end_points):
        if used[i]:
            continue
        
        cluster = [point]
        cluster_files = [all_data['filenames'][i]]
        used[i] = True
        
        for j, other_point in enumerate(end_points):
            if used[j]:
                continue
            
            distance = math.sqrt((point[0] - other_point[0])**2 + (point[1] - other_point[1])**2)
            if distance <= cluster_threshold:
                cluster.append(other_point)
                cluster_files.append(all_data['filenames'][j])
                used[j] = True
        
        clusters.append((cluster, cluster_files))
    
    # 分析每个停车区域
    recommended_targets = []
    print(f"发现 {len(clusters)} 个停车区域:")
    
    for i, (cluster, files) in enumerate(clusters):
        center_x = sum(p[0] for p in cluster) / len(cluster)
        center_y = sum(p[1] for p in cluster) / len(cluster)
        center_yaw = sum(p[2] for p in cluster) / len(cluster)
        
        # 计算区域范围
        x_coords = [p[0] for p in cluster]
        y_coords = [p[1] for p in cluster]
        x_range = max(x_coords) - min(x_coords)
        y_range = max(y_coords) - min(y_coords)
        
        print(f"\n停车区域 {i+1}:")
        print(f"  中心位置: ({center_x:7.2f}, {center_y:7.2f}, {center_yaw:6.2f})")
        print(f"  包含轨迹: {len(cluster)} 条")
        print(f"  空间范围: X±{x_range/2:.1f}m, Y±{y_range/2:.1f}m")
        print(f"  轨迹文件: {', '.join(files)}")
        
        recommended_targets.append((center_x, center_y, center_yaw))
    
    return recommended_targets

def analyze_start_positions(all_data):
    """分析起点位置"""
    
    start_points = all_data['start_points']
    
    # 计算平均起点
    avg_start_x = sum(p[0] for p in start_points) / len(start_points)
    avg_start_y = sum(p[1] for p in start_points) / len(start_points)
    avg_start_yaw = sum(p[2] for p in start_points) / len(start_points)
    
    print(f"\n🚀 起点位置分析")
    print("=" * 70)
    print(f"平均起点: ({avg_start_x:7.2f}, {avg_start_y:7.2f}, {avg_start_yaw:6.2f})")
    
    # 计算起点分布范围
    x_coords = [p[0] for p in start_points]
    y_coords = [p[1] for p in start_points]
    x_range = max(x_coords) - min(x_coords)
    y_range = max(y_coords) - min(y_coords)
    
    print(f"起点分布范围: X±{x_range/2:.1f}m, Y±{y_range/2:.1f}m")
    
    return (avg_start_x, avg_start_y, avg_start_yaw)

def generate_updated_config(optimal_start, recommended_targets, all_data):
    """生成更新的配置"""
    
    print(f"\n📝 生成更新配置")
    print("=" * 70)
    
    # 统计数据
    total_trajectories = len(all_data['filenames'])
    total_points = sum(all_data['trajectory_lengths'])
    avg_distance = sum(all_data['total_distances']) / len(all_data['total_distances'])
    
    config_content = f'''# 基于{total_trajectories}个轨迹文件的最新分析配置
# 生成时间: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}
# 总轨迹点数: {total_points}
# 平均轨迹距离: {avg_distance:.2f}m

# 推荐起点 (基于{total_trajectories}条轨迹的平均位置)
RECOMMENDED_START_POINT = {optimal_start}

# 推荐目标停车位 (基于终点聚类分析)
RECOMMENDED_TARGETS = {recommended_targets}

# 数据统计信息
TRAJECTORY_STATS = {{
    'total_files': {total_trajectories},
    'total_points': {total_points},
    'average_points_per_trajectory': {total_points // total_trajectories},
    'average_distance': {avg_distance:.2f},
    'parking_zones': {len(recommended_targets)}
}}
'''
    
    with open(r"e:\my_project V4(1)\recommended_config.py", "w", encoding="utf-8") as f:
        f.write(config_content)
    
    print(f"✅ 配置已更新到: recommended_config.py")
    return config_content

def create_complete_test_script(optimal_start, recommended_targets):
    """创建完整的测试脚本"""
    
    test_content = f'''"""
基于最新16个CSV文件分析的完整测试脚本
"""
import sys
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import glob
import math
import csv
import datetime

# 直接在脚本中包含ParkingTrajectoryLearner类
class ParkingTrajectoryLearner:
    def __init__(self, start_point):
        self.start_point = start_point
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = [
            'rel_x', 'rel_y', 'current_yaw', 'current_velocity',
            'distance_to_target', 'angle_to_target', 'target_rel_angle'
        ]
        
    def angle_diff(self, a1, a2):
        diff = a2 - a1
        while diff > math.pi:
            diff -= 2 * math.pi
        while diff < -math.pi:
            diff += 2 * math.pi
        return diff
    
    def load_csv_trajectories(self, csv_folder_path):
        csv_files = glob.glob(os.path.join(csv_folder_path, "car_path_*.csv"))
        csv_files.sort()
        print(f"找到 {{len(csv_files)}} 个CSV文件")
        
        all_trajectories = []
        successful_files = 0
        
        for csv_file in csv_files:
            try:
                trajectory_data = self.process_single_trajectory(csv_file)
                if trajectory_data:
                    all_trajectories.append(trajectory_data)
                    successful_files += 1
                    print(f"✅ 处理: {{os.path.basename(csv_file)}} ({{len(trajectory_data['x_positions'])}}点)")
            except Exception as e:
                print(f"❌ 错误: {{os.path.basename(csv_file)}}: {{e}}")
        
        print(f"成功处理: {{successful_files}}/{{len(csv_files)}} 个文件")
        return self.prepare_training_data(all_trajectories)
    
    def process_single_trajectory(self, csv_file):
        try:
            df = pd.read_csv(csv_file, encoding='utf-8-sig')
            required_columns = ['x', 'y', 'z', 'yaw', 'key']
            if not all(col in df.columns for col in required_columns):
                return None
            
            # 计算速度
            df['velocity'] = 0.0
            for i in range(1, len(df)):
                dx = df.iloc[i]['x'] - df.iloc[i-1]['x']
                dy = df.iloc[i]['y'] - df.iloc[i-1]['y']
                dt = 0.032
                df.loc[i, 'velocity'] = math.sqrt(dx*dx + dy*dy) / dt
            
            # 计算转向角变化
            df['steering_angle'] = 0.0
            for i in range(1, len(df)):
                dyaw = self.angle_diff(df.iloc[i-1]['yaw'], df.iloc[i]['yaw'])
                df.loc[i, 'steering_angle'] = dyaw / 0.032
            
            if len(df) < 5:
                return None
            
            return {{
                'x_positions': df['x'].values,
                'y_positions': df['y'].values,
                'yaw_angles': df['yaw'].values,
                'velocities': df['velocity'].values,
                'steering_angles': df['steering_angle'].values,
                'keys': df['key'].values
            }}
        except Exception as e:
            return None
    
    def prepare_training_data(self, trajectories):
        X, y = [], []
        for traj in trajectories:
            if len(traj['x_positions']) < 5:
                continue
            
            target_x = traj['x_positions'][-1]
            target_y = traj['y_positions'][-1]
            target_yaw = traj['yaw_angles'][-1]
            
            for i in range(len(traj['x_positions']) - 3):
                current_x = traj['x_positions'][i]
                current_y = traj['y_positions'][i]
                current_yaw = traj['yaw_angles'][i]
                current_velocity = traj['velocities'][i]
                
                rel_x = current_x - self.start_point[0]
                rel_y = current_y - self.start_point[1]
                distance_to_target = math.sqrt((target_x - current_x)**2 + (target_y - current_y)**2)
                
                if distance_to_target > 50.0:
                    continue
                
                angle_to_target = math.atan2(target_y - current_y, target_x - current_x)
                target_rel_angle = self.angle_diff(current_yaw, target_yaw)
                
                features = [rel_x, rel_y, current_yaw, current_velocity,
                           distance_to_target, angle_to_target, target_rel_angle]
                
                next_velocity = traj['velocities'][i + 1]
                next_steering = traj['steering_angles'][i + 1]
                
                next_velocity = max(-3.0, min(3.0, next_velocity))
                next_steering = max(-2.0, min(2.0, next_steering))
                
                if (abs(next_velocity) < 10.0 and abs(next_steering) < 10.0 and 
                    all(math.isfinite(f) for f in features)):
                    X.append(features)
                    y.append([next_velocity, next_steering])
        
        return np.array(X), np.array(y)
    
    def train_model(self, csv_folder_path):
        X, y = self.load_csv_trajectories(csv_folder_path)
        
        if len(X) == 0:
            raise ValueError("没有有效训练数据")
        
        print(f"训练数据: X={{X.shape}}, y={{y.shape}}")
        
        X_scaled = self.scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        self.model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
        self.model.fit(X_train, y_train)
        
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        print(f"训练得分: {{train_score:.4f}}, 测试得分: {{test_score:.4f}}")
    
    def generate_optimal_trajectory(self, target_parking_spot, max_steps=200):
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        trajectory = []
        current_state = list(self.start_point)
        current_velocity = 0.0
        dt = 0.032
        
        print(f"生成轨迹: 起点{{current_state}} -> 目标{{target_parking_spot}}")
        
        for step in range(max_steps):
            rel_x = current_state[0] - self.start_point[0]
            rel_y = current_state[1] - self.start_point[1]
            distance_to_target = math.sqrt((target_parking_spot[0] - current_state[0])**2 + 
                                         (target_parking_spot[1] - current_state[1])**2)
            angle_to_target = math.atan2(target_parking_spot[1] - current_state[1], 
                                       target_parking_spot[0] - current_state[0])
            target_rel_angle = self.angle_diff(current_state[2], target_parking_spot[2])
            
            features = [rel_x, rel_y, current_state[2], current_velocity,
                       distance_to_target, angle_to_target, target_rel_angle]
            
            if not all(math.isfinite(f) for f in features):
                break
            
            try:
                features_scaled = self.scaler.transform([features])
                predicted_action = self.model.predict(features_scaled)[0]
                velocity = max(-2.0, min(2.0, predicted_action[0]))
                steering_angular_velocity = max(-2.0, min(2.0, predicted_action[1]))
            except Exception:
                break
            
            trajectory.append({{
                'x': current_state[0], 'y': current_state[1], 'yaw': current_state[2],
                'velocity': velocity, 'steering_angular_velocity': steering_angular_velocity,
                'step': step
            }})
            
            if distance_to_target < 0.8 and abs(target_rel_angle) < 0.3:
                print(f"✅ 到达目标 (步骤{{step+1}})")
                break
            
            current_state[0] += velocity * math.cos(current_state[2]) * dt
            current_state[1] += velocity * math.sin(current_state[2]) * dt
            current_state[2] += steering_angular_velocity * dt
            
            while current_state[2] > math.pi:
                current_state[2] -= 2 * math.pi
            while current_state[2] < -math.pi:
                current_state[2] += 2 * math.pi
            
            current_velocity = velocity
            
            if (abs(current_state[0]) > 50.0 or abs(current_state[1]) > 50.0 or 
                not all(math.isfinite(v) for v in current_state)):
                print(f"❌ 轨迹发散 (步骤{{step+1}})")
                break
        
        return trajectory
    
    def save_trajectory_to_csv(self, trajectory, filename):
        with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['x', 'y', 'z', 'yaw', 'key'])
            
            for point in trajectory:
                velocity = point['velocity']
                steering_rate = point.get('steering_angular_velocity', 0.0)
                key = self._determine_key(velocity, steering_rate)
                
                writer.writerow([
                    f"{{point['x']:.6f}}", f"{{point['y']:.6f}}", 0.15,
                    f"{{point['yaw']:.6f}}", key
                ])
    
    def _determine_key(self, velocity, steering_rate):
        if abs(velocity) < 0.05:
            return 'NONE'
        elif velocity > 0.05:
            if abs(steering_rate) < 0.1:
                return 'UP'
            elif steering_rate > 0.1:
                return 'RIGHT'
            else:
                return 'LEFT'
        else:
            return 'DOWN'

# 测试函数
def test_with_realistic_targets():
    print("🎯 基于最新16个CSV文件的轨迹生成测试")
    print("=" * 70)
    
    # 基于最新分析的配置
    RECOMMENDED_START_POINT = {optimal_start}
    RECOMMENDED_TARGETS = {recommended_targets}
    
    print(f"起点: {{RECOMMENDED_START_POINT}}")
    print(f"目标数量: {{len(RECOMMENDED_TARGETS)}}")
    
    learner = ParkingTrajectoryLearner(RECOMMENDED_START_POINT)
    
    try:
        csv_folder = r"e:\\my_project V4(1)\\my_project\\car_path"
        learner.train_model(csv_folder)
        
        successful = 0
        for i, target in enumerate(RECOMMENDED_TARGETS):
            print(f"\\n--- 目标 {{i+1}}/{{len(RECOMMENDED_TARGETS)}} ---")
            distance = ((target[0] - RECOMMENDED_START_POINT[0])**2 + 
                       (target[1] - RECOMMENDED_START_POINT[1])**2)**0.5
            print(f"目标: ({{target[0]:.2f}}, {{target[1]:.2f}}, {{target[2]:.2f}}) 距离: {{distance:.2f}}m")
            
            trajectory = learner.generate_optimal_trajectory(target, max_steps=300)
            
            if trajectory and len(trajectory) > 10:
                output_file = f"realistic_trajectory_{{i+1}}.csv"
                learner.save_trajectory_to_csv(trajectory, output_file)
                
                final_x, final_y = trajectory[-1]['x'], trajectory[-1]['y']
                final_distance = ((target[0] - final_x)**2 + (target[1] - final_y)**2)**0.5
                
                print(f"✅ 成功: {{len(trajectory)}}点, 偏差{{final_distance:.2f}}m, 文件: {{output_file}}")
                successful += 1
            else:
                print("❌ 失败")
        
        print(f"\\n🎉 完成: {{successful}}/{{len(RECOMMENDED_TARGETS)}} 个轨迹生成成功")
        
    except Exception as e:
        print(f"❌ 测试失败: {{e}}")

if __name__ == "__main__":
    test_with_realistic_targets()
'''
    
    with open(r"e:\my_project V4(1)\complete_trajectory_test.py", "w", encoding="utf-8") as f:
        f.write(test_content)
    
    print(f"✅ 完整测试脚本已保存到: complete_trajectory_test.py")

def main():
    """主函数"""
    
    # 1. 分析所有轨迹数据
    all_data = analyze_all_trajectories()
    
    # 2. 找出最佳起点
    optimal_start = analyze_start_positions(all_data)
    
    # 3. 聚类分析找出停车区域
    recommended_targets = find_parking_zones(all_data)
    
    # 4. 生成更新配置
    generate_updated_config(optimal_start, recommended_targets, all_data)
    
    # 5. 创建完整测试脚本
    create_complete_test_script(optimal_start, recommended_targets)
    
    print(f"\n🎉 分析完成!")
    print(f"推荐起点: {optimal_start}")
    print(f"发现 {len(recommended_targets)} 个停车区域")
    print(f"可以运行: python complete_trajectory_test.py")

if __name__ == "__main__":
    main()
