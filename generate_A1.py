"""
生成新的停车轨迹 A1.csv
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

# 直接包含完整的ParkingTrajectoryLearner类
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
        print(f"加载 {len(csv_files)} 个训练文件")
        
        all_trajectories = []
        for csv_file in csv_files:
            try:
                trajectory_data = self.process_single_trajectory(csv_file)
                if trajectory_data:
                    all_trajectories.append(trajectory_data)
            except Exception as e:
                print(f"处理 {os.path.basename(csv_file)} 时出错: {e}")
        
        return self.prepare_training_data(all_trajectories)
    
    def process_single_trajectory(self, csv_file):
        try:
            df = pd.read_csv(csv_file, encoding='utf-8-sig')
            if len(df) < 5:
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
            
            return {
                'x_positions': df['x'].values,
                'y_positions': df['y'].values,
                'yaw_angles': df['yaw'].values,
                'velocities': df['velocity'].values,
                'steering_angles': df['steering_angle'].values
            }
        except Exception:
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
                
                if all(math.isfinite(f) for f in features):
                    X.append(features)
                    y.append([next_velocity, next_steering])
        
        return np.array(X), np.array(y)
    
    def train_model(self, csv_folder_path):
        X, y = self.load_csv_trajectories(csv_folder_path)
        
        if len(X) == 0:
            raise ValueError("没有有效训练数据")
        
        print(f"训练数据形状: X={X.shape}, y={y.shape}")
        
        X_scaled = self.scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        self.model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
        self.model.fit(X_train, y_train)
        
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        print(f"模型性能: 训练={train_score:.4f}, 测试={test_score:.4f}")
    
    def generate_optimal_trajectory(self, target_parking_spot, max_steps=250):
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        trajectory = []
        current_state = list(self.start_point)
        current_velocity = 0.0
        dt = 0.032
        
        print(f"生成轨迹: {current_state[:2]} -> {target_parking_spot[:2]}")
        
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
                steering_angular_velocity = max(-1.5, min(1.5, predicted_action[1]))
            except Exception:
                break
            
            # 记录轨迹点
            trajectory.append({
                'x': current_state[0],
                'y': current_state[1], 
                'yaw': current_state[2],
                'velocity': velocity,
                'steering_angular_velocity': steering_angular_velocity
            })
            
            # 检查到达目标
            if distance_to_target < 1.0 and abs(target_rel_angle) < 0.4:
                print(f"✅ 到达目标 (步骤 {step+1})")
                break
            
            # 更新状态
            current_state[0] += velocity * math.cos(current_state[2]) * dt
            current_state[1] += velocity * math.sin(current_state[2]) * dt
            current_state[2] += steering_angular_velocity * dt
            
            # 角度归一化
            while current_state[2] > math.pi:
                current_state[2] -= 2 * math.pi
            while current_state[2] < -math.pi:
                current_state[2] += 2 * math.pi
            
            current_velocity = velocity
            
            # 发散检测
            if (abs(current_state[0]) > 100.0 or abs(current_state[1]) > 100.0):
                print(f"❌ 轨迹发散 (步骤 {step+1})")
                break
        
        print(f"轨迹生成完成: {len(trajectory)} 个点")
        return trajectory
    
    def _determine_key(self, velocity, steering_rate):
        """根据速度和转向确定控制键"""
        if abs(velocity) < 0.05:
            return 'NONE'
        elif velocity > 0.05:
            if abs(steering_rate) < 0.15:
                return 'UP'
            elif steering_rate > 0.15:
                return 'RIGHT'
            else:
                return 'LEFT'
        else:
            return 'DOWN'
    
    def save_trajectory_to_csv(self, trajectory, filename):
        """保存轨迹为CSV格式"""
        with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['x', 'y', 'z', 'yaw', 'key'])
            
            for point in trajectory:
                velocity = point['velocity']
                steering_rate = point.get('steering_angular_velocity', 0.0)
                key = self._determine_key(velocity, steering_rate)
                
                writer.writerow([
                    f"{point['x']:.6f}",
                    f"{point['y']:.6f}",
                    0.15,  # 固定Z高度
                    f"{point['yaw']:.6f}",
                    key
                ])
        
        print(f"✅ 轨迹已保存到: {filename}")

def generate_A1_trajectory():
    """生成新的A1轨迹"""
    
    print("🚗 生成新的停车轨迹 A1")
    print("=" * 50)
    
    # 使用分析得出的起点
    start_point = (-13.047200000000002, -7.45975, 0.0)
    
    # 设定一个新的目标位置（稍微偏移原目标，创造变化）
    original_target = (14.996771228982677, 7.277795516618267, 1.4024783557594656)
    # 创建一个稍微不同的目标位置
    new_target = (original_target[0] - 1.0, original_target[1] + 0.5, original_target[2] - 0.2)
    
    print(f"起点: {start_point}")
    print(f"目标: {new_target}")
    
    # 创建学习器
    learner = ParkingTrajectoryLearner(start_point)
    
    try:
        # 训练模型
        csv_folder = r"e:\my_project V4(1)\my_project\car_path"
        print("🚀 开始训练模型...")
        learner.train_model(csv_folder)
        print("✅ 模型训练完成")
        
        # 生成轨迹
        print(f"🎯 生成轨迹到目标...")
        trajectory = learner.generate_optimal_trajectory(new_target, max_steps=300)
        
        if trajectory and len(trajectory) > 20:
            # 保存为A1.csv
            output_file = "A1.csv"
            learner.save_trajectory_to_csv(trajectory, output_file)
            
            # 显示轨迹统计
            final_point = trajectory[-1]
            final_distance = math.sqrt((new_target[0] - final_point['x'])**2 + 
                                     (new_target[1] - final_point['y'])**2)
            
            print(f"\n📊 A1轨迹统计:")
            print(f"   轨迹点数: {len(trajectory)}")
            print(f"   起始位置: ({trajectory[0]['x']:.2f}, {trajectory[0]['y']:.2f})")
            print(f"   结束位置: ({final_point['x']:.2f}, {final_point['y']:.2f})")
            print(f"   目标偏差: {final_distance:.2f}m")
            print(f"   文件保存: {output_file}")
            
            # 分析key分布
            with open(output_file, 'r', encoding='utf-8-sig') as f:
                df = pd.read_csv(f)
                key_counts = df['key'].value_counts()
                print(f"   控制键分布: {dict(key_counts)}")
            
            print(f"\n🎉 A1轨迹生成成功！")
            print(f"💡 可以在Webots中使用 pp_controller 或 auto_follow_csv 来测试这条轨迹")
            
        else:
            print("❌ A1轨迹生成失败")
            
    except Exception as e:
        print(f"❌ 生成A1轨迹时出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    generate_A1_trajectory()
