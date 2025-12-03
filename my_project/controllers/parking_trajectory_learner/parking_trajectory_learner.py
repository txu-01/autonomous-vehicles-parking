"""
停车轨迹学习器
基于CSV文件中的车辆轨迹数据，学习最佳停车轨迹
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import glob
import math
import datetime
import csv

class ParkingTrajectoryLearner:
    def __init__(self, start_point):
        """
        初始化停车轨迹学习器
        Args:
            start_point: 固定起点坐标 (x, y, yaw)
        """
        self.start_point = start_point
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = [
            'rel_x', 'rel_y', 'current_yaw', 'current_velocity',
            'distance_to_target', 'angle_to_target', 'target_rel_angle'
        ]
        
    def load_csv_trajectories(self, csv_folder_path):
        """
        加载所有CSV文件并提取轨迹数据
        Args:
            csv_folder_path: 包含CSV文件的文件夹路径
        Returns:
            processed_data: 处理后的训练数据
        """
        csv_files = glob.glob(os.path.join(csv_folder_path, "car_path_*.csv"))
        csv_files.sort()  # 按文件名排序
        print(f"找到 {len(csv_files)} 个CSV文件")
        
        if len(csv_files) == 0:
            raise ValueError(f"在 {csv_folder_path} 中没有找到任何 car_path_*.csv 文件")
        
        all_trajectories = []
        successful_files = 0
        
        for csv_file in csv_files:
            try:
                trajectory_data = self.process_single_trajectory(csv_file)
                if trajectory_data:
                    all_trajectories.append(trajectory_data)
                    successful_files += 1
                    print(f"✅ 成功处理: {os.path.basename(csv_file)} (轨迹点数: {len(trajectory_data['x_positions'])})")
                else:
                    print(f"⚠️  跳过文件: {os.path.basename(csv_file)} (数据不足或格式错误)")
            except Exception as e:
                print(f"❌ 处理文件 {os.path.basename(csv_file)} 时出错: {e}")
        
        print(f"\n📊 处理结果: 成功 {successful_files}/{len(csv_files)} 个文件")
        
        if len(all_trajectories) == 0:
            raise ValueError("没有成功处理任何轨迹文件，请检查文件格式")
        
        return self.prepare_training_data(all_trajectories)
    
    def process_single_trajectory(self, csv_file):
        """
        处理单个轨迹文件，提取特征
        Args:
            csv_file: CSV文件路径
        Returns:
            trajectory_features: 轨迹特征数据
        """
        try:
            # 读取CSV文件
            df = pd.read_csv(csv_file, encoding='utf-8-sig')
            
            # 检查必要的列是否存在
            required_columns = ['x', 'y', 'z', 'yaw', 'key']
            if not all(col in df.columns for col in required_columns):
                print(f"跳过文件 {csv_file}: 缺少必要列")
                return None
            
            # 计算速度（基于相邻点的位置差）
            df['velocity'] = 0.0
            for i in range(1, len(df)):
                dx = df.iloc[i]['x'] - df.iloc[i-1]['x']
                dy = df.iloc[i]['y'] - df.iloc[i-1]['y']
                dt = 0.032  # 假设32ms时间步长
                df.loc[i, 'velocity'] = math.sqrt(dx*dx + dy*dy) / dt
            
            # 计算转向角变化（基于yaw变化）
            df['steering_angle'] = 0.0
            for i in range(1, len(df)):
                dyaw = self.angle_diff(df.iloc[i-1]['yaw'], df.iloc[i]['yaw'])
                df.loc[i, 'steering_angle'] = dyaw / 0.032  # 转向角速度
            
            # 过滤掉异常数据点
            df = df[df['velocity'] < 10.0]  # 移除异常高速
            df = df[abs(df['steering_angle']) < 5.0]  # 移除异常转向角
            
            if len(df) < 5:  # 轨迹太短
                return None
            
            return {
                'x_positions': df['x'].values,
                'y_positions': df['y'].values,
                'yaw_angles': df['yaw'].values,
                'velocities': df['velocity'].values,
                'steering_angles': df['steering_angle'].values,
                'keys': df['key'].values
            }
            
        except Exception as e:
            print(f"读取文件 {csv_file} 出错: {e}")
            return None
    
    def angle_diff(self, a1, a2):
        """计算两角度之间的最小差值"""
        diff = a2 - a1
        while diff > math.pi:
            diff -= 2 * math.pi
        while diff < -math.pi:
            diff += 2 * math.pi
        return diff
    
    def prepare_training_data(self, trajectories):
        """
        准备机器学习训练数据
        Args:
            trajectories: 所有轨迹数据列表
        Returns:
            X: 输入特征
            y: 目标输出（下一步的控制动作）
        """
        X, y = [], []
        total_points = 0
        valid_points = 0
        
        print("🔄 准备训练数据...")
        
        for traj_idx, traj in enumerate(trajectories):
            traj_points = len(traj['x_positions'])
            total_points += traj_points
            
            if traj_points < 5:  # 轨迹太短，跳过
                print(f"   跳过轨迹 {traj_idx}: 点数太少 ({traj_points})")
                continue
                
            # 假设最后几个点是停车目标区域，取最后一个点作为目标
            target_x = traj['x_positions'][-1]
            target_y = traj['y_positions'][-1]
            target_yaw = traj['yaw_angles'][-1]
            
            # 为每个轨迹生成训练样本，保留最后几个点作为目标
            for i in range(len(traj['x_positions']) - 3):  # 保留最后2-3个点
                # 当前状态特征
                current_x = traj['x_positions'][i]
                current_y = traj['y_positions'][i]
                current_yaw = traj['yaw_angles'][i]
                current_velocity = traj['velocities'][i]
                
                # 相对于起点的位置
                rel_x = current_x - self.start_point[0]
                rel_y = current_y - self.start_point[1]
                
                # 到目标的距离和角度
                distance_to_target = math.sqrt((target_x - current_x)**2 + (target_y - current_y)**2)
                
                # 如果距离目标太远，可能不是有效的训练数据
                if distance_to_target > 50.0:  # 超过50米认为太远
                    continue
                
                angle_to_target = math.atan2(target_y - current_y, target_x - current_x)
                target_rel_angle = self.angle_diff(current_yaw, target_yaw)
                
                # 输入特征
                features = [
                    rel_x, rel_y, current_yaw, current_velocity,
                    distance_to_target, angle_to_target, target_rel_angle
                ]
                
                # 下一步的控制动作（目标输出）
                next_velocity = traj['velocities'][i + 1]
                next_steering = traj['steering_angles'][i + 1]
                
                # 限制输出范围，避免极端值
                next_velocity = max(-3.0, min(3.0, next_velocity))
                next_steering = max(-2.0, min(2.0, next_steering))
                
                # 过滤明显异常的数据点
                if (abs(next_velocity) > 10.0 or abs(next_steering) > 10.0 or 
                    not all(math.isfinite(f) for f in features)):
                    continue
                
                X.append(features)
                y.append([next_velocity, next_steering])
                valid_points += 1
        
        print(f"📈 数据统计:")
        print(f"   总轨迹数: {len(trajectories)}")
        print(f"   总轨迹点数: {total_points}")
        print(f"   有效训练样本: {valid_points}")
        
        if valid_points == 0:
            raise ValueError("没有生成有效的训练样本，请检查轨迹数据质量")
        
        return np.array(X), np.array(y)
    
    def train_model(self, csv_folder_path):
        """
        训练停车轨迹模型
        Args:
            csv_folder_path: CSV文件夹路径
        """
        print("正在加载和处理CSV文件...")
        X, y = self.load_csv_trajectories(csv_folder_path)
        
        if len(X) == 0:
            raise ValueError("没有有效的训练数据")
        
        print(f"训练数据形状: X={X.shape}, y={y.shape}")
        
        # 数据标准化
        X_scaled = self.scaler.fit_transform(X)
        
        # 分割训练和测试数据
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # 训练模型
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        
        print("正在训练模型...")
        self.model.fit(X_train, y_train)
        
        # 评估模型
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        print(f"训练集得分: {train_score:.4f}")
        print(f"测试集得分: {test_score:.4f}")
        
        # 特征重要性
        feature_importance = self.model.feature_importances_
        for i, (name, importance) in enumerate(zip(self.feature_names, feature_importance)):
            print(f"特征重要性 - {name}: {importance:.4f}")
    
    def generate_optimal_trajectory(self, target_parking_spot, max_steps=200):
        """
        生成从起点到目标停车位的最优轨迹
        Args:
            target_parking_spot: 目标停车位坐标 (x, y, yaw)
            max_steps: 最大步数
        Returns:
            trajectory: 生成的轨迹点列表
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用 train_model 方法")
        
        trajectory = []
        current_state = list(self.start_point)  # [x, y, yaw]
        current_velocity = 0.0
        dt = 0.032  # 时间步长
        
        print(f"🎯 开始轨迹生成:")
        print(f"   起点: ({current_state[0]:.2f}, {current_state[1]:.2f}, {current_state[2]:.2f})")
        print(f"   目标: ({target_parking_spot[0]:.2f}, {target_parking_spot[1]:.2f}, {target_parking_spot[2]:.2f})")
        
        for step in range(max_steps):
            # 构建输入特征
            rel_x = current_state[0] - self.start_point[0]
            rel_y = current_state[1] - self.start_point[1]
            distance_to_target = math.sqrt(
                (target_parking_spot[0] - current_state[0])**2 + 
                (target_parking_spot[1] - current_state[1])**2
            )
            angle_to_target = math.atan2(
                target_parking_spot[1] - current_state[1], 
                target_parking_spot[0] - current_state[0]
            )
            target_rel_angle = self.angle_diff(current_state[2], target_parking_spot[2])
            
            features = [
                rel_x, rel_y, current_state[2], current_velocity,
                distance_to_target, angle_to_target, target_rel_angle
            ]
            
            # 检查特征是否有效
            if not all(math.isfinite(f) for f in features):
                print(f"❌ 特征值无效在步骤 {step}: {features}")
                break
            
            # 标准化特征
            try:
                features_scaled = self.scaler.transform([features])
            except Exception as e:
                print(f"❌ 特征标准化失败在步骤 {step}: {e}")
                break
            
            # 预测下一步动作
            predicted_action = self.model.predict(features_scaled)[0]
            velocity = predicted_action[0]
            steering_angular_velocity = predicted_action[1]
            
            # 限制预测值范围，防止极端值
            velocity = max(-2.0, min(2.0, velocity))
            steering_angular_velocity = max(-2.0, min(2.0, steering_angular_velocity))
            
            # 调试信息 - 每10步输出一次
            if step % 20 == 0 or step < 5:
                print(f"   步骤 {step}: dist={distance_to_target:.2f}, v={velocity:.3f}, steer={steering_angular_velocity:.3f}")
            
            # 记录轨迹点（在更新状态之前）
            trajectory.append({
                'x': current_state[0],
                'y': current_state[1],
                'yaw': current_state[2],
                'velocity': velocity,
                'steering_angular_velocity': steering_angular_velocity,
                'step': step
            })
            
            # 检查是否到达目标
            if distance_to_target < 0.8 and abs(target_rel_angle) < 0.3:  # 放宽到达阈值
                print(f"✅ 在第 {step+1} 步到达目标停车位")
                break
            
            # 更新车辆状态（简化的运动学模型）
            current_state[0] += velocity * math.cos(current_state[2]) * dt
            current_state[1] += velocity * math.sin(current_state[2]) * dt
            current_state[2] += steering_angular_velocity * dt
            
            # 归一化角度到 [-π, π]
            while current_state[2] > math.pi:
                current_state[2] -= 2 * math.pi
            while current_state[2] < -math.pi:
                current_state[2] += 2 * math.pi
            
            current_velocity = velocity
            
            # 检查位置是否合理（放宽发散检测）
            if (abs(current_state[0]) > 50.0 or abs(current_state[1]) > 50.0 or 
                not all(math.isfinite(v) for v in current_state)):
                print(f"❌ 轨迹发散，在第 {step+1} 步停止")
                print(f"   当前位置: ({current_state[0]:.2f}, {current_state[1]:.2f}, {current_state[2]:.2f})")
                break
        
        print(f"🏁 轨迹生成完成，共 {len(trajectory)} 个点")
        return trajectory
    
    def save_trajectory_to_csv(self, trajectory, filename):
        """
        将生成的轨迹保存为CSV文件，根据运动状态生成合适的key值
        Args:
            trajectory: 轨迹数据
            filename: 输出文件名
        """
        with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['x', 'y', 'z', 'yaw', 'key'])
            
            for i, point in enumerate(trajectory):
                # 根据速度和转向角速度确定key值
                velocity = point['velocity']
                steering_rate = point.get('steering_angular_velocity', 0.0)
                
                # 确定key值
                key = self._determine_key(velocity, steering_rate)
                
                writer.writerow([
                    f"{point['x']:.6f}",
                    f"{point['y']:.6f}",
                    0.15,  # 固定Z高度
                    f"{point['yaw']:.6f}",
                    key
                ])
        
        print(f"轨迹已保存到: {filename}")
    
    def _determine_key(self, velocity, steering_rate):
        """
        根据速度和转向角速度确定控制键，模拟真实驾驶行为
        Args:
            velocity: 车辆速度 (m/s)
            steering_rate: 转向角变化率 (rad/s)
        Returns:
            key: 控制键字符串
        """
        # 阈值设定
        VELOCITY_THRESHOLD = 0.05  # 速度阈值，低于此值认为静止
        SLOW_THRESHOLD = 0.3       # 低速阈值
        STEERING_THRESHOLD = 0.1   # 轻微转向阈值
        STRONG_STEERING_THRESHOLD = 0.3  # 强转向阈值
        
        # 静止状态
        if abs(velocity) < VELOCITY_THRESHOLD:
            return 'NONE'
        
        # 判断运动方向和转向
        if velocity > VELOCITY_THRESHOLD:  # 前进
            if abs(steering_rate) < STEERING_THRESHOLD:
                return 'UP'  # 直线前进
            elif steering_rate > STEERING_THRESHOLD:
                if steering_rate > STRONG_STEERING_THRESHOLD:
                    return 'RIGHT'  # 右转
                else:
                    return 'UP' if velocity > SLOW_THRESHOLD else 'RIGHT'  # 轻微右转
            elif steering_rate < -STEERING_THRESHOLD:
                if steering_rate < -STRONG_STEERING_THRESHOLD:
                    return 'LEFT'  # 左转
                else:
                    return 'UP' if velocity > SLOW_THRESHOLD else 'LEFT'  # 轻微左转
        
        elif velocity < -VELOCITY_THRESHOLD:  # 后退
            return 'DOWN'  # 所有后退动作都用DOWN
        
        return 'NONE'  # 默认情况


def main():
    """主函数 - 训练模型并生成停车轨迹"""
    # 设定固定起点（基于您的CSV数据，从car_path_0.csv第一行得出）
    start_point = (-13.0472, -7.45975, 0.0)  # (x, y, yaw) 使用实际数据的起点
    
    # 创建学习器
    learner = ParkingTrajectoryLearner(start_point)
    
    # CSV文件夹路径 - 使用您现有的16个文件
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    
    try:
        # 检查文件夹是否存在
        if not os.path.exists(csv_folder):
            print(f"❌ CSV文件夹不存在: {csv_folder}")
            print("请确认路径是否正确")
            return
        
        # 训练模型
        print("🚀 开始训练停车轨迹学习模型...")
        print(f"📁 使用文件夹: {csv_folder}")
        learner.train_model(csv_folder)
        print("✅ 模型训练完成！")
        
        # 基于您的CSV数据范围，设定几个合理的目标停车位进行测试
        # 从分析您的数据，X范围大约是-13到3，Y范围大约是-7到10
        test_targets = [
            (2.85, 6.5, 1.57),      # 目标位置1 - 右上方
            (0.0, 8.0, 3.14),       # 目标位置2 - 上方
            (-5.0, 5.0, 0.0),       # 目标位置3 - 左上方
        ]
        
        # 生成时间戳用于文件名
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print(f"\n🎯 生成轨迹测试 (基于现有 {len(glob.glob(os.path.join(csv_folder, 'car_path_*.csv')))} 个CSV文件):")
        
        for i, target_spot in enumerate(test_targets):
            print(f"\n--- 轨迹 {i+1}/3 ---")
            print(f"从起点 {start_point[:2]} 到目标 {target_spot}")
            
            try:
                optimal_trajectory = learner.generate_optimal_trajectory(target_spot, max_steps=150)
                
                if optimal_trajectory:
                    # 保存生成的轨迹
                    output_path = f"e:\\my_project V4(1)\\my_project\\generated_parking_trajectory_{i+1}_{timestamp}.csv"
                    learner.save_trajectory_to_csv(optimal_trajectory, output_path)
                    
                    print(f"✅ 轨迹 {i+1} 生成成功:")
                    print(f"   包含 {len(optimal_trajectory)} 个点")
                    print(f"   起点: ({optimal_trajectory[0]['x']:.2f}, {optimal_trajectory[0]['y']:.2f})")
                    print(f"   终点: ({optimal_trajectory[-1]['x']:.2f}, {optimal_trajectory[-1]['y']:.2f})")
                    print(f"   已保存到: {os.path.basename(output_path)}")
                else:
                    print(f"❌ 轨迹 {i+1} 生成失败")
                    
            except Exception as e:
                print(f"❌ 生成轨迹 {i+1} 时出错: {e}")
        
        print(f"\n🎉 完成！您可以使用生成的CSV文件在Webots中测试停车轨迹。")
        print("💡 提示: 生成的轨迹可以用于 pp_controller 或 auto_follow_csv 控制器")
        
    except Exception as e:
        print(f"❌ 执行过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
