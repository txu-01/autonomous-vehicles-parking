import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import os
import pickle
import matplotlib.pyplot as plt
from datetime import datetime

class AdvancedParkingLearner:
    def __init__(self):
        self.model_x = None
        self.model_y = None
        self.model_yaw = None
        self.model_key = None
        self.scaler = StandardScaler()
        self.feature_names = []
        
        # 车辆物理约束
        self.max_steering_angle = 0.5  # 最大转向角 (弧度)
        self.max_velocity = 2.0        # 最大速度 (m/s)
        self.wheelbase = 2.5           # 轴距 (m)
        
    def extract_advanced_features(self, df):
        """提取高级特征，包含物理约束"""
        features = []
        
        # 基本位置和方向
        x = df['x'].values
        y = df['y'].values
        yaw = df['yaw'].values
        
        for i in range(len(df)):
            feature_row = []
            
            # 当前状态
            curr_x, curr_y, curr_yaw = x[i], y[i], yaw[i]
            feature_row.extend([curr_x, curr_y, curr_yaw])
            
            # 速度和加速度（基于前一个点计算）
            if i > 0:
                dt = 1.0  # 假设时间步长为1
                dx = x[i] - x[i-1]
                dy = y[i] - y[i-1]
                dyaw = yaw[i] - yaw[i-1]
                
                # 处理角度跳跃
                if dyaw > np.pi:
                    dyaw -= 2*np.pi
                elif dyaw < -np.pi:
                    dyaw += 2*np.pi
                
                velocity = np.sqrt(dx**2 + dy**2) / dt
                angular_velocity = dyaw / dt
                
                feature_row.extend([dx, dy, dyaw, velocity, angular_velocity])
                
                # 加速度（如果有第二个点）
                if i > 1:
                    prev_dx = x[i-1] - x[i-2]
                    prev_dy = y[i-1] - y[i-2]
                    prev_velocity = np.sqrt(prev_dx**2 + prev_dy**2) / dt
                    acceleration = (velocity - prev_velocity) / dt
                    feature_row.append(acceleration)
                else:
                    feature_row.append(0.0)
            else:
                feature_row.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            
            # 历史轨迹特征（前3个点的平均）
            history_window = min(3, i+1)
            if history_window > 1:
                hist_x = np.mean(x[max(0, i-history_window+1):i+1])
                hist_y = np.mean(y[max(0, i-history_window+1):i+1])
                hist_yaw = np.mean(yaw[max(0, i-history_window+1):i+1])
                feature_row.extend([hist_x, hist_y, hist_yaw])
            else:
                feature_row.extend([curr_x, curr_y, curr_yaw])
            
            # 未来目标特征（后3个点的趋势）
            future_window = min(3, len(df)-i)
            if i < len(df) - 1:
                future_x = x[i:min(len(df), i+future_window)]
                future_y = y[i:min(len(df), i+future_window)]
                
                # 计算趋势方向
                if len(future_x) > 1:
                    trend_x = future_x[-1] - future_x[0]
                    trend_y = future_y[-1] - future_y[0]
                    trend_angle = np.arctan2(trend_y, trend_x)
                    trend_distance = np.sqrt(trend_x**2 + trend_y**2)
                    feature_row.extend([trend_x, trend_y, trend_angle, trend_distance])
                else:
                    feature_row.extend([0.0, 0.0, curr_yaw, 0.0])
            else:
                feature_row.extend([0.0, 0.0, curr_yaw, 0.0])
            
            # 曲率特征
            if i > 0 and i < len(df) - 1:
                # 三点曲率计算
                p1 = np.array([x[i-1], y[i-1]])
                p2 = np.array([x[i], y[i]])
                p3 = np.array([x[i+1], y[i+1]])
                
                # 计算曲率
                a = np.linalg.norm(p1 - p2)
                b = np.linalg.norm(p2 - p3)
                c = np.linalg.norm(p3 - p1)
                
                if a > 0 and b > 0 and c > 0:
                    s = (a + b + c) / 2
                    area = np.sqrt(max(0, s * (s - a) * (s - b) * (s - c)))
                    curvature = 4 * area / (a * b * c) if area > 1e-10 else 0.0
                else:
                    curvature = 0.0
                feature_row.append(curvature)
            else:
                feature_row.append(0.0)
            
            features.append(feature_row)
        
        self.feature_names = [
            'curr_x', 'curr_y', 'curr_yaw', 'dx', 'dy', 'dyaw', 
            'velocity', 'angular_velocity', 'acceleration',
            'hist_x', 'hist_y', 'hist_yaw',
            'trend_x', 'trend_y', 'trend_angle', 'trend_distance',
            'curvature'
        ]
        
        return np.array(features)
    
    def apply_physical_constraints(self, dx, dy, dyaw, prev_yaw):
        """应用物理约束"""
        # 限制速度
        velocity = np.sqrt(dx**2 + dy**2)
        if velocity > self.max_velocity:
            scale = self.max_velocity / velocity
            dx *= scale
            dy *= scale
        
        # 限制转向角
        if abs(dyaw) > self.max_steering_angle:
            dyaw = np.sign(dyaw) * self.max_steering_angle
        
        # 确保角度连续性
        new_yaw = prev_yaw + dyaw
        while new_yaw > np.pi:
            new_yaw -= 2*np.pi
        while new_yaw < -np.pi:
            new_yaw += 2*np.pi
            
        return dx, dy, new_yaw
    
    def train_models(self, csv_directory):
        """使用多种模型和交叉验证训练"""
        print("加载CSV文件...")
        all_features = []
        all_targets = []
        all_keys = []
        
        csv_files = [f for f in os.listdir(csv_directory) if f.endswith('.csv')]
        print(f"找到 {len(csv_files)} 个CSV文件")
        
        for csv_file in csv_files:
            file_path = os.path.join(csv_directory, csv_file)
            df = pd.read_csv(file_path)
            
            if len(df) > 3:  # 确保有足够的点来计算特征
                features = self.extract_advanced_features(df)
                
                # 目标值：下一个位置
                targets_x = df['x'].values[1:].tolist() + [df['x'].values[-1]]
                targets_y = df['y'].values[1:].tolist() + [df['y'].values[-1]]
                targets_yaw = df['yaw'].values[1:].tolist() + [df['yaw'].values[-1]]
                keys = df['key'].values.tolist()
                
                all_features.extend(features)
                all_targets.extend(list(zip(targets_x, targets_y, targets_yaw)))
                all_keys.extend(keys)
        
        X = np.array(all_features)
        y = np.array(all_targets)
        keys_array = np.array(all_keys)
        
        print(f"总特征数: {X.shape[0]}, 特征维度: {X.shape[1]}")
        
        # 标准化特征
        X_scaled = self.scaler.fit_transform(X)
        
        # 分割数据
        X_train, X_test, y_train, y_test, keys_train, keys_test = train_test_split(
            X_scaled, y, keys_array, test_size=0.2, random_state=42
        )
        
        print("训练位置预测模型...")
        
        # 使用梯度提升回归器，更强的拟合能力
        gb_params = {
            'n_estimators': [300, 500],
            'max_depth': [10, 15, 20],
            'learning_rate': [0.01, 0.05, 0.1],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        
        # X坐标模型
        print("训练X坐标模型...")
        gb_x = GradientBoostingRegressor(random_state=42)
        grid_x = GridSearchCV(gb_x, gb_params, cv=3, n_jobs=-1, scoring='r2')
        grid_x.fit(X_train, y_train[:, 0])
        self.model_x = grid_x.best_estimator_
        
        # Y坐标模型  
        print("训练Y坐标模型...")
        gb_y = GradientBoostingRegressor(random_state=42)
        grid_y = GridSearchCV(gb_y, gb_params, cv=3, n_jobs=-1, scoring='r2')
        grid_y.fit(X_train, y_train[:, 1])
        self.model_y = grid_y.best_estimator_
        
        # 角度模型
        print("训练角度模型...")
        gb_yaw = GradientBoostingRegressor(random_state=42)
        grid_yaw = GridSearchCV(gb_yaw, gb_params, cv=3, n_jobs=-1, scoring='r2')
        grid_yaw.fit(X_train, y_train[:, 2])
        self.model_yaw = grid_yaw.best_estimator_
        
        # Key分类模型
        print("训练控制键模型...")
        from sklearn.ensemble import RandomForestClassifier
        rf_key = RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42)
        rf_key.fit(X_train, keys_train)
        self.model_key = rf_key
        
        # 评估模型
        train_pred_x = self.model_x.predict(X_train)
        train_pred_y = self.model_y.predict(X_train)
        train_pred_yaw = self.model_yaw.predict(X_train)
        
        test_pred_x = self.model_x.predict(X_test)
        test_pred_y = self.model_y.predict(X_test)
        test_pred_yaw = self.model_yaw.predict(X_test)
        
        print("\n=== 模型性能评估 ===")
        print(f"X坐标 - 训练R²: {r2_score(y_train[:, 0], train_pred_x):.4f}, 测试R²: {r2_score(y_test[:, 0], test_pred_x):.4f}")
        print(f"Y坐标 - 训练R²: {r2_score(y_train[:, 1], train_pred_y):.4f}, 测试R²: {r2_score(y_test[:, 1], test_pred_y):.4f}")
        print(f"角度 - 训练R²: {r2_score(y_train[:, 2], train_pred_yaw):.4f}, 测试R²: {r2_score(y_test[:, 2], test_pred_yaw):.4f}")
        
        # 特征重要性
        print("\n=== 最重要的特征 ===")
        for i, model_name in enumerate(['X坐标', 'Y坐标', '角度']):
            model = [self.model_x, self.model_y, self.model_yaw][i]
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:5]
            print(f"{model_name}模型前5重要特征:")
            for j, idx in enumerate(indices):
                print(f"  {j+1}. {self.feature_names[idx]}: {importances[idx]:.4f}")
    
    def generate_constrained_trajectory(self, start_pos, target_pos, num_points=200):
        """生成符合物理约束的轨迹"""
        print(f"生成轨迹: 从 {start_pos} 到 {target_pos}")
        
        trajectory = []
        current_x, current_y, current_yaw = start_pos
        target_x, target_y, target_yaw = target_pos
        
        for step in range(num_points):
            # 创建当前状态特征
            current_features = self._create_prediction_features(
                current_x, current_y, current_yaw, target_x, target_y, trajectory
            )
            
            # 标准化特征
            current_features_scaled = self.scaler.transform([current_features])
            
            # 预测下一个位置
            next_x = self.model_x.predict(current_features_scaled)[0]
            next_y = self.model_y.predict(current_features_scaled)[0]
            next_yaw = self.model_yaw.predict(current_features_scaled)[0]
            next_key = self.model_key.predict(current_features_scaled)[0]
            
            # 计算位移
            dx = next_x - current_x
            dy = next_y - current_y
            dyaw = next_yaw - current_yaw
            
            # 应用物理约束
            dx, dy, constrained_yaw = self.apply_physical_constraints(dx, dy, dyaw, current_yaw)
            
            # 更新位置
            current_x += dx
            current_y += dy
            current_yaw = constrained_yaw
            
            # 添加到轨迹
            trajectory.append({
                'x': current_x,
                'y': current_y,
                'z': 0,  # z坐标固定为0
                'yaw': current_yaw,
                'key': next_key
            })
            
            # 检查是否接近目标
            distance_to_target = np.sqrt((current_x - target_x)**2 + (current_y - target_y)**2)
            if distance_to_target < 0.1:  # 10cm精度
                print(f"在步骤 {step+1} 达到目标")
                break
        
        return trajectory
    
    def _create_prediction_features(self, x, y, yaw, target_x, target_y, trajectory):
        """为预测创建特征向量"""
        features = [x, y, yaw]  # curr_x, curr_y, curr_yaw
        
        # 速度和角速度（基于轨迹历史）
        if len(trajectory) > 0:
            prev_point = trajectory[-1]
            dx = x - prev_point['x']
            dy = y - prev_point['y']
            dyaw = yaw - prev_point['yaw']
            
            velocity = np.sqrt(dx**2 + dy**2)
            angular_velocity = dyaw
            
            if len(trajectory) > 1:
                prev_prev_point = trajectory[-2]
                prev_dx = prev_point['x'] - prev_prev_point['x']
                prev_dy = prev_point['y'] - prev_prev_point['y']
                prev_velocity = np.sqrt(prev_dx**2 + prev_dy**2)
                acceleration = velocity - prev_velocity
            else:
                acceleration = 0.0
                
            features.extend([dx, dy, dyaw, velocity, angular_velocity, acceleration])
        else:
            features.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        
        # 历史平均
        if len(trajectory) >= 3:
            recent_points = trajectory[-3:]
            hist_x = np.mean([p['x'] for p in recent_points])
            hist_y = np.mean([p['y'] for p in recent_points])
            hist_yaw = np.mean([p['yaw'] for p in recent_points])
        else:
            hist_x, hist_y, hist_yaw = x, y, yaw
        features.extend([hist_x, hist_y, hist_yaw])
        
        # 目标趋势
        trend_x = target_x - x
        trend_y = target_y - y
        trend_angle = np.arctan2(trend_y, trend_x)
        trend_distance = np.sqrt(trend_x**2 + trend_y**2)
        features.extend([trend_x, trend_y, trend_angle, trend_distance])
        
        # 曲率（简化）
        curvature = 0.0
        features.append(curvature)
        
        return features
    
    def save_model(self, filename):
        """保存模型"""
        model_data = {
            'model_x': self.model_x,
            'model_y': self.model_y,
            'model_yaw': self.model_yaw,
            'model_key': self.model_key,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"模型已保存到 {filename}")

# 使用示例
if __name__ == "__main__":
    learner = AdvancedParkingLearner()
    
    # 训练模型
    csv_dir = "my_project/car_path"
    learner.train_models(csv_dir)
    
    # 保存模型
    learner.save_model("advanced_parking_model.pkl")
    
    # 生成高精度轨迹A1
    start_position = (-13.047, -7.460, 0.0)
    target_position = (14.997, 7.278, 1.402)
    
    print(f"\n生成高精度A1轨迹...")
    trajectory = learner.generate_constrained_trajectory(start_position, target_position, 300)
    
    # 保存轨迹
    trajectory_df = pd.DataFrame(trajectory)
    trajectory_df.to_csv('A1_advanced.csv', index=False)
    print(f"高精度A1轨迹已保存，包含 {len(trajectory)} 个点")
    
    # 验证轨迹质量
    final_x, final_y = trajectory[-1]['x'], trajectory[-1]['y']
    final_distance = np.sqrt((final_x - target_position[0])**2 + (final_y - target_position[1])**2)
    print(f"最终位置: ({final_x:.3f}, {final_y:.3f})")
    print(f"与目标距离: {final_distance:.3f} m")
