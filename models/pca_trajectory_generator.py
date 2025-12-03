#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于主成分分析的运动轨迹生成器
PCA-Based Motion Trajectory Generation for Parking Trajectories

主要原理：
1. 使用PCA降维找到轨迹数据的主要变化模式
2. 在低维空间中生成新轨迹
3. 通过逆变换重构到原始空间
4. 结合高斯混合模型建模轨迹的概率分布
"""

import numpy as np
import pandas as pd
import math
import joblib
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class PCATrajectoryGenerator:
    def __init__(self, n_components=10, n_clusters=5, random_state=42):
        """
        初始化PCA轨迹生成器
        
        Args:
            n_components: PCA主成分数量
            n_clusters: 轨迹聚类数量
            random_state: 随机种子
        """
        self.n_components = n_components
        self.n_clusters = n_clusters
        self.random_state = random_state
        
        # 模型组件
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.scaler = StandardScaler()
        self.gmm = GaussianMixture(n_components=n_clusters, random_state=random_state)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
        
        # 数据存储
        self.trajectory_features = None
        self.trajectory_labels = None
        self.feature_means = None
        self.feature_stds = None
        
        # 轨迹统计信息
        self.trajectory_lengths = []
        self.start_points = []
        self.end_points = []
        
    def load_training_data(self, data_dir="my_project/car_path"):
        """加载训练数据"""
        print("正在加载训练数据...")
        
        data_path = Path(data_dir)
        csv_files = sorted(list(data_path.glob("car_path_*.csv")))
        
        all_trajectories = []
        trajectory_info = []
        
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                if len(df) < 10:  # 跳过过短的轨迹
                    continue
                    
                # 标准化轨迹长度（插值到固定长度）
                standardized_traj = self._standardize_trajectory_length(df)
                
                # 提取轨迹特征
                features = self._extract_trajectory_features(standardized_traj)
                
                all_trajectories.append(features)
                trajectory_info.append({
                    'file': csv_file.name,
                    'length': len(df),
                    'start': (df.iloc[0]['x'], df.iloc[0]['y']),
                    'end': (df.iloc[-1]['x'], df.iloc[-1]['y'])
                })
                
            except Exception as e:
                print(f"错误加载 {csv_file}: {e}")
        
        print(f"成功加载 {len(all_trajectories)} 条轨迹")
        
        # 存储轨迹信息
        for info in trajectory_info:
            self.trajectory_lengths.append(info['length'])
            self.start_points.append(info['start'])
            self.end_points.append(info['end'])
        
        return np.array(all_trajectories), trajectory_info
    
    def _standardize_trajectory_length(self, df, target_length=100):
        """将轨迹标准化到固定长度"""
        if len(df) == target_length:
            return df
        
        # 使用线性插值
        original_indices = np.linspace(0, len(df) - 1, len(df))
        target_indices = np.linspace(0, len(df) - 1, target_length)
        
        standardized_data = []
        for col in ['x', 'y', 'z', 'yaw']:
            interp_values = np.interp(target_indices, original_indices, df[col].values)
            standardized_data.append(interp_values)
        
        # 创建标准化后的DataFrame
        standardized_df = pd.DataFrame({
            'x': standardized_data[0],
            'y': standardized_data[1],
            'z': standardized_data[2],
            'yaw': standardized_data[3],
            'key': ['NONE'] * target_length
        })
        
        return standardized_df
    
    def _extract_trajectory_features(self, df):
        """提取轨迹特征向量"""
        # 基本位置特征
        x_coords = df['x'].values
        y_coords = df['y'].values
        yaw_angles = df['yaw'].values
        
        # 计算导数特征（速度、加速度）
        dx_dt = np.gradient(x_coords)
        dy_dt = np.gradient(y_coords)
        dyaw_dt = np.gradient(yaw_angles)
        
        # 计算二阶导数（加速度）
        d2x_dt2 = np.gradient(dx_dt)
        d2y_dt2 = np.gradient(dy_dt)
        
        # 计算曲率
        curvature = []
        for i in range(len(dx_dt)):
            if dx_dt[i]**2 + dy_dt[i]**2 > 1e-6:
                k = abs(dx_dt[i] * d2y_dt2[i] - dy_dt[i] * d2x_dt2[i]) / (dx_dt[i]**2 + dy_dt[i]**2)**(1.5)
                curvature.append(k)
            else:
                curvature.append(0.0)
        
        # 组合所有特征
        features = np.concatenate([
            x_coords,           # 位置 x
            y_coords,           # 位置 y  
            yaw_angles,         # 朝向角
            dx_dt,              # x方向速度
            dy_dt,              # y方向速度
            dyaw_dt,            # 角速度
            d2x_dt2,            # x方向加速度
            d2y_dt2,            # y方向加速度
            curvature           # 曲率
        ])
        
        return features
    
    def train(self, data_dir="my_project/car_path"):
        """训练PCA轨迹生成模型"""
        print("开始训练PCA轨迹生成模型...")
        
        # 1. 加载数据
        trajectory_features, trajectory_info = self.load_training_data(data_dir)
        
        if len(trajectory_features) == 0:
            raise ValueError("没有找到有效的训练数据")
        
        self.trajectory_features = trajectory_features
        
        # 2. 数据标准化
        print("进行数据标准化...")
        normalized_features = self.scaler.fit_transform(trajectory_features)
        
        # 3. PCA降维
        print(f"应用PCA降维到 {self.n_components} 个主成分...")
        pca_features = self.pca.fit_transform(normalized_features)
        
        # 4. 轨迹聚类
        print(f"对轨迹进行 {self.n_clusters} 类聚类...")
        self.trajectory_labels = self.kmeans.fit_predict(pca_features)
        
        # 5. 高斯混合模型建模
        print("训练高斯混合模型...")
        self.gmm.fit(pca_features)
        
        # 6. 分析主成分
        self._analyze_principal_components()
        
        print("训练完成！")
        return self
    
    def _analyze_principal_components(self):
        """分析主成分"""
        print("\n=== 主成分分析结果 ===")
        
        # 解释方差比
        explained_variance_ratio = self.pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance_ratio)
        
        print(f"前{self.n_components}个主成分解释的方差比:")
        for i, (ratio, cumsum) in enumerate(zip(explained_variance_ratio, cumulative_variance)):
            print(f"  PC{i+1}: {ratio:.4f} (累计: {cumsum:.4f})")
        
        print(f"总解释方差: {cumulative_variance[-1]:.4f}")
        
        # 特征重要性
        feature_names = ['x'] * 100 + ['y'] * 100 + ['yaw'] * 100 + \
                       ['dx'] * 100 + ['dy'] * 100 + ['dyaw'] * 100 + \
                       ['d2x'] * 100 + ['d2y'] * 100 + ['curvature'] * 100
        
        # 分析第一个主成分的特征权重
        pc1_weights = self.pca.components_[0]
        feature_importance = {}
        
        for i, name in enumerate(feature_names):
            if name not in feature_importance:
                feature_importance[name] = []
            feature_importance[name].append(abs(pc1_weights[i]))
        
        print("\n第一主成分的特征重要性:")
        for name, weights in feature_importance.items():
            avg_importance = np.mean(weights)
            print(f"  {name}: {avg_importance:.4f}")
    
    def generate_trajectory(self, start_point=None, end_point=None, trajectory_type=None):
        """
        生成新的轨迹
        
        Args:
            start_point: 起点 (x, y)
            end_point: 终点 (x, y)
            trajectory_type: 轨迹类型 (0-4)，None为随机选择
        """
        print("生成新轨迹...")
        
        # 1. 在低维空间采样
        if trajectory_type is None:
            # 从高斯混合模型中采样
            pca_sample, _ = self.gmm.sample(1)
            pca_sample = pca_sample[0]
        else:
            # 从指定类型的轨迹中采样
            cluster_mask = self.trajectory_labels == trajectory_type
            if not np.any(cluster_mask):
                print(f"警告: 没有找到类型{trajectory_type}的轨迹，使用随机采样")
                pca_sample, _ = self.gmm.sample(1)
                pca_sample = pca_sample[0]
            else:
                # 在指定聚类中心附近添加噪声
                cluster_center = self.pca.transform(
                    self.scaler.transform([np.mean(self.trajectory_features[cluster_mask], axis=0)])
                )[0]
                noise = np.random.normal(0, 0.1, size=cluster_center.shape)
                pca_sample = cluster_center + noise
        
        # 2. PCA逆变换到高维空间
        feature_sample = self.pca.inverse_transform(pca_sample.reshape(1, -1))
        feature_sample = self.scaler.inverse_transform(feature_sample)[0]
        
        # 3. 重构轨迹
        trajectory = self._reconstruct_trajectory(feature_sample)
        
        # 4. 调整起点和终点（如果指定）
        if start_point is not None or end_point is not None:
            trajectory = self._adjust_trajectory_endpoints(trajectory, start_point, end_point)
        
        return trajectory
    
    def _reconstruct_trajectory(self, features, trajectory_length=100):
        """从特征向量重构轨迹"""
        feature_length = len(features) // 9  # 9种特征类型
        
        # 提取各类特征
        x_coords = features[:feature_length]
        y_coords = features[feature_length:2*feature_length]
        yaw_angles = features[2*feature_length:3*feature_length]
        
        # 确保轨迹长度一致
        if len(x_coords) != trajectory_length:
            indices = np.linspace(0, len(x_coords) - 1, trajectory_length)
            x_coords = np.interp(indices, range(len(x_coords)), x_coords)
            y_coords = np.interp(indices, range(len(y_coords)), y_coords)
            yaw_angles = np.interp(indices, range(len(yaw_angles)), yaw_angles)
        
        # 创建轨迹DataFrame
        trajectory = pd.DataFrame({
            'x': x_coords,
            'y': y_coords,
            'z': np.zeros(len(x_coords)),  # z坐标固定为0
            'yaw': yaw_angles,
            'key': ['NONE'] * len(x_coords)
        })
        
        return trajectory
    
    def _adjust_trajectory_endpoints(self, trajectory, start_point=None, end_point=None):
        """调整轨迹的起点和终点"""
        adjusted_traj = trajectory.copy()
        
        if start_point is not None:
            # 调整起点
            dx = start_point[0] - adjusted_traj.iloc[0]['x']
            dy = start_point[1] - adjusted_traj.iloc[0]['y']
            adjusted_traj['x'] += dx
            adjusted_traj['y'] += dy
        
        if end_point is not None:
            # 调整终点 - 使用线性变换
            current_end_x = adjusted_traj.iloc[-1]['x']
            current_end_y = adjusted_traj.iloc[-1]['y']
            
            target_dx = end_point[0] - current_end_x
            target_dy = end_point[1] - current_end_y
            
            # 逐步调整到目标终点
            for i in range(len(adjusted_traj)):
                progress = i / (len(adjusted_traj) - 1)
                adjusted_traj.iloc[i, adjusted_traj.columns.get_loc('x')] += target_dx * progress
                adjusted_traj.iloc[i, adjusted_traj.columns.get_loc('y')] += target_dy * progress
        
        return adjusted_traj
    
    def save_model(self, filename="pca_trajectory_model.pkl"):
        """保存模型"""
        model_data = {
            'pca': self.pca,
            'scaler': self.scaler,
            'gmm': self.gmm,
            'kmeans': self.kmeans,
            'n_components': self.n_components,
            'n_clusters': self.n_clusters,
            'trajectory_features': self.trajectory_features,
            'trajectory_labels': self.trajectory_labels,
            'trajectory_lengths': self.trajectory_lengths,
            'start_points': self.start_points,
            'end_points': self.end_points
        }
        
        joblib.dump(model_data, filename)
        print(f"模型已保存到: {filename}")
    
    def load_model(self, filename="pca_trajectory_model.pkl"):
        """加载模型"""
        model_data = joblib.load(filename)
        
        self.pca = model_data['pca']
        self.scaler = model_data['scaler']
        self.gmm = model_data['gmm']
        self.kmeans = model_data['kmeans']
        self.n_components = model_data['n_components']
        self.n_clusters = model_data['n_clusters']
        self.trajectory_features = model_data['trajectory_features']
        self.trajectory_labels = model_data['trajectory_labels']
        self.trajectory_lengths = model_data['trajectory_lengths']
        self.start_points = model_data['start_points']
        self.end_points = model_data['end_points']
        
        print(f"模型已从 {filename} 加载")
        return self
    
    def visualize_training_data(self):
        """可视化训练数据"""
        try:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            
            # 1. 原始轨迹
            colors = plt.cm.tab10(np.linspace(0, 1, self.n_clusters))
            
            for i, features in enumerate(self.trajectory_features):
                label = self.trajectory_labels[i] if self.trajectory_labels is not None else 0
                x_coords = features[:100]  # 前100个是x坐标
                y_coords = features[100:200]  # 接下来100个是y坐标
                
                ax1.plot(x_coords, y_coords, color=colors[label], alpha=0.7, linewidth=1)
            
            ax1.set_xlabel('X (m)')
            ax1.set_ylabel('Y (m)')
            ax1.set_title('训练轨迹 (按聚类着色)')
            ax1.grid(True)
            
            # 2. 起点终点分布
            start_x, start_y = zip(*self.start_points)
            end_x, end_y = zip(*self.end_points)
            
            ax2.scatter(start_x, start_y, c='green', label='起点', s=50, alpha=0.7)
            ax2.scatter(end_x, end_y, c='red', label='终点', s=50, alpha=0.7)
            ax2.set_xlabel('X (m)')
            ax2.set_ylabel('Y (m)')
            ax2.set_title('起点终点分布')
            ax2.legend()
            ax2.grid(True)
            
            # 3. PCA解释方差
            if hasattr(self.pca, 'explained_variance_ratio_'):
                ax3.bar(range(1, len(self.pca.explained_variance_ratio_) + 1), 
                       self.pca.explained_variance_ratio_)
                ax3.set_xlabel('主成分')
                ax3.set_ylabel('解释方差比')
                ax3.set_title('PCA解释方差')
                ax3.grid(True)
            
            # 4. 轨迹长度分布
            ax4.hist(self.trajectory_lengths, bins=20, alpha=0.7)
            ax4.set_xlabel('轨迹长度')
            ax4.set_ylabel('频次')
            ax4.set_title('轨迹长度分布')
            ax4.grid(True)
            
            plt.tight_layout()
            result_dir = Path("my_project/result")
            result_dir.mkdir(exist_ok=True)
            output_path = result_dir / 'pca_training_analysis.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"训练数据分析图已保存: {output_path}")
            
        except ImportError:
            print("matplotlib未安装，跳过可视化")

def main():
    """主函数 - 演示PCA轨迹生成"""
    print("基于PCA的停车轨迹生成器")
    print("=" * 50)
    
    # 1. 创建并训练模型
    generator = PCATrajectoryGenerator(n_components=10, n_clusters=5)
    
    try:
        generator.train("my_project/car_path")
        
        # 2. 保存模型
        generator.save_model("pca_trajectory_model.pkl")
        
        # 3. 可视化训练数据
        generator.visualize_training_data()
        
        # 4. 生成测试轨迹
        print("\n=== 生成测试轨迹 ===")
        
        # 使用推荐的起点和终点
        start_point = (-13.047, -7.460)
        end_point = (14.997, 7.278)
        
        # 生成几种不同类型的轨迹
        for i in range(3):
            print(f"\n生成轨迹 {i+1}...")
            trajectory = generator.generate_trajectory(
                start_point=start_point,
                end_point=end_point,
                trajectory_type=i if i < generator.n_clusters else None
            )
            
            # 保存轨迹
            filename = f"pca_trajectory_{i+1}.csv"
            trajectory.to_csv(filename, index=False)
            print(f"轨迹已保存: {filename}")
            
            # 简单质量检查
            final_distance = math.sqrt(
                (trajectory.iloc[-1]['x'] - end_point[0])**2 + 
                (trajectory.iloc[-1]['y'] - end_point[1])**2
            )
            print(f"终点误差: {final_distance:.3f} 米")
        
        print("\nPCA轨迹生成完成！")
        
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
