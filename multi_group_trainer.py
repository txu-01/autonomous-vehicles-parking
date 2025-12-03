#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分组训练PCA轨迹生成器
比较不同数据集大小和组合的训练效果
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

# 导入PCA生成器类
from pca_trajectory_generator import PCATrajectoryGenerator

class MultiGroupTrainer:
    def __init__(self):
        self.models = {}
        self.training_stats = {}
    
    def train_group(self, group_name, file_range, data_dir="my_project/car_path"):
        """
        训练指定范围的文件
        
        Args:
            group_name: 组名
            file_range: 文件范围 (start, end) 包含end
            data_dir: 数据目录
        """
        print(f"\n=== 训练组: {group_name} ===")
        print(f"使用文件: car_path_{file_range[0]}.csv 到 car_path_{file_range[1]}.csv")
        
        # 创建临时目录包含指定范围的文件
        temp_dir = Path(f"temp_{group_name}")
        temp_dir.mkdir(exist_ok=True)
        
        # 复制指定范围的文件
        data_path = Path(data_dir)
        copied_files = []
        
        for i in range(file_range[0], file_range[1] + 1):
            src_file = data_path / f"car_path_{i}.csv"
            if src_file.exists():
                dst_file = temp_dir / f"car_path_{i}.csv"
                # 复制文件内容
                import shutil
                shutil.copy2(src_file, dst_file)
                copied_files.append(str(dst_file))
        
        print(f"实际使用文件数量: {len(copied_files)}")
        
        # 训练模型
        try:
            generator = PCATrajectoryGenerator(n_components=10, n_clusters=5)
            generator.train(str(temp_dir))
            
            # 保存模型
            model_filename = f"pca_model_{group_name}.pkl"
            generator.save_model(model_filename)
            
            # 存储模型和统计信息
            self.models[group_name] = generator
            self.training_stats[group_name] = {
                'file_count': len(copied_files),
                'file_range': file_range,
                'model_file': model_filename,
                'total_samples': len(generator.trajectory_features) if generator.trajectory_features is not None else 0,
                'explained_variance': sum(generator.pca.explained_variance_ratio_) if hasattr(generator.pca, 'explained_variance_ratio_') else 0
            }
            
            print(f"✓ {group_name} 训练完成")
            print(f"  样本数量: {self.training_stats[group_name]['total_samples']}")
            print(f"  解释方差: {self.training_stats[group_name]['explained_variance']:.4f}")
            
            # 清理临时文件
            import shutil
            shutil.rmtree(temp_dir)
            
            return generator
            
        except Exception as e:
            print(f"✗ {group_name} 训练失败: {e}")
            # 清理临时文件
            import shutil
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
            return None
    
    def generate_test_trajectories(self):
        """为每个训练组生成测试轨迹"""
        print(f"\n=== 生成测试轨迹 ===")
        
        # 使用推荐的起点和终点
        start_point = (-13.047, -7.460)
        end_point = (14.997, 7.278)
        
        results = {}
        
        for group_name, generator in self.models.items():
            if generator is None:
                continue
                
            print(f"\n生成 {group_name} 的轨迹...")
            
            try:
                # 生成轨迹
                trajectory = generator.generate_trajectory(
                    start_point=start_point,
                    end_point=end_point
                )
                
                # 保存轨迹
                filename = f"trajectory_{group_name}.csv"
                trajectory.to_csv(filename, index=False)
                
                # 计算质量指标
                final_distance = math.sqrt(
                    (trajectory.iloc[-1]['x'] - end_point[0])**2 + 
                    (trajectory.iloc[-1]['y'] - end_point[1])**2
                )
                
                # 计算轨迹总长度
                total_length = 0
                for i in range(1, len(trajectory)):
                    dist = math.sqrt(
                        (trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                        (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2
                    )
                    total_length += dist
                
                # 计算平均转向角变化
                yaw_changes = []
                for i in range(1, len(trajectory)):
                    yaw_diff = abs(trajectory.iloc[i]['yaw'] - trajectory.iloc[i-1]['yaw'])
                    if yaw_diff > math.pi:
                        yaw_diff = 2 * math.pi - yaw_diff
                    yaw_changes.append(yaw_diff)
                
                avg_yaw_change = sum(yaw_changes) / len(yaw_changes) if yaw_changes else 0
                max_yaw_change = max(yaw_changes) if yaw_changes else 0
                
                results[group_name] = {
                    'filename': filename,
                    'final_error': final_distance,
                    'total_length': total_length,
                    'avg_yaw_change': math.degrees(avg_yaw_change),
                    'max_yaw_change': math.degrees(max_yaw_change),
                    'points': len(trajectory)
                }
                
                print(f"  ✓ {filename}")
                print(f"    终点误差: {final_distance:.3f}m")
                print(f"    轨迹长度: {total_length:.3f}m")
                print(f"    平均转向: {math.degrees(avg_yaw_change):.2f}°")
                
            except Exception as e:
                print(f"  ✗ 生成轨迹失败: {e}")
                results[group_name] = None
        
        return results
    
    def compare_models(self, trajectory_results):
        """比较不同模型的性能"""
        print(f"\n=== 模型性能对比 ===")
        
        print(f"{'组名':<12} {'文件数':<8} {'样本数':<8} {'解释方差':<10} {'终点误差':<10} {'轨迹长度':<10} {'平均转向':<10}")
        print("-" * 80)
        
        for group_name in self.training_stats:
            stats = self.training_stats[group_name]
            traj_result = trajectory_results.get(group_name)
            
            if traj_result:
                print(f"{group_name:<12} {stats['file_count']:<8} {stats['total_samples']:<8} "
                      f"{stats['explained_variance']:<10.4f} {traj_result['final_error']:<10.3f} "
                      f"{traj_result['total_length']:<10.3f} {traj_result['avg_yaw_change']:<10.2f}°")
            else:
                print(f"{group_name:<12} {stats['file_count']:<8} {stats['total_samples']:<8} "
                      f"{stats['explained_variance']:<10.4f} {'失败':<10} {'失败':<10} {'失败':<10}")
        
        # 性能分析
        print(f"\n=== 分析结论 ===")
        
        valid_results = {k: v for k, v in trajectory_results.items() if v is not None}
        
        if len(valid_results) > 0:
            # 找出最佳性能
            best_accuracy = min(valid_results.items(), key=lambda x: x[1]['final_error'])
            best_smoothness = min(valid_results.items(), key=lambda x: x[1]['avg_yaw_change'])
            
            print(f"最高精度: {best_accuracy[0]} (误差: {best_accuracy[1]['final_error']:.3f}m)")
            print(f"最平滑轨迹: {best_smoothness[0]} (平均转向: {best_smoothness[1]['avg_yaw_change']:.2f}°)")
            
            # 数据量影响分析
            print(f"\n数据量影响:")
            for group_name, stats in self.training_stats.items():
                if group_name in valid_results:
                    efficiency = stats['total_samples'] / max(valid_results[group_name]['final_error'], 0.001)
                    print(f"  {group_name}: {stats['total_samples']}样本 → 效率: {efficiency:.1f}")
    
    def visualize_comparison(self, trajectory_results):
        """可视化对比结果"""
        try:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            
            colors = ['blue', 'red', 'green']
            
            # 1. 轨迹对比
            for i, (group_name, result) in enumerate(trajectory_results.items()):
                if result is None:
                    continue
                    
                try:
                    df = pd.read_csv(result['filename'])
                    ax1.plot(df['x'], df['y'], color=colors[i], 
                            label=f"{group_name} (误差:{result['final_error']:.3f}m)",
                            alpha=0.8, linewidth=2)
                except:
                    continue
            
            # 标记起点终点
            ax1.scatter([-13.047], [-7.460], color='green', s=100, label='起点', marker='o')
            ax1.scatter([14.997], [7.278], color='purple', s=100, label='目标点', marker='*')
            
            ax1.set_xlabel('X (m)')
            ax1.set_ylabel('Y (m)')
            ax1.set_title('生成轨迹对比')
            ax1.legend()
            ax1.grid(True)
            ax1.axis('equal')
            
            # 2. 训练数据量 vs 性能
            group_names = []
            sample_counts = []
            final_errors = []
            
            for group_name, stats in self.training_stats.items():
                if group_name in trajectory_results and trajectory_results[group_name]:
                    group_names.append(group_name)
                    sample_counts.append(stats['total_samples'])
                    final_errors.append(trajectory_results[group_name]['final_error'])
            
            if len(sample_counts) > 0:
                ax2.scatter(sample_counts, final_errors, s=100)
                for i, name in enumerate(group_names):
                    ax2.annotate(name, (sample_counts[i], final_errors[i]), 
                               xytext=(5, 5), textcoords='offset points')
                
                ax2.set_xlabel('训练样本数量')
                ax2.set_ylabel('终点误差 (m)')
                ax2.set_title('数据量 vs 精度')
                ax2.grid(True)
            
            # 3. 解释方差对比
            group_names_var = []
            explained_vars = []
            
            for group_name, stats in self.training_stats.items():
                group_names_var.append(group_name)
                explained_vars.append(stats['explained_variance'])
            
            if len(explained_vars) > 0:
                ax3.bar(group_names_var, explained_vars, color=colors[:len(group_names_var)])
                ax3.set_ylabel('解释方差比')
                ax3.set_title('PCA解释方差对比')
                ax3.grid(True)
            
            # 4. 轨迹质量综合评分
            if len(group_names) > 0:
                # 计算综合评分 (精度权重0.7, 平滑度权重0.3)
                scores = []
                for group_name in group_names:
                    result = trajectory_results[group_name]
                    accuracy_score = max(0, 1 - result['final_error'] / 5.0)  # 5m为最差情况
                    smoothness_score = max(0, 1 - result['avg_yaw_change'] / 30.0)  # 30度为最差情况
                    total_score = 0.7 * accuracy_score + 0.3 * smoothness_score
                    scores.append(total_score)
                
                bars = ax4.bar(group_names, scores, color=colors[:len(group_names)])
                ax4.set_ylabel('综合评分')
                ax4.set_title('模型综合性能')
                ax4.set_ylim(0, 1)
                ax4.grid(True)
                
                # 添加数值标签
                for bar, score in zip(bars, scores):
                    height = bar.get_height()
                    ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{score:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            result_dir = Path("my_project/result")
            result_dir.mkdir(exist_ok=True)
            output_path = result_dir / 'model_comparison.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"\n模型对比图已保存: {output_path}")
            
        except ImportError:
            print("matplotlib未安装，跳过可视化")

def main():
    """主函数"""
    print("多组PCA轨迹生成器训练对比")
    print("=" * 50)
    
    trainer = MultiGroupTrainer()
    
    # 定义三个训练组
    training_groups = {
        'group_0_30': (0, 30),    # 前0-30个文件
        'group_0_59': (0, 59),    # 全部0-59个文件
        'group_31_59': (31, 59)   # 后31-59个文件
    }
    
    # 训练每个组
    for group_name, file_range in training_groups.items():
        trainer.train_group(group_name, file_range)
    
    # 生成测试轨迹
    trajectory_results = trainer.generate_test_trajectories()
    
    # 比较模型性能
    trainer.compare_models(trajectory_results)
    
    # 可视化对比
    trainer.visualize_comparison(trajectory_results)
    
    print(f"\n=== 总结 ===")
    print("三组训练完成！")
    print("模型文件:")
    for group_name in training_groups:
        print(f"  - pca_model_{group_name}.pkl")
    print("生成的轨迹文件:")
    for group_name in training_groups:
        print(f"  - trajectory_{group_name}.csv")

if __name__ == "__main__":
    main()
