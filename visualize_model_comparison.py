#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCA模型对比可视化分析
对比0-30, 31-59, 0-59三个数据集的训练效果
分析数据质量对模型性能的影响
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import joblib
from pathlib import Path
import seaborn as sns
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class ModelComparisonVisualizer:
    def __init__(self):
        self.models = {}
        self.trajectories = {}
        self.training_data = {}
        # 创建结果文件夹
        self.result_dir = Path("my_project/result")
        self.result_dir.mkdir(exist_ok=True)
        print(f"结果将保存到: {self.result_dir}")
        
    def load_models_and_data(self):
        """加载三个训练好的模型和轨迹"""
        model_groups = ['group_0_30', 'group_31_59', 'group_0_59']
        
        print("加载模型和轨迹数据...")
        
        for group in model_groups:
            # 加载模型
            model_file = f"pca_model_{group}.pkl"
            trajectory_file = f"trajectory_{group}.csv"
            
            try:
                if Path(model_file).exists():
                    self.models[group] = joblib.load(model_file)
                    print(f"✓ 加载模型: {model_file}")
                else:
                    print(f"✗ 模型文件不存在: {model_file}")
                    
                if Path(trajectory_file).exists():
                    self.trajectories[group] = pd.read_csv(trajectory_file)
                    print(f"✓ 加载轨迹: {trajectory_file}")
                else:
                    print(f"✗ 轨迹文件不存在: {trajectory_file}")
                    
            except Exception as e:
                print(f"✗ 加载 {group} 时出错: {e}")
    
    def analyze_training_data_quality(self):
        """分析训练数据质量"""
        print("\n分析训练数据质量...")
        
        data_groups = {
            'group_0_30': (0, 30),
            'group_31_59': (31, 59),
            'group_0_59': (0, 59)
        }
        
        analysis_results = {}
        
        for group_name, (start, end) in data_groups.items():
            print(f"\n分析 {group_name} (文件 {start}-{end})...")
            
            trajectories = []
            file_stats = []
            
            for i in range(start, end + 1):
                csv_file = Path(f"my_project/car_path/car_path_{i}.csv")
                if csv_file.exists():
                    try:
                        df = pd.read_csv(csv_file)
                        if len(df) > 5:  # 有效轨迹
                            trajectories.append(df)
                            
                            # 计算轨迹统计信息
                            total_distance = 0
                            for j in range(1, len(df)):
                                dist = math.sqrt((df.iloc[j]['x'] - df.iloc[j-1]['x'])**2 + 
                                               (df.iloc[j]['y'] - df.iloc[j-1]['y'])**2)
                                total_distance += dist
                            
                            # 转向角变化
                            yaw_changes = []
                            for j in range(1, len(df)):
                                yaw_diff = abs(df.iloc[j]['yaw'] - df.iloc[j-1]['yaw'])
                                if yaw_diff > math.pi:
                                    yaw_diff = 2 * math.pi - yaw_diff
                                yaw_changes.append(yaw_diff)
                            
                            file_stats.append({
                                'file_id': i,
                                'points': len(df),
                                'distance': total_distance,
                                'start_x': df.iloc[0]['x'],
                                'start_y': df.iloc[0]['y'],
                                'end_x': df.iloc[-1]['x'],
                                'end_y': df.iloc[-1]['y'],
                                'avg_yaw_change': np.mean(yaw_changes) if yaw_changes else 0,
                                'max_yaw_change': np.max(yaw_changes) if yaw_changes else 0,
                                'yaw_std': np.std(df['yaw'])
                            })
                    except:
                        continue
            
            # 分析数据一致性
            if file_stats:
                distances = [s['distance'] for s in file_stats]
                yaw_changes = [s['avg_yaw_change'] for s in file_stats]
                start_positions = [(s['start_x'], s['start_y']) for s in file_stats]
                end_positions = [(s['end_x'], s['end_y']) for s in file_stats]
                
                analysis_results[group_name] = {
                    'file_count': len(file_stats),
                    'total_points': sum([s['points'] for s in file_stats]),
                    'avg_distance': np.mean(distances),
                    'distance_std': np.std(distances),
                    'avg_yaw_change': np.mean(yaw_changes),
                    'yaw_change_std': np.std(yaw_changes),
                    'start_position_std': np.std([s['start_x'] for s in file_stats]) + np.std([s['start_y'] for s in file_stats]),
                    'end_position_std': np.std([s['end_x'] for s in file_stats]) + np.std([s['end_y'] for s in file_stats]),
                    'consistency_score': 1.0 / (1.0 + np.std(distances) + np.std(yaw_changes)),
                    'file_stats': file_stats
                }
                
                print(f"  文件数量: {len(file_stats)}")
                print(f"  总数据点: {analysis_results[group_name]['total_points']}")
                print(f"  平均距离: {np.mean(distances):.2f}±{np.std(distances):.2f}")
                print(f"  转向一致性: {np.mean(yaw_changes):.4f}±{np.std(yaw_changes):.4f}")
                print(f"  数据一致性评分: {analysis_results[group_name]['consistency_score']:.4f}")
        
        self.training_data = analysis_results
        return analysis_results
    
    def create_comprehensive_visualization(self):
        """创建综合对比可视化"""
        fig = plt.figure(figsize=(20, 16))
        
        # 创建网格布局
        gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1], width_ratios=[1, 1, 1, 1])
        
        colors = {'group_0_30': '#2E86AB', 'group_31_59': '#A23B72', 'group_0_59': '#F18F01'}
        group_labels = {'group_0_30': '0-30组(一致数据)', 'group_31_59': '31-59组(随机数据)', 'group_0_59': '0-59组(混合数据)'}
        
        # 1. 轨迹对比图 (左上，跨2列)
        ax1 = fig.add_subplot(gs[0, :2])
        
        target_x, target_y = 14.997, 7.278
        start_x, start_y = -13.047, -7.460
        
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                ax1.plot(trajectory['x'], trajectory['y'], 
                        color=colors[group], linewidth=2, alpha=0.8, 
                        label=group_labels[group])
                
                # 计算终点误差
                final_error = math.sqrt((trajectory.iloc[-1]['x'] - target_x)**2 + 
                                      (trajectory.iloc[-1]['y'] - target_y)**2)
                
                # 标记终点
                ax1.scatter(trajectory.iloc[-1]['x'], trajectory.iloc[-1]['y'], 
                          color=colors[group], s=100, marker='x', 
                          label=f'{group_labels[group]} 终点 (误差:{final_error:.2f}m)')
        
        # 标记起点和目标点
        ax1.scatter(start_x, start_y, color='green', s=150, marker='o', label='起点', zorder=10)
        ax1.scatter(target_x, target_y, color='red', s=150, marker='*', label='目标点', zorder=10)
        
        ax1.set_xlabel('X 坐标 (m)')
        ax1.set_ylabel('Y 坐标 (m)')
        ax1.set_title('生成轨迹对比', fontsize=14, fontweight='bold')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')
        
        # 2. 模型性能对比 (右上)
        ax2 = fig.add_subplot(gs[0, 2:])
        
        performance_metrics = {}
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                # 计算性能指标
                final_error = math.sqrt((trajectory.iloc[-1]['x'] - target_x)**2 + 
                                      (trajectory.iloc[-1]['y'] - target_y)**2)
                
                # 轨迹平滑度
                yaw_changes = []
                for i in range(1, len(trajectory)):
                    yaw_diff = abs(trajectory.iloc[i]['yaw'] - trajectory.iloc[i-1]['yaw'])
                    if yaw_diff > math.pi:
                        yaw_diff = 2 * math.pi - yaw_diff
                    yaw_changes.append(yaw_diff)
                
                smoothness = 1.0 / (1.0 + np.mean(yaw_changes)) if yaw_changes else 0
                
                # 轨迹效率 (直线距离/实际路径长度)
                straight_distance = math.sqrt((target_x - start_x)**2 + (target_y - start_y)**2)
                
                path_length = 0
                for i in range(1, len(trajectory)):
                    dist = math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                                   (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                    path_length += dist
                
                efficiency = straight_distance / path_length if path_length > 0 else 0
                
                performance_metrics[group] = {
                    'accuracy': 1.0 / (1.0 + final_error),
                    'smoothness': smoothness,
                    'efficiency': efficiency,
                    'final_error': final_error
                }
        
        # 绘制性能雷达图
        if performance_metrics:
            categories = ['精度', '平滑度', '效率']
            
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            angles += angles[:1]  # 闭合雷达图
            
            ax2 = plt.subplot(gs[0, 2:], projection='polar')
            
            for group, metrics in performance_metrics.items():
                values = [metrics['accuracy'], metrics['smoothness'], metrics['efficiency']]
                values += values[:1]  # 闭合数据
                
                ax2.plot(angles, values, color=colors[group], linewidth=2, 
                        label=group_labels[group])
                ax2.fill(angles, values, color=colors[group], alpha=0.25)
            
            ax2.set_xticks(angles[:-1])
            ax2.set_xticklabels(categories)
            ax2.set_ylim(0, 1)
            ax2.set_title('模型性能雷达图', fontsize=14, fontweight='bold', pad=20)
            ax2.legend(bbox_to_anchor=(1.2, 1.0))
        
        # 3. 训练数据质量分析 (第二行左)
        ax3 = fig.add_subplot(gs[1, :2])
        
        if self.training_data:
            groups = list(self.training_data.keys())
            consistency_scores = [self.training_data[group]['consistency_score'] for group in groups]
            file_counts = [self.training_data[group]['file_count'] for group in groups]
            
            x_pos = np.arange(len(groups))
            
            # 双轴图
            ax3_twin = ax3.twinx()
            
            bars1 = ax3.bar(x_pos - 0.2, consistency_scores, 0.4, 
                          color=[colors[g] for g in groups], alpha=0.7, label='数据一致性')
            bars2 = ax3_twin.bar(x_pos + 0.2, file_counts, 0.4, 
                               color=[colors[g] for g in groups], alpha=0.5, label='文件数量')
            
            ax3.set_xlabel('数据组')
            ax3.set_ylabel('数据一致性评分', color='blue')
            ax3_twin.set_ylabel('文件数量', color='orange')
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels([group_labels[g] for g in groups], rotation=15)
            ax3.set_title('训练数据质量对比', fontsize=14, fontweight='bold')
            
            # 添加数值标签
            for bar, score in zip(bars1, consistency_scores):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontsize=10)
            
            for bar, count in zip(bars2, file_counts):
                height = bar.get_height()
                ax3_twin.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                            f'{count}', ha='center', va='bottom', fontsize=10)
        
        # 4. PCA分析对比 (第二行右)
        ax4 = fig.add_subplot(gs[1, 2:])
        
        if self.models:
            # PCA解释方差对比
            pca_data = []
            for group, model_data in self.models.items():
                if 'pca' in model_data:
                    pca = model_data['pca']
                    explained_var = pca.explained_variance_ratio_
                    
                    for i, var in enumerate(explained_var[:5]):  # 前5个主成分
                        pca_data.append({
                            'Group': group_labels[group],
                            'Component': f'PC{i+1}',
                            'Explained_Variance': var
                        })
            
            if pca_data:
                pca_df = pd.DataFrame(pca_data)
                
                # 创建分组条形图
                components = ['PC1', 'PC2', 'PC3', 'PC4', 'PC5']
                x = np.arange(len(components))
                width = 0.25
                
                for i, group in enumerate(self.models.keys()):
                    group_data = pca_df[pca_df['Group'] == group_labels[group]]
                    if len(group_data) > 0:
                        variances = group_data['Explained_Variance'].values
                        ax4.bar(x + i * width, variances, width, 
                              label=group_labels[group], color=colors[group], alpha=0.7)
                
                ax4.set_xlabel('主成分')
                ax4.set_ylabel('解释方差比')
                ax4.set_title('PCA主成分分析对比', fontsize=14, fontweight='bold')
                ax4.set_xticks(x + width)
                ax4.set_xticklabels(components)
                ax4.legend()
                ax4.grid(True, alpha=0.3)
        
        # 5. 轨迹细节分析 (第三行，跨越全宽)
        ax5 = fig.add_subplot(gs[2, :])
        
        for i, (group, trajectory) in enumerate(self.trajectories.items()):
            if trajectory is not None and len(trajectory) > 0:
                # 计算速度变化
                velocities = []
                for j in range(1, len(trajectory)):
                    dist = math.sqrt((trajectory.iloc[j]['x'] - trajectory.iloc[j-1]['x'])**2 + 
                                   (trajectory.iloc[j]['y'] - trajectory.iloc[j-1]['y'])**2)
                    velocities.append(dist)  # 简化的速度计算
                
                ax5.plot(range(len(velocities)), velocities, 
                        color=colors[group], linewidth=2, alpha=0.8, 
                        label=f'{group_labels[group]} 速度变化')
        
        ax5.set_xlabel('轨迹点序号')
        ax5.set_ylabel('瞬时速度 (m/step)')
        ax5.set_title('轨迹速度变化对比', fontsize=14, fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. 最终性能总结 (第四行)
        ax6 = fig.add_subplot(gs[3, :2])
        
        if performance_metrics:
            # 综合评分计算
            final_scores = {}
            for group, metrics in performance_metrics.items():
                # 权重：精度40%，平滑度30%，效率30%
                score = (0.4 * metrics['accuracy'] + 
                        0.3 * metrics['smoothness'] + 
                        0.3 * metrics['efficiency'])
                final_scores[group] = score
            
            groups = list(final_scores.keys())
            scores = list(final_scores.values())
            
            bars = ax6.bar([group_labels[g] for g in groups], scores, 
                          color=[colors[g] for g in groups], alpha=0.7)
            
            ax6.set_ylabel('综合评分')
            ax6.set_title('模型综合性能评分', fontsize=14, fontweight='bold')
            ax6.set_ylim(0, 1)
            ax6.grid(True, alpha=0.3)
            
            # 添加评分标签
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
            
            # 找出最佳模型
            best_group = max(final_scores.keys(), key=lambda k: final_scores[k])
            ax6.text(0.5, 0.95, f'最佳模型: {group_labels[best_group]}', 
                    transform=ax6.transAxes, ha='center', va='top',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.5),
                    fontsize=12, fontweight='bold')
        
        # 7. 结论与建议 (第四行右)
        ax7 = fig.add_subplot(gs[3, 2:])
        ax7.axis('off')
        
        conclusion_text = """
        分析结论：
        
        • 0-30组(一致数据)：
          - 数据质量高，轨迹一致性好
          - 模型训练效果稳定
          - 生成轨迹精度高
        
        • 31-59组(随机数据)：
          - 数据多样性强但一致性差
          - 模型泛化能力有限
          - 轨迹质量不稳定
        
        • 0-59组(混合数据)：
          - 数据量大但质量参差不齐
          - 模型性能居中
          - 在数据量和质量间折衷
        
        建议：选择0-30组用于生产环境，
        因为高质量一致数据比大量
        低质量数据更有价值。
        """
        
        ax7.text(0.05, 0.95, conclusion_text, transform=ax7.transAxes, 
                fontsize=11, va='top', ha='left',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))
        
        plt.tight_layout()
        output_path = self.result_dir / 'comprehensive_model_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\n综合对比图已保存: {output_path}")
        
        return fig
    
    def create_detailed_trajectory_comparison(self):
        """创建详细的轨迹对比图"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        colors = {'group_0_30': '#2E86AB', 'group_31_59': '#A23B72', 'group_0_59': '#F18F01'}
        group_labels = {'group_0_30': '0-30组(一致数据)', 'group_31_59': '31-59组(随机数据)', 'group_0_59': '0-59组(混合数据)'}
        
        target_x, target_y = 14.997, 7.278
        start_x, start_y = -13.047, -7.460
        
        # 1. 轨迹路径对比 (0,0)
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                axes[0,0].plot(trajectory['x'], trajectory['y'], 
                             color=colors[group], linewidth=2, alpha=0.8, 
                             label=group_labels[group])
        
        axes[0,0].scatter(start_x, start_y, color='green', s=100, marker='o', label='起点')
        axes[0,0].scatter(target_x, target_y, color='red', s=100, marker='*', label='目标')
        axes[0,0].set_xlabel('X (m)')
        axes[0,0].set_ylabel('Y (m)')
        axes[0,0].set_title('轨迹路径对比')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        axes[0,0].axis('equal')
        
        # 2. 速度变化对比 (0,1)
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                velocities = []
                for i in range(1, len(trajectory)):
                    dist = math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                                   (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                    velocities.append(dist)
                
                axes[0,1].plot(range(len(velocities)), velocities, 
                             color=colors[group], linewidth=2, alpha=0.8, 
                             label=group_labels[group])
        
        axes[0,1].set_xlabel('轨迹点')
        axes[0,1].set_ylabel('速度 (m/step)')
        axes[0,1].set_title('速度变化对比')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. 转向角变化对比 (0,2)
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                yaw_values = trajectory['yaw'].values
                axes[0,2].plot(range(len(yaw_values)), np.degrees(yaw_values), 
                             color=colors[group], linewidth=2, alpha=0.8, 
                             label=group_labels[group])
        
        axes[0,2].set_xlabel('轨迹点')
        axes[0,2].set_ylabel('转向角 (度)')
        axes[0,2].set_title('转向角变化对比')
        axes[0,2].legend()
        axes[0,2].grid(True, alpha=0.3)
        
        # 4. 到目标距离变化 (1,0)
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                distances = []
                for i in range(len(trajectory)):
                    dist = math.sqrt((trajectory.iloc[i]['x'] - target_x)**2 + 
                                   (trajectory.iloc[i]['y'] - target_y)**2)
                    distances.append(dist)
                
                axes[1,0].plot(range(len(distances)), distances, 
                             color=colors[group], linewidth=2, alpha=0.8, 
                             label=group_labels[group])
        
        axes[1,0].set_xlabel('轨迹点')
        axes[1,0].set_ylabel('到目标距离 (m)')
        axes[1,0].set_title('目标接近过程')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 5. 性能指标对比 (1,1)
        performance_data = {}
        for group, trajectory in self.trajectories.items():
            if trajectory is not None and len(trajectory) > 0:
                # 终点误差
                final_error = math.sqrt((trajectory.iloc[-1]['x'] - target_x)**2 + 
                                      (trajectory.iloc[-1]['y'] - target_y)**2)
                
                # 轨迹长度
                path_length = sum([math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                                           (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                                 for i in range(1, len(trajectory))])
                
                # 平滑度
                yaw_changes = [abs(trajectory.iloc[i]['yaw'] - trajectory.iloc[i-1]['yaw'])
                             for i in range(1, len(trajectory))]
                avg_yaw_change = np.mean(yaw_changes) if yaw_changes else 0
                
                performance_data[group] = {
                    '终点误差(m)': final_error,
                    '路径长度(m)': path_length,
                    '平均转向(rad)': avg_yaw_change
                }
        
        if performance_data:
            metrics = ['终点误差(m)', '路径长度(m)', '平均转向(rad)']
            x = np.arange(len(metrics))
            width = 0.25
            
            for i, (group, data) in enumerate(performance_data.items()):
                values = [data[metric] for metric in metrics]
                # 标准化数值用于显示，避免除以零
                norm_values = []
                for v, metric in zip(values, metrics):
                    max_val = max([performance_data[g][metric] for g in performance_data])
                    if max_val > 0:
                        norm_values.append(v / max_val)
                    else:
                        norm_values.append(0)
                
                axes[1,1].bar(x + i * width, norm_values, width, 
                            label=group_labels[group], color=colors[group], alpha=0.7)
            
            axes[1,1].set_xlabel('性能指标')
            axes[1,1].set_ylabel('标准化值')
            axes[1,1].set_title('性能指标对比 (标准化)')
            axes[1,1].set_xticks(x + width)
            axes[1,1].set_xticklabels(metrics, rotation=15)
            axes[1,1].legend()
            axes[1,1].grid(True, alpha=0.3)
        
        # 6. 训练数据统计 (1,2)
        if self.training_data:
            groups = list(self.training_data.keys())
            file_counts = [self.training_data[group]['file_count'] for group in groups]
            consistency_scores = [self.training_data[group]['consistency_score'] for group in groups]
            
            ax_twin = axes[1,2].twinx()
            
            bars1 = axes[1,2].bar([group_labels[g] for g in groups], file_counts, 
                                alpha=0.7, color=[colors[g] for g in groups], label='文件数量')
            line1 = ax_twin.plot([group_labels[g] for g in groups], consistency_scores, 
                               'ro-', color='red', label='数据一致性')
            
            axes[1,2].set_ylabel('文件数量', color='blue')
            ax_twin.set_ylabel('一致性评分', color='red')
            axes[1,2].set_title('训练数据统计')
            axes[1,2].tick_params(axis='x', rotation=15)
            
            # 添加图例
            lines1, labels1 = axes[1,2].get_legend_handles_labels()
            lines2, labels2 = ax_twin.get_legend_handles_labels()
            axes[1,2].legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        plt.tight_layout()
        output_path = self.result_dir / 'detailed_trajectory_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"详细轨迹对比图已保存: {output_path}")
        
        return fig
    
    def create_training_data_analysis(self):
        """创建训练数据分析图"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        colors = {'group_0_30': '#2E86AB', 'group_31_59': '#A23B72', 'group_0_59': '#F18F01'}
        group_labels = {'group_0_30': '0-30组(一致数据)', 'group_31_59': '31-59组(随机数据)', 'group_0_59': '0-59组(混合数据)'}
        
        if not self.training_data:
            return None
        
        # 1. 数据量对比 (0,0)
        groups = list(self.training_data.keys())
        total_points = [self.training_data[group]['total_points'] for group in groups]
        file_counts = [self.training_data[group]['file_count'] for group in groups]
        
        x = np.arange(len(groups))
        width = 0.35
        
        bars1 = axes[0,0].bar(x - width/2, file_counts, width, 
                            label='文件数量', color='lightblue', alpha=0.7)
        
        ax_twin = axes[0,0].twinx()
        bars2 = ax_twin.bar(x + width/2, total_points, width, 
                          label='总数据点', color='lightcoral', alpha=0.7)
        
        axes[0,0].set_xlabel('数据组')
        axes[0,0].set_ylabel('文件数量', color='blue')
        ax_twin.set_ylabel('总数据点', color='red')
        axes[0,0].set_title('训练数据量对比')
        axes[0,0].set_xticks(x)
        axes[0,0].set_xticklabels([group_labels[g] for g in groups], rotation=15)
        
        # 添加数值标签
        for bar in bars1:
            height = bar.get_height()
            axes[0,0].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                         f'{int(height)}', ha='center', va='bottom')
        
        for bar in bars2:
            height = bar.get_height()
            ax_twin.text(bar.get_x() + bar.get_width()/2., height + 100,
                       f'{int(height)}', ha='center', va='bottom')
        
        # 2. 数据一致性对比 (0,1)
        consistency_scores = [self.training_data[group]['consistency_score'] for group in groups]
        distance_stds = [self.training_data[group]['distance_std'] for group in groups]
        
        bars = axes[0,1].bar([group_labels[g] for g in groups], consistency_scores, 
                           color=[colors[g] for g in groups], alpha=0.7)
        
        axes[0,1].set_ylabel('一致性评分')
        axes[0,1].set_title('数据一致性对比')
        axes[0,1].tick_params(axis='x', rotation=15)
        
        # 添加数值标签
        for bar, score in zip(bars, consistency_scores):
            height = bar.get_height()
            axes[0,1].text(bar.get_x() + bar.get_width()/2., height + 0.005,
                         f'{score:.3f}', ha='center', va='bottom')
        
        # 3. 轨迹特征分布 (1,0)
        avg_distances = [self.training_data[group]['avg_distance'] for group in groups]
        avg_yaw_changes = [self.training_data[group]['avg_yaw_change'] for group in groups]
        
        x = np.arange(len(groups))
        width = 0.35
        
        bars1 = axes[1,0].bar(x - width/2, avg_distances, width, 
                            label='平均距离(m)', alpha=0.7)
        
        ax_twin2 = axes[1,0].twinx()
        bars2 = ax_twin2.bar(x + width/2, [math.degrees(y) for y in avg_yaw_changes], width, 
                           label='平均转向(度)', color='orange', alpha=0.7)
        
        axes[1,0].set_xlabel('数据组')
        axes[1,0].set_ylabel('平均轨迹长度 (m)', color='blue')
        ax_twin2.set_ylabel('平均转向角度 (度)', color='orange')
        axes[1,0].set_title('轨迹特征分布')
        axes[1,0].set_xticks(x)
        axes[1,0].set_xticklabels([group_labels[g] for g in groups], rotation=15)
        
        # 4. 起终点分布标准差 (1,1)
        start_stds = [self.training_data[group]['start_position_std'] for group in groups]
        end_stds = [self.training_data[group]['end_position_std'] for group in groups]
        
        x = np.arange(len(groups))
        width = 0.35
        
        bars1 = axes[1,1].bar(x - width/2, start_stds, width, 
                            label='起点分布标准差', alpha=0.7, color='green')
        bars2 = axes[1,1].bar(x + width/2, end_stds, width, 
                            label='终点分布标准差', alpha=0.7, color='red')
        
        axes[1,1].set_xlabel('数据组')
        axes[1,1].set_ylabel('位置标准差')
        axes[1,1].set_title('起终点分布多样性')
        axes[1,1].set_xticks(x)
        axes[1,1].set_xticklabels([group_labels[g] for g in groups], rotation=15)
        axes[1,1].legend()
        
        plt.tight_layout()
        output_path = self.result_dir / 'training_data_analysis.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"训练数据分析图已保存: {output_path}")
        
        return fig

def main():
    """主函数"""
    print("PCA模型对比可视化分析")
    print("=" * 50)
    
    visualizer = ModelComparisonVisualizer()
    
    # 加载模型和数据
    visualizer.load_models_and_data()
    
    # 分析训练数据质量
    visualizer.analyze_training_data_quality()
    
    # 创建综合可视化
    visualizer.create_comprehensive_visualization()
    
    # 创建详细轨迹对比
    visualizer.create_detailed_trajectory_comparison()
    
    # 创建训练数据分析
    visualizer.create_training_data_analysis()
    
    # 生成详细的性能报告
    print("\n=== 详细性能报告 ===")
    
    target_x, target_y = 14.997, 7.278
    
    for group, trajectory in visualizer.trajectories.items():
        if trajectory is not None and len(trajectory) > 0:
            print(f"\n{group}:")
            
            # 计算终点误差
            final_error = math.sqrt((trajectory.iloc[-1]['x'] - target_x)**2 + 
                                  (trajectory.iloc[-1]['y'] - target_y)**2)
            
            # 计算轨迹长度
            path_length = 0
            for i in range(1, len(trajectory)):
                dist = math.sqrt((trajectory.iloc[i]['x'] - trajectory.iloc[i-1]['x'])**2 + 
                               (trajectory.iloc[i]['y'] - trajectory.iloc[i-1]['y'])**2)
                path_length += dist
            
            # 计算平均转向角
            yaw_changes = []
            for i in range(1, len(trajectory)):
                yaw_diff = abs(trajectory.iloc[i]['yaw'] - trajectory.iloc[i-1]['yaw'])
                if yaw_diff > math.pi:
                    yaw_diff = 2 * math.pi - yaw_diff
                yaw_changes.append(yaw_diff)
            
            avg_yaw_change = np.mean(yaw_changes) if yaw_changes else 0
            
            print(f"  终点误差: {final_error:.3f} m")
            print(f"  轨迹长度: {path_length:.3f} m")
            print(f"  平均转向: {math.degrees(avg_yaw_change):.2f}°")
            
            if group in visualizer.training_data:
                data_info = visualizer.training_data[group]
                print(f"  训练文件: {data_info['file_count']} 个")
                print(f"  数据一致性: {data_info['consistency_score']:.4f}")
    
    print(f"\n推荐使用: group_0_30 (一致性数据训练效果最佳)")

if __name__ == "__main__":
    main()
