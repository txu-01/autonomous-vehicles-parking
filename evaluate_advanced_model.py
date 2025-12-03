#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级模型评估脚本
评估改进后的停车轨迹学习模型的性能
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
import math

def load_trajectory(csv_path):
    """加载轨迹文件"""
    df = pd.read_csv(csv_path)
    return df

def calculate_distance(x1, y1, x2, y2):
    """计算两点间距离"""
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def analyze_trajectory_quality(trajectory_df, target_x=14.997, target_y=7.278):
    """分析轨迹质量"""
    print("=== 轨迹质量分析 ===")
    
    # 基本信息
    total_points = len(trajectory_df)
    print(f"总轨迹点数: {total_points}")
    
    # 起点和终点
    start_x, start_y = trajectory_df.iloc[0]['x'], trajectory_df.iloc[0]['y']
    end_x, end_y = trajectory_df.iloc[-1]['x'], trajectory_df.iloc[-1]['y']
    
    print(f"起点: ({start_x:.3f}, {start_y:.3f})")
    print(f"终点: ({end_x:.3f}, {end_y:.3f})")
    print(f"目标点: ({target_x:.3f}, {target_y:.3f})")
    
    # 距离目标的误差
    final_distance_error = calculate_distance(end_x, end_y, target_x, target_y)
    print(f"最终到达误差: {final_distance_error:.3f} 米")
    
    # 轨迹总长度
    total_distance = 0
    for i in range(1, len(trajectory_df)):
        dist = calculate_distance(
            trajectory_df.iloc[i-1]['x'], trajectory_df.iloc[i-1]['y'],
            trajectory_df.iloc[i]['x'], trajectory_df.iloc[i]['y']
        )
        total_distance += dist
    
    print(f"轨迹总长度: {total_distance:.3f} 米")
    
    # 分析转向角变化
    yaw_changes = []
    for i in range(1, len(trajectory_df)):
        yaw_diff = abs(trajectory_df.iloc[i]['yaw'] - trajectory_df.iloc[i-1]['yaw'])
        # 处理角度跳变
        if yaw_diff > math.pi:
            yaw_diff = 2 * math.pi - yaw_diff
        yaw_changes.append(yaw_diff)
    
    max_yaw_change = max(yaw_changes) if yaw_changes else 0
    avg_yaw_change = sum(yaw_changes) / len(yaw_changes) if yaw_changes else 0
    
    print(f"最大转向角变化: {math.degrees(max_yaw_change):.2f}°")
    print(f"平均转向角变化: {math.degrees(avg_yaw_change):.2f}°")
    
    # 检查轨迹收敛情况
    last_10_points = trajectory_df.tail(10)
    x_variance = last_10_points['x'].var()
    y_variance = last_10_points['y'].var()
    
    print(f"最后10个点的位置方差: x={x_variance:.6f}, y={y_variance:.6f}")
    
    if x_variance < 0.01 and y_variance < 0.01:
        print("✓ 轨迹已收敛")
    else:
        print("✗ 轨迹未收敛，可能存在振荡")
    
    return {
        'total_points': total_points,
        'start': (start_x, start_y),
        'end': (end_x, end_y),
        'target': (target_x, target_y),
        'final_error': final_distance_error,
        'total_distance': total_distance,
        'max_yaw_change_deg': math.degrees(max_yaw_change),
        'avg_yaw_change_deg': math.degrees(avg_yaw_change),
        'converged': x_variance < 0.01 and y_variance < 0.01
    }

def compare_trajectories():
    """比较基础模型和高级模型的轨迹"""
    print("=== 模型对比分析 ===\n")
    
    # 加载轨迹
    basic_path = "A1.csv"
    advanced_path = "A1_advanced.csv"
    
    try:
        basic_traj = load_trajectory(basic_path)
        print("基础模型轨迹:")
        basic_stats = analyze_trajectory_quality(basic_traj)
        print()
    except FileNotFoundError:
        print("基础模型轨迹文件未找到")
        basic_stats = None
    
    try:
        advanced_traj = load_trajectory(advanced_path)
        print("高级模型轨迹:")
        advanced_stats = analyze_trajectory_quality(advanced_traj)
        print()
    except FileNotFoundError:
        print("高级模型轨迹文件未找到")
        advanced_stats = None
    
    # 对比分析
    if basic_stats and advanced_stats:
        print("=== 性能对比 ===")
        print(f"最终误差: 基础={basic_stats['final_error']:.3f}m vs 高级={advanced_stats['final_error']:.3f}m")
        print(f"轨迹长度: 基础={basic_stats['total_distance']:.3f}m vs 高级={advanced_stats['total_distance']:.3f}m")
        print(f"最大转向: 基础={basic_stats['max_yaw_change_deg']:.2f}° vs 高级={advanced_stats['max_yaw_change_deg']:.2f}°")
        print(f"收敛性: 基础={basic_stats['converged']} vs 高级={advanced_stats['converged']}")
        
        # 改进评估
        error_improvement = (basic_stats['final_error'] - advanced_stats['final_error']) / basic_stats['final_error'] * 100
        print(f"\n精度改进: {error_improvement:.1f}%")
        
        if advanced_stats['final_error'] < 0.5:
            print("✓ 高级模型达到高精度停车要求 (<0.5m)")
        else:
            print("✗ 高级模型精度仍需改进")

def visualize_trajectory():
    """可视化轨迹对比"""
    try:
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 加载轨迹数据
        try:
            basic_traj = load_trajectory("A1.csv")
            ax1.plot(basic_traj['x'], basic_traj['y'], 'b-', label='基础模型轨迹', alpha=0.7)
            ax1.scatter(basic_traj.iloc[0]['x'], basic_traj.iloc[0]['y'], 
                       color='green', s=100, label='起点', marker='o')
            ax1.scatter(basic_traj.iloc[-1]['x'], basic_traj.iloc[-1]['y'], 
                       color='red', s=100, label='终点', marker='x')
        except FileNotFoundError:
            pass
        
        try:
            advanced_traj = load_trajectory("A1_advanced.csv")
            ax1.plot(advanced_traj['x'], advanced_traj['y'], 'r-', label='高级模型轨迹', alpha=0.7)
            ax1.scatter(advanced_traj.iloc[0]['x'], advanced_traj.iloc[0]['y'], 
                       color='green', s=100, marker='o')
            ax1.scatter(advanced_traj.iloc[-1]['x'], advanced_traj.iloc[-1]['y'], 
                       color='orange', s=100, label='高级模型终点', marker='s')
        except FileNotFoundError:
            pass
        
        # 目标点
        ax1.scatter(14.997, 7.278, color='purple', s=150, label='目标点', marker='*')
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_title('轨迹对比')
        ax1.legend()
        ax1.grid(True)
        ax1.axis('equal')
        
        # 转向角分析
        try:
            advanced_traj = load_trajectory("A1_advanced.csv")
            ax2.plot(range(len(advanced_traj)), np.degrees(advanced_traj['yaw']), 'r-', label='转向角')
            ax2.set_xlabel('时间步')
            ax2.set_ylabel('转向角 (度)')
            ax2.set_title('高级模型转向角变化')
            ax2.legend()
            ax2.grid(True)
        except FileNotFoundError:
            ax2.text(0.5, 0.5, '高级模型轨迹文件未找到', ha='center', va='center', transform=ax2.transAxes)
        
        plt.tight_layout()
        plt.savefig('trajectory_comparison.png', dpi=300, bbox_inches='tight')
        print("\n轨迹对比图已保存为 trajectory_comparison.png")
        
    except ImportError:
        print("matplotlib未安装，跳过可视化")

def check_model_info():
    """检查模型信息"""
    try:
        model = joblib.load("advanced_parking_model.pkl")
        print("=== 模型信息 ===")
        print(f"模型类型: {type(model).__name__}")
        
        if hasattr(model, 'n_estimators'):
            print(f"估计器数量: {model.n_estimators}")
        if hasattr(model, 'max_depth'):
            print(f"最大深度: {model.max_depth}")
        if hasattr(model, 'learning_rate'):
            print(f"学习率: {model.learning_rate}")
            
        # 特征重要性（如果模型支持）
        if hasattr(model, 'feature_importances_'):
            feature_names = [
                'rel_x', 'rel_y', 'current_yaw', 'current_velocity', 
                'distance_to_target', 'angle_to_target', 'target_rel_angle',
                'velocity_x', 'velocity_y', 'acceleration_x', 'acceleration_y',
                'angular_velocity', 'curvature', 'path_deviation',
                'time_to_target', 'lateral_offset', 'heading_error'
            ]
            
            importances = model.feature_importances_
            print("\n特征重要性:")
            for name, importance in zip(feature_names, importances):
                print(f"  {name}: {importance:.4f}")
    
    except FileNotFoundError:
        print("高级模型文件未找到")
    except Exception as e:
        print(f"加载模型时出错: {e}")

def main():
    """主函数"""
    print("高级停车轨迹学习模型评估")
    print("=" * 40)
    
    # 检查模型信息
    check_model_info()
    print()
    
    # 比较轨迹
    compare_trajectories()
    
    # 可视化
    visualize_trajectory()
    
    # 提供改进建议
    print("\n=== 改进建议 ===")
    try:
        advanced_traj = load_trajectory("A1_advanced.csv")
        stats = analyze_trajectory_quality(advanced_traj)
        
        if stats['final_error'] > 0.5:
            print("1. 需要增加训练数据或调整模型参数")
            print("2. 考虑添加更多物理约束")
            
        if stats['max_yaw_change_deg'] > 30:
            print("3. 转向角变化过大，需要平滑处理")
            
        if not stats['converged']:
            print("4. 轨迹未收敛，需要改进终止条件")
            
    except FileNotFoundError:
        print("请先运行高级模型生成轨迹")

if __name__ == "__main__":
    main()
