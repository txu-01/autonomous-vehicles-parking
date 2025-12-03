#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据充分性分析脚本
分析当前训练数据的充分性，并提供数据增强建议
"""

import pandas as pd
import numpy as np
import math
import os
from pathlib import Path
import matplotlib.pyplot as plt
from collections import defaultdict

def analyze_current_data():
    """分析当前数据的特征分布"""
    print("=== 当前数据分析 ===")
    
    car_path_dir = Path("my_project/car_path")
    csv_files = list(car_path_dir.glob("car_path_*.csv"))
    
    all_data = []
    trajectory_stats = []
    
    print(f"找到 {len(csv_files)} 个CSV文件")
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            print(f"  {csv_file.name}: {len(df)} 个数据点")
            
            # 轨迹统计
            if len(df) > 1:
                start_x, start_y = df.iloc[0]['x'], df.iloc[0]['y']
                end_x, end_y = df.iloc[-1]['x'], df.iloc[-1]['y']
                
                # 计算轨迹长度
                total_distance = 0
                for i in range(1, len(df)):
                    dist = math.sqrt((df.iloc[i]['x'] - df.iloc[i-1]['x'])**2 + 
                                   (df.iloc[i]['y'] - df.iloc[i-1]['y'])**2)
                    total_distance += dist
                
                # 转向角分析
                yaw_changes = []
                for i in range(1, len(df)):
                    yaw_diff = abs(df.iloc[i]['yaw'] - df.iloc[i-1]['yaw'])
                    if yaw_diff > math.pi:
                        yaw_diff = 2 * math.pi - yaw_diff
                    yaw_changes.append(yaw_diff)
                
                trajectory_stats.append({
                    'file': csv_file.name,
                    'points': len(df),
                    'start': (start_x, start_y),
                    'end': (end_x, end_y),
                    'distance': total_distance,
                    'max_yaw_change': max(yaw_changes) if yaw_changes else 0,
                    'avg_yaw_change': sum(yaw_changes) / len(yaw_changes) if yaw_changes else 0
                })
            
            all_data.append(df)
            
        except Exception as e:
            print(f"  错误读取 {csv_file}: {e}")
    
    # 合并所有数据
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"\n总数据点: {len(combined_df)}")
        
        # 分析数据分布
        print(f"X坐标范围: [{combined_df['x'].min():.3f}, {combined_df['x'].max():.3f}]")
        print(f"Y坐标范围: [{combined_df['y'].min():.3f}, {combined_df['y'].max():.3f}]")
        print(f"转向角范围: [{combined_df['yaw'].min():.3f}, {combined_df['yaw'].max():.3f}]")
        
        return combined_df, trajectory_stats
    
    return None, []

def analyze_data_diversity(df, trajectory_stats):
    """分析数据多样性"""
    print("\n=== 数据多样性分析 ===")
    
    # 起点分布分析
    start_points = [stat['start'] for stat in trajectory_stats]
    end_points = [stat['end'] for stat in trajectory_stats]
    
    # 计算起点的分布范围
    start_x_range = max([p[0] for p in start_points]) - min([p[0] for p in start_points])
    start_y_range = max([p[1] for p in start_points]) - min([p[1] for p in start_points])
    
    print(f"起点X范围: {start_x_range:.3f}m")
    print(f"起点Y范围: {start_y_range:.3f}m")
    
    # 终点分布分析
    end_x_range = max([p[0] for p in end_points]) - min([p[0] for p in end_points])
    end_y_range = max([p[1] for p in end_points]) - min([p[1] for p in end_points])
    
    print(f"终点X范围: {end_x_range:.3f}m")
    print(f"终点Y范围: {end_y_range:.3f}m")
    
    # 轨迹长度分析
    distances = [stat['distance'] for stat in trajectory_stats]
    print(f"轨迹长度范围: [{min(distances):.3f}, {max(distances):.3f}]m")
    print(f"平均轨迹长度: {sum(distances)/len(distances):.3f}m")
    
    # 转向复杂度分析
    max_yaw_changes = [stat['max_yaw_change'] for stat in trajectory_stats]
    print(f"最大转向角变化: [{min(max_yaw_changes):.3f}, {max(max_yaw_changes):.3f}] rad")
    
    # 数据充分性评估
    print(f"\n数据充分性评估:")
    print(f"  总样本数: {len(df)} (建议 >50,000)")
    print(f"  轨迹数量: {len(trajectory_stats)} (建议 >100)")
    print(f"  场景多样性: {'低' if start_x_range < 10 else '中' if start_x_range < 20 else '高'}")
    
    return {
        'total_samples': len(df),
        'num_trajectories': len(trajectory_stats),
        'scenario_diversity': start_x_range + start_y_range + end_x_range + end_y_range,
        'complexity_range': max(max_yaw_changes) - min(max_yaw_changes)
    }

def suggest_data_augmentation(stats):
    """提供数据增强建议"""
    print("\n=== 数据增强建议 ===")
    
    if stats['total_samples'] < 50000:
        print("1. 数据量不足建议:")
        print(f"   - 当前: {stats['total_samples']} 样本")
        print("   - 建议: >50,000 样本")
        print("   - 解决方案: 数据增强或收集更多真实轨迹")
    
    if stats['num_trajectories'] < 100:
        print("2. 轨迹多样性不足建议:")
        print(f"   - 当前: {stats['num_trajectories']} 条轨迹")
        print("   - 建议: >100 条轨迹")
        print("   - 解决方案: 生成不同起点终点的轨迹")
    
    if stats['scenario_diversity'] < 50:
        print("3. 场景多样性不足建议:")
        print("   - 增加不同停车场景")
        print("   - 添加不同角度的停车轨迹")
        print("   - 考虑障碍物回避场景")
    
    print("\n推荐的数据增强方法:")
    print("✓ 1. 轨迹插值增强 - 在现有轨迹点间插入更多点")
    print("✓ 2. 噪声注入 - 添加小幅随机噪声")
    print("✓ 3. 时间拉伸/压缩 - 调整轨迹的时间尺度")
    print("✓ 4. 镜像变换 - 生成左右镜像的停车轨迹")
    print("✓ 5. 旋转变换 - 旋转整个停车场景")
    print("✓ 6. 平移变换 - 平移起点和终点位置")

def create_data_augmentation_script():
    """创建数据增强脚本"""
    augmentation_script = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
停车轨迹数据增强脚本
通过多种数据增强技术扩充训练数据集
"""

import pandas as pd
import numpy as np
import math
import os
from pathlib import Path

class ParkingDataAugmentor:
    def __init__(self, input_dir="my_project/car_path", output_dir="augmented_data"):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def load_original_data(self):
        """加载原始数据"""
        csv_files = list(self.input_dir.glob("car_path_*.csv"))
        trajectories = []
        
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                trajectories.append((csv_file.name, df))
            except Exception as e:
                print(f"错误读取 {csv_file}: {e}")
                
        return trajectories
    
    def interpolate_trajectory(self, df, factor=2):
        """轨迹插值增强"""
        if len(df) < 2:
            return df
            
        new_rows = []
        for i in range(len(df) - 1):
            new_rows.append(df.iloc[i])
            
            # 插入中间点
            for j in range(1, factor):
                alpha = j / factor
                
                x_interp = df.iloc[i]['x'] * (1 - alpha) + df.iloc[i + 1]['x'] * alpha
                y_interp = df.iloc[i]['y'] * (1 - alpha) + df.iloc[i + 1]['y'] * alpha
                z_interp = df.iloc[i]['z'] * (1 - alpha) + df.iloc[i + 1]['z'] * alpha
                
                # 角度插值需要特殊处理
                yaw1, yaw2 = df.iloc[i]['yaw'], df.iloc[i + 1]['yaw']
                yaw_diff = yaw2 - yaw1
                if yaw_diff > math.pi:
                    yaw_diff -= 2 * math.pi
                elif yaw_diff < -math.pi:
                    yaw_diff += 2 * math.pi
                yaw_interp = yaw1 + alpha * yaw_diff
                
                new_row = {
                    'x': x_interp,
                    'y': y_interp, 
                    'z': z_interp,
                    'yaw': yaw_interp,
                    'key': df.iloc[i]['key']
                }
                new_rows.append(new_row)
                
        new_rows.append(df.iloc[-1])  # 添加最后一个点
        
        return pd.DataFrame(new_rows)
    
    def add_noise(self, df, noise_std=0.02):
        """添加高斯噪声"""
        df_noisy = df.copy()
        
        # 位置噪声
        df_noisy['x'] += np.random.normal(0, noise_std, len(df))
        df_noisy['y'] += np.random.normal(0, noise_std, len(df))
        
        # 角度噪声
        df_noisy['yaw'] += np.random.normal(0, noise_std * 0.1, len(df))
        
        return df_noisy
    
    def mirror_trajectory(self, df, axis='y'):
        """镜像变换"""
        df_mirror = df.copy()
        
        if axis == 'y':
            # 沿Y轴镜像
            df_mirror['x'] = -df_mirror['x']
            df_mirror['yaw'] = math.pi - df_mirror['yaw']
        elif axis == 'x':
            # 沿X轴镜像
            df_mirror['y'] = -df_mirror['y']
            df_mirror['yaw'] = -df_mirror['yaw']
            
        return df_mirror
    
    def rotate_trajectory(self, df, angle_deg):
        """旋转变换"""
        angle_rad = math.radians(angle_deg)
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
        
        df_rotated = df.copy()
        
        # 旋转位置
        x_rot = df['x'] * cos_a - df['y'] * sin_a
        y_rot = df['x'] * sin_a + df['y'] * cos_a
        
        df_rotated['x'] = x_rot
        df_rotated['y'] = y_rot
        df_rotated['yaw'] = df['yaw'] + angle_rad
        
        return df_rotated
    
    def translate_trajectory(self, df, dx=0, dy=0):
        """平移变换"""
        df_translated = df.copy()
        df_translated['x'] += dx
        df_translated['y'] += dy
        return df_translated
    
    def time_stretch(self, df, factor=1.5):
        """时间拉伸/压缩"""
        if factor == 1.0:
            return df
            
        if factor > 1.0:
            # 拉伸：增加点数
            n_new = int(len(df) * factor)
            indices = np.linspace(0, len(df) - 1, n_new)
            
            new_data = []
            for idx in indices:
                i = int(idx)
                alpha = idx - i
                
                if i >= len(df) - 1:
                    new_data.append(df.iloc[-1].to_dict())
                else:
                    # 线性插值
                    row = {}
                    for col in df.columns:
                        if col == 'key':
                            row[col] = df.iloc[i][col]
                        elif col == 'yaw':
                            # 角度插值
                            yaw1, yaw2 = df.iloc[i][col], df.iloc[i + 1][col]
                            yaw_diff = yaw2 - yaw1
                            if yaw_diff > math.pi:
                                yaw_diff -= 2 * math.pi
                            elif yaw_diff < -math.pi:
                                yaw_diff += 2 * math.pi
                            row[col] = yaw1 + alpha * yaw_diff
                        else:
                            row[col] = df.iloc[i][col] * (1 - alpha) + df.iloc[i + 1][col] * alpha
                    
                    new_data.append(row)
                    
            return pd.DataFrame(new_data)
        else:
            # 压缩：减少点数
            n_new = max(2, int(len(df) * factor))
            indices = np.linspace(0, len(df) - 1, n_new, dtype=int)
            return df.iloc[indices].reset_index(drop=True)
    
    def augment_all_data(self):
        """对所有数据进行增强"""
        trajectories = self.load_original_data()
        
        print(f"开始增强 {len(trajectories)} 条原始轨迹...")
        
        augmented_count = 0
        
        for filename, df in trajectories:
            base_name = filename.replace('.csv', '')
            
            # 1. 插值增强
            df_interp = self.interpolate_trajectory(df, factor=2)
            df_interp.to_csv(self.output_dir / f"{base_name}_interp.csv", index=False)
            augmented_count += 1
            
            # 2. 噪声增强 (3个版本)
            for i in range(3):
                df_noisy = self.add_noise(df, noise_std=0.01 * (i + 1))
                df_noisy.to_csv(self.output_dir / f"{base_name}_noise_{i+1}.csv", index=False)
                augmented_count += 1
            
            # 3. 镜像增强
            df_mirror_y = self.mirror_trajectory(df, axis='y')
            df_mirror_y.to_csv(self.output_dir / f"{base_name}_mirror_y.csv", index=False)
            augmented_count += 1
            
            # 4. 旋转增强 (4个角度)
            for angle in [15, 30, -15, -30]:
                df_rotated = self.rotate_trajectory(df, angle)
                df_rotated.to_csv(self.output_dir / f"{base_name}_rot_{angle}.csv", index=False)
                augmented_count += 1
            
            # 5. 平移增强 (4个方向)
            translations = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            for i, (dx, dy) in enumerate(translations):
                df_translated = self.translate_trajectory(df, dx, dy)
                df_translated.to_csv(self.output_dir / f"{base_name}_trans_{i+1}.csv", index=False)
                augmented_count += 1
            
            # 6. 时间拉伸
            df_stretched = self.time_stretch(df, factor=1.5)
            df_stretched.to_csv(self.output_dir / f"{base_name}_stretch.csv", index=False)
            augmented_count += 1
            
            # 7. 时间压缩
            df_compressed = self.time_stretch(df, factor=0.7)
            df_compressed.to_csv(self.output_dir / f"{base_name}_compress.csv", index=False)
            augmented_count += 1
            
        print(f"数据增强完成！")
        print(f"原始轨迹: {len(trajectories)} 条")
        print(f"增强轨迹: {augmented_count} 条")
        print(f"总计轨迹: {len(trajectories) + augmented_count} 条")
        print(f"增强数据保存在: {self.output_dir}")

if __name__ == "__main__":
    augmentor = ParkingDataAugmentor()
    augmentor.augment_all_data()
'''
    
    with open("data_augmentation.py", "w", encoding="utf-8") as f:
        f.write(augmentation_script)
    
    print(f"\n数据增强脚本已生成: data_augmentation.py")

def visualize_data_distribution(df, trajectory_stats):
    """可视化数据分布"""
    try:
        import matplotlib.pyplot as plt
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 位置分布
        ax1.scatter(df['x'], df['y'], alpha=0.5, s=1)
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_title('所有轨迹点位置分布')
        ax1.grid(True)
        
        # 2. 起点终点分布
        start_points = [stat['start'] for stat in trajectory_stats]
        end_points = [stat['end'] for stat in trajectory_stats]
        
        start_x, start_y = zip(*start_points)
        end_x, end_y = zip(*end_points)
        
        ax2.scatter(start_x, start_y, c='green', label='起点', s=50, alpha=0.7)
        ax2.scatter(end_x, end_y, c='red', label='终点', s=50, alpha=0.7)
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title('起点终点分布')
        ax2.legend()
        ax2.grid(True)
        
        # 3. 转向角分布
        ax3.hist(df['yaw'], bins=50, alpha=0.7)
        ax3.set_xlabel('转向角 (rad)')
        ax3.set_ylabel('频次')
        ax3.set_title('转向角分布')
        ax3.grid(True)
        
        # 4. 轨迹长度分布
        distances = [stat['distance'] for stat in trajectory_stats]
        ax4.hist(distances, bins=20, alpha=0.7)
        ax4.set_xlabel('轨迹长度 (m)')
        ax4.set_ylabel('频次')
        ax4.set_title('轨迹长度分布')
        ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig('data_distribution_analysis.png', dpi=300, bbox_inches='tight')
        print(f"\n数据分布图已保存: data_distribution_analysis.png")
        
    except ImportError:
        print("\nmatplotlib未安装，跳过可视化")

def main():
    """主函数"""
    print("停车轨迹数据充分性分析")
    print("=" * 40)
    
    # 分析当前数据
    df, trajectory_stats = analyze_current_data()
    
    if df is not None and trajectory_stats:
        # 分析数据多样性
        stats = analyze_data_diversity(df, trajectory_stats)
        
        # 提供增强建议
        suggest_data_augmentation(stats)
        
        # 创建数据增强脚本
        create_data_augmentation_script()
        
        # 可视化分析
        visualize_data_distribution(df, trajectory_stats)
        
        print("\n=== 总结 ===")
        print("数据不足是影响模型性能的主要原因")
        print("建议运行数据增强脚本来扩充训练集:")
        print("python data_augmentation.py")
        
    else:
        print("未找到有效的训练数据")

if __name__ == "__main__":
    main()
