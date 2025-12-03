#!/usr/bin/env python3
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
