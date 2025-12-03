"""
停车轨迹学习器使用示例
这个文件展示如何使用ParkingTrajectoryLearner来学习和生成停车轨迹
"""
from parking_trajectory_learner import ParkingTrajectoryLearner
import os
import math

def quick_demo():
    """快速演示 - 学习现有轨迹并生成新轨迹"""
    
    # 1. 设定起点（基于你的CSV数据第一行）
    start_point = (-13.0472, -7.45975, 0.0)  # 使用实际car_path_0.csv的第一行数据
    print(f"设定起点: {start_point}")
    
    # 2. 创建学习器
    learner = ParkingTrajectoryLearner(start_point)
    
    # 3. 指定CSV文件夹路径
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    
    # 检查路径是否存在
    if not os.path.exists(csv_folder):
        print(f"❌ CSV文件夹不存在: {csv_folder}")
        return
    
    # 检查有多少个CSV文件
    import glob
    csv_files = glob.glob(os.path.join(csv_folder, "car_path_*.csv"))
    print(f"📁 发现 {len(csv_files)} 个轨迹文件 (car_path_0.csv 到 car_path_{len(csv_files)-1}.csv)")
    
    try:
        # 4. 训练模型
        print("\n🚀 开始训练模型...")
        learner.train_model(csv_folder)
        print("✅ 模型训练完成!")
        
        # 5. 生成新的停车轨迹
        # 根据你的CSV数据范围，选择合理的目标停车位
        # X范围: 约-13到3, Y范围: 约-7到10
        target_parking_spot = (2.85, 6.5, 1.6)  # (x, y, yaw) 
        
        print(f"\n🎯 生成到目标停车位 {target_parking_spot} 的轨迹...")
        optimal_trajectory = learner.generate_optimal_trajectory(target_parking_spot, max_steps=150)
        
        # 6. 保存结果
        if optimal_trajectory:
            output_file = "generated_optimal_parking_trajectory.csv"
            learner.save_trajectory_to_csv(optimal_trajectory, output_file)
            
            print(f"✅ 成功生成包含 {len(optimal_trajectory)} 个点的轨迹")
            print(f"📁 轨迹已保存到: {output_file}")
            
            # 显示轨迹统计
            print(f"\n📊 轨迹统计:")
            print(f"   起始位置: ({optimal_trajectory[0]['x']:.2f}, {optimal_trajectory[0]['y']:.2f})")
            print(f"   结束位置: ({optimal_trajectory[-1]['x']:.2f}, {optimal_trajectory[-1]['y']:.2f})")
            print(f"   最大速度: {max(abs(p['velocity']) for p in optimal_trajectory):.2f} m/s")
            
            # 计算轨迹长度
            total_length = 0
            for i in range(1, len(optimal_trajectory)):
                dx = optimal_trajectory[i]['x'] - optimal_trajectory[i-1]['x']
                dy = optimal_trajectory[i]['y'] - optimal_trajectory[i-1]['y']
                total_length += math.sqrt(dx*dx + dy*dy)
            print(f"   轨迹总长度: {total_length:.2f} m")
            
            print(f"\n💡 提示: 您可以将此文件用于:")
            print(f"   - pp_controller: 修改 CSV_PATH 指向 {output_file}")
            print(f"   - auto_follow_csv: 修改 CSV_FILE 指向 {output_file}")
            
        else:
            print("❌ 轨迹生成失败")
            
    except Exception as e:
        print(f"❌ 出现错误: {e}")
        import traceback
        traceback.print_exc()

def custom_target_demo():
    """自定义目标位置演示"""
    start_point = (-13.0, -7.5, 0.0)
    learner = ParkingTrajectoryLearner(start_point)
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    
    try:
        # 训练模型
        print("🚀 训练模型中...")
        learner.train_model(csv_folder)
        
        # 让用户输入自定义目标
        print("\n🎯 请输入目标停车位坐标:")
        target_x = float(input("目标X坐标: "))
        target_y = float(input("目标Y坐标: "))
        target_yaw = float(input("目标朝向(弧度): "))
        
        target_spot = (target_x, target_y, target_yaw)
        print(f"生成到 {target_spot} 的轨迹...")
        
        trajectory = learner.generate_optimal_trajectory(target_spot)
        
        if trajectory:
            filename = f"custom_trajectory_{target_x:.1f}_{target_y:.1f}.csv"
            learner.save_trajectory_to_csv(trajectory, filename)
            print(f"✅ 自定义轨迹已保存到: {filename}")
        
    except Exception as e:
        print(f"❌ 出现错误: {e}")

def analyze_existing_trajectories():
    """分析现有轨迹的统计信息"""
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    
    print("📊 分析现有轨迹数据...")
    
    import glob
    import pandas as pd
    
    csv_files = glob.glob(os.path.join(csv_folder, "car_path_*.csv"))
    csv_files.sort()  # 按文件名排序
    
    print(f"发现 {len(csv_files)} 个轨迹文件\n")
    
    all_x_min, all_x_max = float('inf'), float('-inf')
    all_y_min, all_y_max = float('inf'), float('-inf')
    total_points = 0
    total_length = 0.0
    
    for i, csv_file in enumerate(csv_files):
        try:
            df = pd.read_csv(csv_file, encoding='utf-8-sig')
            filename = os.path.basename(csv_file)
            
            print(f"📄 {filename}:")
            print(f"   点数: {len(df)}")
            print(f"   X范围: {df['x'].min():.2f} ~ {df['x'].max():.2f}")
            print(f"   Y范围: {df['y'].min():.2f} ~ {df['y'].max():.2f}")
            print(f"   起点: ({df.iloc[0]['x']:.2f}, {df.iloc[0]['y']:.2f}, {df.iloc[0]['yaw']:.2f})")
            print(f"   终点: ({df.iloc[-1]['x']:.2f}, {df.iloc[-1]['y']:.2f}, {df.iloc[-1]['yaw']:.2f})")
            
            # 计算轨迹长度
            traj_length = 0
            for j in range(1, len(df)):
                dx = df.iloc[j]['x'] - df.iloc[j-1]['x']
                dy = df.iloc[j]['y'] - df.iloc[j-1]['y']
                traj_length += math.sqrt(dx*dx + dy*dy)
            print(f"   总长度: {traj_length:.2f} m")
            
            # 统计控制键分布
            key_counts = df['key'].value_counts()
            print(f"   控制键分布: {dict(key_counts)}")
            
            # 更新全局统计
            all_x_min = min(all_x_min, df['x'].min())
            all_x_max = max(all_x_max, df['x'].max())
            all_y_min = min(all_y_min, df['y'].min())
            all_y_max = max(all_y_max, df['y'].max())
            total_points += len(df)
            total_length += traj_length
            
            print()
            
        except Exception as e:
            print(f"   ❌ 分析 {csv_file} 时出错: {e}\n")
    
    # 显示总体统计
    print("=" * 50)
    print("🌍 总体统计:")
    print(f"   总文件数: {len(csv_files)}")
    print(f"   总轨迹点数: {total_points}")
    print(f"   总轨迹长度: {total_length:.2f} m")
    print(f"   平均每条轨迹点数: {total_points/len(csv_files) if csv_files else 0:.1f}")
    print(f"   平均每条轨迹长度: {total_length/len(csv_files) if csv_files else 0:.2f} m")
    print(f"   X坐标范围: {all_x_min:.2f} ~ {all_x_max:.2f}")
    print(f"   Y坐标范围: {all_y_min:.2f} ~ {all_y_max:.2f}")
    print(f"   场地大小: {all_x_max - all_x_min:.2f} x {all_y_max - all_y_min:.2f} m")
    
    # 建议的起点和目标位置
    print(f"\n💡 建议设置:")
    print(f"   推荐起点: ({all_x_min + 0.5:.1f}, {all_y_min + 0.5:.1f}, 0.0)")
    print(f"   推荐目标区域: X: {all_x_max - 3:.1f} ~ {all_x_max:.1f}, Y: {all_y_max - 3:.1f} ~ {all_y_max:.1f}")

if __name__ == "__main__":
    print("🚗 停车轨迹学习器演示")
    print("=" * 50)
    
    while True:
        print("\n请选择操作:")
        print("1. 快速演示 (推荐)")
        print("2. 自定义目标位置")
        print("3. 分析现有轨迹数据")
        print("4. 退出")
        
        choice = input("\n请输入选择 (1-4): ").strip()
        
        if choice == "1":
            quick_demo()
        elif choice == "2":
            custom_target_demo()
        elif choice == "3":
            analyze_existing_trajectories()
        elif choice == "4":
            print("👋 再见!")
            break
        else:
            print("❌ 无效选择，请重试")
