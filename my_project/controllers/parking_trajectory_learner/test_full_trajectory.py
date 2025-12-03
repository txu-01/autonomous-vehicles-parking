"""
测试完整轨迹生成
"""
import sys
import os
sys.path.append(os.path.dirname(__file__))

from parking_trajectory_learner import ParkingTrajectoryLearner
import pandas as pd
import math

def test_generate_full_trajectory():
    """测试生成完整轨迹"""
    
    print("🚗 测试完整轨迹生成")
    print("=" * 50)
    
    # 使用您CSV数据的实际起点
    start_point = (-13.0472, -7.45975, 0.0)
    print(f"起点: {start_point}")
    
    # 创建学习器
    learner = ParkingTrajectoryLearner(start_point)
    
    # 训练模型
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    print(f"训练模型...")
    
    try:
        learner.train_model(csv_folder)
        print("✅ 模型训练完成")
        
        # 生成轨迹到一个合理的目标点
        target_spot = (2.0, 6.0, 1.5)
        print(f"目标点: {target_spot}")
        
        # 生成轨迹
        trajectory = learner.generate_optimal_trajectory(target_spot, max_steps=100)
        
        if trajectory and len(trajectory) > 1:
            print(f"✅ 生成了 {len(trajectory)} 个轨迹点")
            
            # 显示前几个点
            print(f"\n前5个轨迹点:")
            for i in range(min(5, len(trajectory))):
                p = trajectory[i]
                print(f"  点 {i}: x={p['x']:.3f}, y={p['y']:.3f}, yaw={p['yaw']:.3f}, v={p['velocity']:.3f}")
            
            # 保存为标准格式
            print(f"\n保存轨迹...")
            learner.save_trajectory_to_csv(trajectory, "test_full_trajectory.csv")
            
            # 验证保存的文件
            df = pd.read_csv("test_full_trajectory.csv")
            print(f"✅ CSV文件包含 {len(df)} 行数据")
            print(f"列名: {list(df.columns)}")
            
            # 显示key值分布
            key_counts = df['key'].value_counts()
            print(f"Key值分布: {dict(key_counts)}")
            
            # 显示轨迹统计
            print(f"\n📊 轨迹统计:")
            print(f"   X范围: {df['x'].min():.2f} ~ {df['x'].max():.2f}")
            print(f"   Y范围: {df['y'].min():.2f} ~ {df['y'].max():.2f}")
            print(f"   起点: ({df.iloc[0]['x']:.2f}, {df.iloc[0]['y']:.2f})")
            print(f"   终点: ({df.iloc[-1]['x']:.2f}, {df.iloc[-1]['y']:.2f})")
            
            return True
            
        else:
            print("❌ 轨迹生成失败或为空")
            return False
            
    except Exception as e:
        print(f"❌ 出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def compare_with_original():
    """与原始CSV格式对比"""
    print("\n🔍 与原始CSV格式对比")
    print("=" * 50)
    
    # 读取原始文件
    original_file = r"e:\my_project V4(1)\my_project\car_path\car_path_0.csv"
    if os.path.exists(original_file):
        df_orig = pd.read_csv(original_file, encoding='utf-8-sig')
        print(f"原始文件 {os.path.basename(original_file)}:")
        print(f"   行数: {len(df_orig)}")
        print(f"   列: {list(df_orig.columns)}")
        
        if 'key' in df_orig.columns:
            key_counts_orig = df_orig['key'].value_counts()
            print(f"   Key分布: {dict(key_counts_orig)}")
        
        print(f"   前3行:")
        for i in range(min(3, len(df_orig))):
            row = df_orig.iloc[i]
            print(f"     {i}: x={row['x']:.3f}, y={row['y']:.3f}, yaw={row['yaw']:.3f}, key={row['key']}")
    
    # 读取生成的文件
    generated_file = "test_full_trajectory.csv"
    if os.path.exists(generated_file):
        df_gen = pd.read_csv(generated_file)
        print(f"\n生成文件 {generated_file}:")
        print(f"   行数: {len(df_gen)}")
        print(f"   列: {list(df_gen.columns)}")
        
        if 'key' in df_gen.columns:
            key_counts_gen = df_gen['key'].value_counts()
            print(f"   Key分布: {dict(key_counts_gen)}")
        
        print(f"   前3行:")
        for i in range(min(3, len(df_gen))):
            row = df_gen.iloc[i]
            print(f"     {i}: x={row['x']:.3f}, y={row['y']:.3f}, yaw={row['yaw']:.3f}, key={row['key']}")

if __name__ == "__main__":
    success = test_generate_full_trajectory()
    if success:
        compare_with_original()
    else:
        print("❌ 轨迹生成测试失败")
