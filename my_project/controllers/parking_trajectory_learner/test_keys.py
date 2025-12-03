"""
测试脚本 - 重新生成带正确key值的轨迹
"""
from parking_trajectory_learner import ParkingTrajectoryLearner
import os

def test_key_generation():
    """测试生成带正确key值的轨迹"""
    
    print("🧪 测试key值生成...")
    
    # 设定起点
    start_point = (-13.0472, -7.45975, 0.0)
    
    # 创建学习器
    learner = ParkingTrajectoryLearner(start_point)
    
    # 训练模型
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    
    try:
        print("🚀 训练模型...")
        learner.train_model(csv_folder)
        
        # 生成测试轨迹
        target_spot = (2.85, 6.5, 1.6)
        print(f"🎯 生成到目标 {target_spot} 的轨迹...")
        
        trajectory = learner.generate_optimal_trajectory(target_spot, max_steps=100)
        
        if trajectory:
            # 保存新轨迹
            output_file = "test_trajectory_with_keys.csv"
            learner.save_trajectory_to_csv(trajectory, output_file)
            
            print(f"✅ 轨迹已保存到: {output_file}")
            
            # 分析key值分布
            key_counts = {}
            for point in trajectory:
                velocity = point['velocity']
                steering = point['steering_angular_velocity']
                key = learner._determine_key(velocity, steering)
                key_counts[key] = key_counts.get(key, 0) + 1
            
            print(f"\n📊 生成轨迹的key分布:")
            total_points = len(trajectory)
            for key, count in sorted(key_counts.items()):
                percentage = (count / total_points) * 100
                print(f"   {key}: {count} 次 ({percentage:.1f}%)")
            
            # 显示前几个点的详细信息
            print(f"\n🔍 前10个点的详细信息:")
            print("步数 | 速度   | 转向率 | Key")
            print("-" * 30)
            for i in range(min(10, len(trajectory))):
                point = trajectory[i]
                key = learner._determine_key(point['velocity'], point['steering_angular_velocity'])
                print(f"{i:3d}  | {point['velocity']:6.2f} | {point['steering_angular_velocity']:6.2f} | {key}")
            
        else:
            print("❌ 轨迹生成失败")
            
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_key_generation()
