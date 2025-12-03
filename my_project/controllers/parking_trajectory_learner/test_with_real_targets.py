"""
使用基于真实数据分析的目标位置测试轨迹生成
"""
from parking_trajectory_learner import ParkingTrajectoryLearner

def test_with_realistic_targets():
    print("🎯 使用基于真实数据分析的目标进行测试")
    print("=" * 60)
    
    # 基于16条轨迹分析的推荐起点
    RECOMMENDED_START_POINT = (-13.047209581322415, -7.459753856390134, 4.743395397554375e-05)
    
    # 基于轨迹终点聚类分析的推荐目标停车位
    RECOMMENDED_TARGETS = [
        (3.0385197580674044, 6.613022369038998, 1.5427223259085145),   # 目标1
        (3.1320101058563945, 9.745754090236652, 1.6189987318347627),   # 目标2
        (14.864705203306064, 6.64822583614752, 1.5540391573981065),    # 目标3
        (8.950203478384541, 6.807990657122945, 1.7083971015026038),    # 目标4
        (9.226020588442928, 9.783972723165652, 1.644751902475894)      # 目标5
    ]
    
    print(f"推荐起点: {RECOMMENDED_START_POINT}")
    print(f"发现 {len(RECOMMENDED_TARGETS)} 个推荐停车目标")
    
    # 使用推荐的起点创建学习器
    learner = ParkingTrajectoryLearner(RECOMMENDED_START_POINT)
    
    # 训练模型
    print(f"\n🚀 开始训练模型...")
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    try:
        learner.train_model(csv_folder)
        print("✅ 模型训练完成")
    except Exception as e:
        print(f"❌ 模型训练失败: {e}")
        return
    
    # 测试每个推荐目标
    successful_trajectories = 0
    
    for i, target in enumerate(RECOMMENDED_TARGETS):
        print(f"\n--- 测试目标 {i+1}/{len(RECOMMENDED_TARGETS)} ---")
        print(f"目标位置: ({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f})")
        
        try:
            # 计算从起点到目标的直线距离
            distance = ((target[0] - RECOMMENDED_START_POINT[0])**2 + 
                       (target[1] - RECOMMENDED_START_POINT[1])**2)**0.5
            print(f"直线距离: {distance:.2f}m")
            
            trajectory = learner.generate_optimal_trajectory(target, max_steps=300)
            
            if trajectory and len(trajectory) > 10:
                output_file = f"realistic_trajectory_{i+1}.csv"
                learner.save_trajectory_to_csv(trajectory, output_file)
                
                # 验证轨迹质量
                final_x, final_y = trajectory[-1]['x'], trajectory[-1]['y']
                final_distance = ((target[0] - final_x)**2 + (target[1] - final_y)**2)**0.5
                
                print(f"✅ 生成成功:")
                print(f"   轨迹点数: {len(trajectory)}")
                print(f"   最终位置: ({final_x:.2f}, {final_y:.2f})")
                print(f"   目标偏差: {final_distance:.2f}m")
                print(f"   保存到: {output_file}")
                
                successful_trajectories += 1
            else:
                print("❌ 轨迹生成失败或太短")
                
        except Exception as e:
            print(f"❌ 生成目标 {i+1} 时出错: {e}")
    
    print(f"\n🎉 测试完成!")
    print(f"成功生成轨迹: {successful_trajectories}/{len(RECOMMENDED_TARGETS)}")
    
    if successful_trajectories > 0:
        print(f"\n💡 生成的轨迹文件可用于:")
        print(f"   • Webots仿真测试")
        print(f"   • pp_controller控制器")
        print(f"   • auto_follow_csv控制器")
    else:
        print(f"\n⚠️  没有成功生成轨迹，可能需要:")
        print(f"   • 检查目标位置是否合理")
        print(f"   • 调整模型参数")
        print(f"   • 增加更多训练数据")

if __name__ == "__main__":
    test_with_realistic_targets()
