
# 使用真实目标的测试脚本
import sys
import os
sys.path.append(os.path.dirname(__file__))

from parking_trajectory_learner import ParkingTrajectoryLearner
from recommended_config import RECOMMENDED_START_POINT, RECOMMENDED_TARGETS

def test_with_realistic_targets():
    print("🎯 使用基于真实数据分析的目标进行测试")
    
    # 使用推荐的起点
    learner = ParkingTrajectoryLearner(RECOMMENDED_START_POINT)
    
    # 训练模型
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    learner.train_model(csv_folder)
    
    # 测试每个推荐目标
    for i, target in enumerate(RECOMMENDED_TARGETS):
        print(f"\n测试目标 {i+1}: {target}")
        trajectory = learner.generate_optimal_trajectory(target, max_steps=200)
        
        if trajectory and len(trajectory) > 5:
            output_file = f"realistic_trajectory_{i+1}.csv"
            learner.save_trajectory_to_csv(trajectory, output_file)
            print(f"✅ 生成成功: {len(trajectory)} 个点, 保存到 {output_file}")
        else:
            print("❌ 生成失败")

if __name__ == "__main__":
    test_with_realistic_targets()
