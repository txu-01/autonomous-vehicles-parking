"""
数据质量分析工具 - 评估是否需要更多训练数据
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob
import os

def analyze_data_diversity():
    """分析数据多样性，判断是否需要更多数据"""
    
    csv_folder = r"e:\my_project V4(1)\my_project\car_path"
    csv_files = glob.glob(os.path.join(csv_folder, "car_path_*.csv"))
    
    print("📊 数据多样性分析")
    print("=" * 50)
    
    all_data = []
    scenario_stats = {
        'forward_driving': 0,
        'reverse_driving': 0, 
        'left_turns': 0,
        'right_turns': 0,
        'straight_lines': 0,
        'complex_maneuvers': 0
    }
    
    speed_ranges = []
    yaw_changes = []
    trajectory_lengths = []
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, encoding='utf-8-sig')
            filename = os.path.basename(csv_file)
            
            # 分析轨迹特性
            key_counts = df['key'].value_counts()
            
            # 计算速度变化
            positions = df[['x', 'y']].values
            speeds = []
            for i in range(1, len(positions)):
                dist = np.linalg.norm(positions[i] - positions[i-1])
                speed = dist / 0.032  # 假设32ms采样间隔
                speeds.append(speed)
            
            if speeds:
                speed_ranges.append((min(speeds), max(speeds), np.mean(speeds)))
            
            # 计算航向角变化
            yaw_diff = np.diff(df['yaw'].values)
            yaw_changes.extend(abs(yaw_diff))
            
            # 轨迹长度
            trajectory_lengths.append(len(df))
            
            # 分析场景类型
            up_count = key_counts.get('UP', 0)
            down_count = key_counts.get('DOWN', 0) 
            left_count = key_counts.get('LEFT', 0)
            right_count = key_counts.get('RIGHT', 0)
            none_count = key_counts.get('NONE', 0)
            
            scenario_stats['forward_driving'] += up_count
            scenario_stats['reverse_driving'] += down_count
            scenario_stats['left_turns'] += left_count
            scenario_stats['right_turns'] += right_count
            scenario_stats['straight_lines'] += none_count
            
            # 复杂机动判断
            if len(set(df['key'])) > 3:
                scenario_stats['complex_maneuvers'] += 1
            
            print(f"{filename}: UP={up_count}, DOWN={down_count}, LEFT={left_count}, RIGHT={right_count}, NONE={none_count}")
            
        except Exception as e:
            print(f"分析 {csv_file} 时出错: {e}")
    
    # 总体统计
    print(f"\n🎯 场景覆盖分析:")
    total_actions = sum(scenario_stats.values()) - scenario_stats['complex_maneuvers']
    for scenario, count in scenario_stats.items():
        if scenario != 'complex_maneuvers':
            percentage = (count / total_actions * 100) if total_actions > 0 else 0
            print(f"   {scenario}: {count} ({percentage:.1f}%)")
        else:
            print(f"   复杂机动轨迹数: {count}")
    
    # 速度分析
    if speed_ranges:
        min_speeds = [sr[0] for sr in speed_ranges]
        max_speeds = [sr[1] for sr in speed_ranges]
        avg_speeds = [sr[2] for sr in speed_ranges]
        
        print(f"\n🚗 速度范围分析:")
        print(f"   最低速度: {min(min_speeds):.2f} m/s")
        print(f"   最高速度: {max(max_speeds):.2f} m/s")
        print(f"   平均速度: {np.mean(avg_speeds):.2f} m/s")
        print(f"   速度变化范围: {max(max_speeds) - min(min_speeds):.2f} m/s")
    
    # 转向分析
    if yaw_changes:
        print(f"\n🔄 转向分析:")
        print(f"   最大转向变化: {max(yaw_changes):.3f} rad")
        print(f"   平均转向变化: {np.mean(yaw_changes):.3f} rad")
        print(f"   转向变化标准差: {np.std(yaw_changes):.3f} rad")
    
    # 轨迹长度分析
    print(f"\n📏 轨迹长度分析:")
    print(f"   最短轨迹: {min(trajectory_lengths)} 点")
    print(f"   最长轨迹: {max(trajectory_lengths)} 点")
    print(f"   平均轨迹长度: {np.mean(trajectory_lengths):.1f} 点")
    print(f"   轨迹长度标准差: {np.std(trajectory_lengths):.1f} 点")
    
    return analyze_coverage_gaps(scenario_stats, speed_ranges, yaw_changes, trajectory_lengths)

def analyze_coverage_gaps(scenario_stats, speed_ranges, yaw_changes, trajectory_lengths):
    """分析覆盖缺口，判断是否需要更多数据"""
    
    print(f"\n🔍 数据覆盖缺口分析:")
    needs_more_data = False
    recommendations = []
    
    # 1. 场景平衡性检查
    total_actions = sum(scenario_stats.values()) - scenario_stats['complex_maneuvers']
    forward_ratio = scenario_stats['forward_driving'] / total_actions if total_actions > 0 else 0
    reverse_ratio = scenario_stats['reverse_driving'] / total_actions if total_actions > 0 else 0
    
    if reverse_ratio < 0.1:  # 倒车场景少于10%
        print("   ⚠️  倒车场景数据不足 (<10%)")
        recommendations.append("增加更多倒车停车轨迹")
        needs_more_data = True
    
    if scenario_stats['complex_maneuvers'] < 5:  # 复杂机动少于5条
        print("   ⚠️  复杂机动场景不足 (<5条轨迹)")
        recommendations.append("增加更多包含多种操作组合的轨迹")
        needs_more_data = True
    
    # 2. 速度范围检查
    if speed_ranges:
        max_speed = max([sr[1] for sr in speed_ranges])
        min_speed = min([sr[0] for sr in speed_ranges])
        
        if max_speed < 3.0:  # 最高速度低于3m/s
            print("   ⚠️  高速场景数据不足 (最高速度<3m/s)")
            recommendations.append("增加更高速度的驾驶轨迹")
            needs_more_data = True
        
        if min_speed > 0.1:  # 缺少低速精细操作
            print("   ⚠️  低速精细操作数据不足")
            recommendations.append("增加更多低速停车入位轨迹")
            needs_more_data = True
    
    # 3. 轨迹长度检查
    avg_length = np.mean(trajectory_lengths)
    if avg_length < 200:  # 平均轨迹长度太短
        print("   ⚠️  轨迹长度偏短，可能缺少长距离规划")
        recommendations.append("增加更长距离的停车轨迹")
        needs_more_data = True
    
    # 4. 转向多样性检查
    if yaw_changes:
        max_turn = max(yaw_changes)
        if max_turn < 1.0:  # 最大转向角小于1弧度
            print("   ⚠️  大角度转向数据不足")
            recommendations.append("增加更多大角度转向和掉头轨迹")
            needs_more_data = True
    
    return needs_more_data, recommendations

def provide_data_recommendations():
    """提供数据增强建议"""
    
    needs_more_data, recommendations = analyze_data_diversity()
    
    print(f"\n💡 数据增强建议:")
    print("=" * 50)
    
    if not needs_more_data:
        print("✅ 当前数据覆盖较为全面，无需立即增加数据")
        print("🎯 可以考虑优化模型参数或特征工程")
    else:
        print("📈 建议增加以下类型的数据:")
        for i, rec in enumerate(recommendations, 1):
            print(f"   {i}. {rec}")
        
        print(f"\n🎯 具体建议:")
        print("   • 目标数据量: 再增加10-20条轨迹")
        print("   • 重点场景: 倒车入库、垂直停车、斜向停车")
        print("   • 特殊情况: 窄空间停车、多次调整的复杂停车")
        print("   • 速度范围: 包含0.05-4.0 m/s的全速度范围")
    
    print(f"\n🔄 当前数据优化建议:")
    print("   • 数据清洗: 移除异常点和不合理的轨迹段")
    print("   • 数据增强: 对现有轨迹进行小幅度变换")
    print("   • 特征工程: 添加历史信息和趋势特征")
    print("   • 模型改进: 尝试序列模型(LSTM)或更复杂的集成方法")

if __name__ == "__main__":
    provide_data_recommendations()
