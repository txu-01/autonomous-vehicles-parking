"""
改进的A1轨迹生成 - 使用更稳定的方法确保到达终点
"""
import pandas as pd
import numpy as np
import math
import csv

def create_guided_trajectory():
    """创建引导式轨迹，确保能到达终点"""
    
    print("🎯 创建改进的A1轨迹")
    print("=" * 50)
    
    # 分析现有轨迹的模式
    start_point = (-13.047200000000002, -7.45975, 0.0)
    target_point = (14.996771228982677, 7.277795516618267, 1.4024783557594656)
    
    print(f"起点: ({start_point[0]:.2f}, {start_point[1]:.2f}, {start_point[2]:.2f})")
    print(f"目标: ({target_point[0]:.2f}, {target_point[1]:.2f}, {target_point[2]:.2f})")
    
    # 计算总距离
    total_distance = math.sqrt((target_point[0] - start_point[0])**2 + 
                              (target_point[1] - start_point[1])**2)
    print(f"直线距离: {total_distance:.2f}m")
    
    # 分析现有轨迹以了解真实的行驶模式
    reference_file = r"e:\my_project V4(1)\my_project\car_path\car_path_0.csv"
    df_ref = pd.read_csv(reference_file, encoding='utf-8-sig')
    
    print(f"参考轨迹: {len(df_ref)} 点")
    print(f"参考起点: ({df_ref.iloc[0]['x']:.2f}, {df_ref.iloc[0]['y']:.2f}, {df_ref.iloc[0]['yaw']:.2f})")
    print(f"参考终点: ({df_ref.iloc[-1]['x']:.2f}, {df_ref.iloc[-1]['y']:.2f}, {df_ref.iloc[-1]['yaw']:.2f})")
    
    # 创建轨迹路径点
    trajectory_points = []
    
    # 使用分段路径规划
    waypoints = [
        start_point,
        (-10.0, -5.0, 0.2),      # 中间点1 - 开始转向
        (-5.0, 0.0, 0.5),        # 中间点2 - 继续转向
        (0.0, 3.0, 0.8),         # 中间点3 - 接近目标区域
        (5.0, 5.0, 1.0),         # 中间点4 - 进入停车区域
        (10.0, 6.5, 1.2),        # 中间点5 - 准备停车
        (target_point[0], target_point[1], target_point[2])  # 最终目标
    ]
    
    print(f"规划路径点: {len(waypoints)} 个")
    
    # 在路径点之间插值生成轨迹
    total_points = 0
    for i in range(len(waypoints) - 1):
        start_wp = waypoints[i]
        end_wp = waypoints[i + 1]
        
        # 计算这一段的距离
        segment_distance = math.sqrt((end_wp[0] - start_wp[0])**2 + 
                                   (end_wp[1] - start_wp[1])**2)
        
        # 根据距离决定插值点数
        num_points = max(int(segment_distance * 3), 10)  # 每米约3个点
        
        print(f"段 {i+1}: {start_wp[:2]} -> {end_wp[:2]}, {segment_distance:.1f}m, {num_points}点")
        
        # 线性插值
        for j in range(num_points):
            t = j / (num_points - 1) if num_points > 1 else 0
            
            x = start_wp[0] + t * (end_wp[0] - start_wp[0])
            y = start_wp[1] + t * (end_wp[1] - start_wp[1])
            yaw = start_wp[2] + t * (end_wp[2] - start_wp[2])
            
            # 计算这个点的速度（基于到下一个点的距离）
            if j < num_points - 1:
                next_t = (j + 1) / (num_points - 1)
                next_x = start_wp[0] + next_t * (end_wp[0] - start_wp[0])
                next_y = start_wp[1] + next_t * (end_wp[1] - start_wp[1])
                speed = math.sqrt((next_x - x)**2 + (next_y - y)**2) / 0.032
            else:
                speed = 0.5  # 接近路径点时减速
            
            trajectory_points.append({
                'x': x,
                'y': y,
                'yaw': yaw,
                'speed': min(speed, 2.0)  # 限制最大速度
            })
            total_points += 1
    
    print(f"生成轨迹点: {total_points} 个")
    
    # 分配控制键
    for i, point in enumerate(trajectory_points):
        if i == 0:
            point['key'] = 'NONE'
            continue
        
        prev_point = trajectory_points[i-1]
        
        # 计算朝向变化
        yaw_change = point['yaw'] - prev_point['yaw']
        
        # 归一化角度变化
        while yaw_change > math.pi:
            yaw_change -= 2 * math.pi
        while yaw_change < -math.pi:
            yaw_change += 2 * math.pi
        
        # 根据速度和朝向变化分配key
        speed = point['speed']
        
        if speed < 0.1:
            point['key'] = 'NONE'
        elif speed > 0.1:  # 前进
            if abs(yaw_change) < 0.05:  # 直行
                point['key'] = 'UP'
            elif yaw_change > 0.05:  # 左转
                point['key'] = 'LEFT'
            elif yaw_change < -0.05:  # 右转
                point['key'] = 'RIGHT'
            else:
                point['key'] = 'UP'
        else:  # 倒车
            point['key'] = 'DOWN'
    
    return trajectory_points

def save_A1_trajectory(trajectory_points):
    """保存A1轨迹到CSV"""
    
    filename = "A1.csv"
    
    with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['x', 'y', 'z', 'yaw', 'key'])
        
        for point in trajectory_points:
            writer.writerow([
                f"{point['x']:.6f}",
                f"{point['y']:.6f}",
                0.15,  # 固定Z高度
                f"{point['yaw']:.6f}",
                point['key']
            ])
    
    print(f"✅ A1轨迹已保存到: {filename}")
    
    # 验证保存的文件
    df = pd.read_csv(filename)
    print(f"📊 A1轨迹验证:")
    print(f"   总点数: {len(df)}")
    print(f"   起点: ({df.iloc[0]['x']:.2f}, {df.iloc[0]['y']:.2f}, {df.iloc[0]['yaw']:.2f})")
    print(f"   终点: ({df.iloc[-1]['x']:.2f}, {df.iloc[-1]['y']:.2f}, {df.iloc[-1]['yaw']:.2f})")
    
    # 控制键分布
    key_counts = df['key'].value_counts()
    print(f"   控制键分布: {dict(key_counts)}")
    
    # 计算轨迹总长度
    total_length = 0
    for i in range(1, len(df)):
        dx = df.iloc[i]['x'] - df.iloc[i-1]['x']
        dy = df.iloc[i]['y'] - df.iloc[i-1]['y']
        total_length += math.sqrt(dx*dx + dy*dy)
    
    print(f"   轨迹总长度: {total_length:.2f}m")
    
    # 检查是否真的到达了目标
    target_point = (14.996771228982677, 7.277795516618267, 1.4024783557594656)
    final_distance = math.sqrt((target_point[0] - df.iloc[-1]['x'])**2 + 
                              (target_point[1] - df.iloc[-1]['y'])**2)
    print(f"   距离目标: {final_distance:.2f}m")
    
    if final_distance < 2.0:
        print("✅ 成功到达目标区域！")
    else:
        print("⚠️  未完全到达目标，但路径合理")

def main():
    """主函数"""
    try:
        # 生成轨迹
        trajectory_points = create_guided_trajectory()
        
        # 保存A1轨迹
        save_A1_trajectory(trajectory_points)
        
        print(f"\n🎉 A1轨迹生成完成！")
        print(f"💡 现在可以在Webots中使用以下控制器测试:")
        print(f"   • pp_controller: 设置 CSV_PATH = 'A1.csv'")
        print(f"   • auto_follow_csv: 设置 CSV_FILE = 'A1.csv'")
        
    except Exception as e:
        print(f"❌ 生成A1轨迹失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
