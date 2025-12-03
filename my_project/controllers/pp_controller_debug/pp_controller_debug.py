"""
诊断版本的 pp_controller - 打印详细的调试信息
"""
from controller import Robot
import csv, math, os, io, statistics

TIME_STEP = 32
CSV_PATH = r"D:\文档\my_project\car_path\car_path_4.csv"

robot = Robot()

# 获取GPS
gps = robot.getDevice("gps")
if gps is None:
    print("❌ 找不到GPS")
    exit()
gps.enable(TIME_STEP)

# 获取IMU
imu = None
for name in ["inertial unit", "inertial_unit", "imu", "IMU"]:
    try:
        dev = robot.getDevice(name)
        if dev:
            dev.enable(TIME_STEP)
            imu = dev
            print(f"✅ 找到IMU: {name}")
            break
    except:
        pass

# 等待传感器
print("等待传感器就绪...")
for _ in range(50):
    robot.step(TIME_STEP)

# 读取GPS
gps_pos = gps.getValues()
print(f"\n=== 车辆当前状态 ===")
print(f"GPS位置: ({gps_pos[0]:.3f}, {gps_pos[1]:.3f}, {gps_pos[2]:.3f})")

if imu:
    rpy = imu.getRollPitchYaw()
    print(f"IMU朝向: yaw={rpy[2]:.3f} rad = {math.degrees(rpy[2]):.1f}°")
else:
    print("⚠️ 没有IMU")

# 读取CSV
print(f"\n=== CSV路径信息 ===")
data = []
with open(CSV_PATH, 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for r in reader:
        data.append((float(r['x']), float(r['y']), float(r['z']), float(r['yaw'])))

print(f"路径点数: {len(data)}")
print(f"CSV首点: ({data[0][0]:.3f}, {data[0][1]:.3f}, {data[0][2]:.3f})")
print(f"CSV尾点: ({data[-1][0]:.3f}, {data[-1][1]:.3f}, {data[-1][2]:.3f})")

# 计算到CSV首点的距离
dist_to_start = math.sqrt(
    (gps_pos[0] - data[0][0])**2 + 
    (gps_pos[1] - data[0][1])**2 +
    (gps_pos[2] - data[0][2])**2
)
print(f"\n到CSV起点的距离: {dist_to_start:.3f} m")

# 检查坐标系
xs = [p[0] for p in data]
ys = [p[1] for p in data]
zs = [p[2] for p in data]
vx = statistics.pvariance(xs)
vy = statistics.pvariance(ys)
vz = statistics.pvariance(zs)

print(f"\n=== 坐标系分析 ===")
print(f"X方差: {vx:.2f} (范围: {min(xs):.1f} ~ {max(xs):.1f})")
print(f"Y方差: {vy:.2f} (范围: {min(ys):.1f} ~ {max(ys):.1f})")
print(f"Z方差: {vz:.4f} (范围: {min(zs):.3f} ~ {max(zs):.3f})")

if vz < 0.01:
    print("✅ 确认是XY平面运动(Z几乎不变)")
else:
    print("⚠️ Z坐标也在变化,可能不是纯XY平面")

# 计算CSV路径的起点方向
dx = data[1][0] - data[0][0]
dy = data[1][1] - data[0][1]
csv_direction = math.atan2(dy, dx)
print(f"\nCSV起点前进方向: {csv_direction:.3f} rad = {math.degrees(csv_direction):.1f}°")

# 对比车辆朝向和路径方向
if imu:
    angle_diff = rpy[2] - csv_direction
    # 归一化到 [-pi, pi]
    while angle_diff > math.pi:
        angle_diff -= 2*math.pi
    while angle_diff < -math.pi:
        angle_diff += 2*math.pi
    
    print(f"\n=== 朝向匹配检查 ===")
    print(f"车辆朝向: {math.degrees(rpy[2]):.1f}°")
    print(f"路径方向: {math.degrees(csv_direction):.1f}°")
    print(f"角度差异: {math.degrees(angle_diff):.1f}°")
    
    if abs(angle_diff) > math.radians(90):
        print("❌ 车辆朝向和路径方向相差很大(>90°)!")
        print("   建议: 调整车辆初始朝向或使用旋转对齐")
    else:
        print("✅ 朝向基本匹配")

print(f"\n=== 建议 ===")
if dist_to_start > 5.0:
    print(f"⚠️ 车辆距离CSV起点太远({dist_to_start:.1f}m)!")
    print(f"   建议: 将robot的translation设置为 [{data[0][0]:.3f}, {data[0][1]:.3f}, {data[0][2]:.3f}]")
elif dist_to_start > 1.0:
    print(f"⚠️ 车辆距离CSV起点稍远({dist_to_start:.1f}m)")
    print(f"   可以运行,但建议靠近起点")
else:
    print(f"✅ 车辆位置合适(距起点 {dist_to_start:.2f}m)")

print("\n按Ctrl+C或关闭Webots停止...")
while robot.step(TIME_STEP) != -1:
    pass
