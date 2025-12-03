"""
测试:检查在Webots中,robot的初始位置是否与CSV起点匹配
这个脚本应该作为robot的controller运行(不是supervisor)
"""
from controller import Robot

robot = Robot()
TIME_STEP = 32

# 获取GPS
gps = robot.getDevice("gps")
if gps:
    gps.enable(TIME_STEP)
else:
    print("❌ 找不到GPS设备")
    exit()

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

# 等待传感器就绪
print("等待传感器就绪...")
for _ in range(50):
    robot.step(TIME_STEP)

# 读取位置和朝向
gps_pos = gps.getValues()
print(f"\n机器人初始位置(GPS):")
print(f"  x = {gps_pos[0]:.3f}")
print(f"  y = {gps_pos[1]:.3f}")
print(f"  z = {gps_pos[2]:.3f}")

if imu:
    rpy = imu.getRollPitchYaw()
    print(f"\n机器人初始朝向(IMU):")
    print(f"  roll  = {rpy[0]:.3f} rad")
    print(f"  pitch = {rpy[1]:.3f} rad")
    print(f"  yaw   = {rpy[2]:.3f} rad = {rpy[2]*180/3.14159:.1f}°")

# CSV起点
csv_start = (-13.047, -7.460, 0.171)
print(f"\nCSV路径起点:")
print(f"  x = {csv_start[0]:.3f}")
print(f"  y = {csv_start[1]:.3f}")
print(f"  z = {csv_start[2]:.3f}")

# 计算距离
import math
dist = math.sqrt((gps_pos[0]-csv_start[0])**2 + 
                 (gps_pos[1]-csv_start[1])**2)
print(f"\n距离CSV起点: {dist:.3f} m")

if dist > 1.0:
    print(f"⚠️ 距离超过1米! 刚体配准可能会有问题")
    print(f"建议: 将robot的translation设置为接近 {csv_start}")
