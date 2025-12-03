"""测试脚本:检查 pp_controller 的坐标对齐问题"""
import csv
import math

# 读取 CSV
csv_path = r"D:\文档\my_project\car_path\car_path_4.csv"
data = []
with open(csv_path, 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for r in reader:
        data.append((float(r['x']), float(r['y']), float(r['z']), float(r['yaw'])))

print(f"CSV路径点数: {len(data)}")
print(f"\n前5个点:")
for i in range(5):
    x, y, z, yaw = data[i]
    print(f"  点{i}: x={x:8.3f}, y={y:8.3f}, yaw={yaw:6.3f} rad = {math.degrees(yaw):7.2f}°")

# 计算起点的实际前进方向
dx = data[1][0] - data[0][0]
dy = data[1][1] - data[0][1]
actual_direction = math.atan2(dy, dx)

print(f"\n起点分析:")
print(f"  CSV记录的yaw: {data[0][3]:6.3f} rad = {math.degrees(data[0][3]):7.2f}°")
print(f"  实际前进方向: {actual_direction:6.3f} rad = {math.degrees(actual_direction):7.2f}°")
print(f"  角度差异: {abs(data[0][3] - actual_direction):6.3f} rad = {abs(math.degrees(data[0][3] - actual_direction)):7.2f}°")

# 检查刚体配准逻辑(模拟 pp_controller.py 的做法)
print(f"\n模拟刚体配准:")
print(f"  假设车辆初始 GPS = ({data[0][0]:.3f}, {data[0][1]:.3f})")
print(f"  假设车辆初始 IMU yaw = 0.0 rad")

yaw_now = 0.0  # 假设车辆朝向0度
yaw_csv0 = math.atan2(dy, dx)  # CSV路径起点方向
theta = yaw_now - yaw_csv0  # 旋转校正

print(f"  CSV起点方向: {yaw_csv0:6.3f} rad = {math.degrees(yaw_csv0):7.2f}°")
print(f"  需要旋转: theta = {theta:6.3f} rad = {math.degrees(theta):7.2f}°")

# 这个theta会用来旋转整个路径
# 如果车辆实际朝向和CSV起点方向差异很大,就会出问题

print(f"\n⚠️ 问题诊断:")
if abs(data[0][3]) < 0.1:
    print("  ❌ CSV起点yaw=0,但路径实际前进方向是 {:.2f}°".format(math.degrees(actual_direction)))
    print("  ❌ 这会导致刚体配准时旋转角度计算错误!")
    print("\n建议:")
    print("  1. 确保CSV的yaw值是相对于世界坐标系的真实航向")
    print("  2. 或者修改 pp_controller.py,使用实际路径方向而非CSV的yaw值")
else:
    print("  ✅ CSV的yaw值看起来合理")
