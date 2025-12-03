from controller import Robot
import csv, math, os

TIME_STEP = 64
MAX_SPEED = 20.0
MAX_STEER = 0.5
ARRIVE_THRESHOLD = 0.3  # 到达下一个点的距离阈值

# === 路径文件 ===
CSV_FILE = r"D:\文档\my_project\car_path\car_path_record.csv"

# === 初始化机器人 ===
robot = Robot()

# 驱动轮
left_wheel = robot.getDevice("left_front_wheel")
right_wheel = robot.getDevice("right_front_wheel")
left_wheel.setPosition(float('inf'))
right_wheel.setPosition(float('inf'))
left_wheel.setVelocity(0.0)
right_wheel.setVelocity(0.0)

# 转向
left_steer = robot.getDevice("left_steer")
right_steer = robot.getDevice("right_steer")
left_steer.setPosition(0.0)
right_steer.setPosition(0.0)

# 获取自身姿态
trans_field = robot.getSelf().getField("translation")
rot_field = robot.getSelf().getField("rotation")

# === 读取路径 ===
if not os.path.exists(CSV_FILE):
    print(f"❌ 未找到路径文件: {CSV_FILE}")
    exit(1)

path = []
with open(CSV_FILE, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        path.append([float(row["x"]), float(row["y"]), float(row["z"]), float(row["yaw"])])

print(f"✅ 已加载路径，共 {len(path)} 个点。")

# === 自动行驶逻辑 ===
index = 0
while robot.step(TIME_STEP) != -1:
    if index >= len(path):
        left_wheel.setVelocity(0)
        right_wheel.setVelocity(0)
        print("🏁 到达终点。")
        break

    # 当前位姿
    pos = trans_field.getSFVec3f()
    rot = rot_field.getSFRotation()
    current_yaw = rot[3]

    # 目标点
    tx, ty, tz, tyaw = path[index]

    # 计算方向误差
    dx = tx - pos[0]
    dz = tz - pos[2]
    distance = math.sqrt(dx**2 + dz**2)

    # 计算目标角度
    target_yaw = math.atan2(dz, dx)
    yaw_error = target_yaw - current_yaw

    # 角度归一化到 [-pi, pi]
    yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi

    # 转向与速度控制
    steering = max(-MAX_STEER, min(MAX_STEER, yaw_error))
    speed = MAX_SPEED * max(0.2, 1 - abs(yaw_error))  # 角度越偏差，速度越慢

    # 设置驱动
    left_steer.setPosition(steering)
    right_steer.setPosition(steering)
    left_wheel.setVelocity(speed)
    right_wheel.setVelocity(speed)

    # 判断是否到达当前目标点
    if distance < ARRIVE_THRESHOLD:
        index += 1
        print(f"➡️  前往下一个点 ({index}/{len(path)})")

