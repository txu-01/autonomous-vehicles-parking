from controller import Robot, Keyboard
import csv, math

TIME_STEP = 32
L = 2.6                  # 轴距(按你的车模型设)
V_TARGET = 2.0           # m/s 目标车速
LOOKAHEAD = 1.5          # 视距(可动态= k*v)
MAX_STEER = 0.5          # 最大转角(弧度)

robot = Robot()
# 设备（按你的命名）
left_steer  = robot.getDevice("left_steer")
right_steer = robot.getDevice("right_steer")
left_wheel  = robot.getDevice("left_front_wheel")
right_wheel = robot.getDevice("right_front_wheel")

left_wheel.setPosition(float('inf'));  right_wheel.setPosition(float('inf'))
left_wheel.setVelocity(0);             right_wheel.setVelocity(0)
left_steer.setPosition(0);             right_steer.setPosition(0)

# 读取路径
path = []
with open(r"D:\文档\my_project\car_path\car_path_0.csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        path.append((float(r["x"]), float(r["y"]), float(r["z"]), float(r["yaw"])))

def nearest_target(pose):
    # 从当前位置找离车前 LOOKAHEAD 最近的点（简单实现，可换弧长索引）
    cx, cy, cz, cyaw = pose
    # 计算到每个点的距离，取距离近且沿路径前方的那个
    d2min, idx = 1e9, 0
    for i,(x,y,z,yaw) in enumerate(path):
        d = math.hypot(x-cx, y-cy)  # 你的高度轴是 z，所以用 x-y 平面
        if abs(d-LOOKAHEAD) < d2min:
            d2min, idx = abs(d-LOOKAHEAD), i
    return idx

def pure_pursuit_steer(pose, tgt):
    cx, cy, cz, cyaw = pose
    tx, ty, tz, tyaw = tgt
    # 坐标变换到车体坐标
    dx, dy = tx - cx, ty - cy
    fx =  math.cos(cyaw)*dx + math.sin(cyaw)*dy
    fy = -math.sin(cyaw)*dx + math.cos(cyaw)*dy
    Ld = max(1e-3, math.hypot(fx, fy))
    delta = math.atan2(2*L*fy, Ld*Ld)   # PP核心公式
    return max(-MAX_STEER, min(MAX_STEER, delta))

def get_pose():
    t = robot.getSelf().getField("translation").getSFVec3f()
    r = robot.getSelf().getField("rotation").getSFRotation()[3]
    return [t[0], t[1], t[2], r]

while robot.step(TIME_STEP) != -1:
    pose = get_pose()
    idx = nearest_target(pose)
    delta = pure_pursuit_steer(pose, path[idx])

    left_steer.setPosition(delta); right_steer.setPosition(delta)
    # 轮速（简单定值，后面再做速度环）
    w = V_TARGET / 0.3    # 0.3=车轮半径(按你的模型设)
    left_wheel.setVelocity(w); right_wheel.setVelocity(w)
