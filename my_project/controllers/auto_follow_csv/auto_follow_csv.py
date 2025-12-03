from controller import Supervisor
import csv, os, math

# ===== 配置 =====
TIME_STEP = 32
DEF_NAME = "CAR"
UP_AXIS = "z"   # 你的数据里 z≈0.15 是高度 -> 旋转绕 z 轴
CSV_FILE = r"E:\my_project V4(1)\trajectory_group_31_59.csv"
SMOOTH_FOLLOW = False
LIN_SPEED = 2.0
ANG_SPEED = 1.5
POS_EPS = 0.02
ANG_EPS = 0.02

# ===== 初始化 =====
sup = Supervisor()
car = sup.getFromDef(DEF_NAME)
if car is None:
    print(f"❌ 找不到 DEF={DEF_NAME} 的节点。请在场景树确认 DEF 名称是否就是 {DEF_NAME}。")
    raise SystemExit(1)

if not os.path.isfile(CSV_FILE):
    print(f"❌ 找不到 CSV：{CSV_FILE}")
    raise SystemExit(1)

trans_f = car.getField("translation")
rot_f   = car.getField("rotation")
ROT_AXIS = [0,0,1] if UP_AXIS.lower()=="z" else [0,1,0] if UP_AXIS.lower()=="y" else [1,0,0]

def get_pos():
    return trans_f.getSFVec3f()

def set_pose(x, y, z, yaw):
    trans_f.setSFVec3f([x, y, z])
    rot_f.setSFRotation(ROT_AXIS + [yaw])

# ===== 自检 0：确认控制器是否跑在“Supervisor 机器人”上 =====
# 如果你把这个脚本直接挂在 CAR 上，而 CAR 不是 supervisor，就无法实时候置。
if not sup.getFromDef(DEF_NAME):  # 这句只是触发 Supervisor API；若你不是supervisor会报错/无效
    print("⚠️ 可能不是以 Supervisor 权限运行。请确保：在场景里添加一个 Robot，勾选 Supervisor，controller 选本脚本。")

# ===== 读取 CSV =====
path = []
with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        x = float(row["x"]); y = float(row["y"]); z = float(row["z"])
        yaw = float(row["yaw"])
        path.append((x, y, z, yaw))

if len(path) < 2:
    print("❌ CSV 路径点少于 2，无法演示移动。")
    raise SystemExit(1)

print(f"✅ 已加载 {len(path)} 个路径点。开始复现…")

# ===== 自检 1：强制瞬移测试（看车是否真的会被移动）=====
# 读取当前姿态 -> 平移 2m -> resetPhysics -> 再读一次
if sup.step(TIME_STEP) == -1: raise SystemExit(0)
cx, cy, cz = get_pos()
print(f"🔎 瞬移前位置：{[round(cx,3), round(cy,3), round(cz,3)]}")

# 尝试朝 x 方向瞬移 2 米（只做一次测试，不会破坏你的数据）
try:
    trans_f.setSFVec3f([cx + 2.0, cy, cz])
    car.resetPhysics()  # 关键：让物理引擎接受瞬移
    if sup.step(TIME_STEP) == -1: raise SystemExit(0)
except Exception as e:
    print(f"❌ 瞬移设置异常：{e}")

nx, ny, nz = get_pos()
print(f"🔎 瞬移后位置：{[round(nx,3), round(ny,3), round(nz,3)]}")

if abs((nx - cx) - 2.0) < 1e-3:
    print("✅ 瞬移测试成功：说明你是用 Supervisor 在控制正确的节点。开始按 CSV 行驶…")
else:
    print("❗ 瞬移测试失败：车的位置没有改变。请检查：\n"
          "   1) 你是否新建了一个“Supervisor 机器人”，并把本脚本设为它的 controller；\n"
          "   2) DEF 名称是否真的是 'CAR'（区分大小写）；\n"
          "   3) 是否是在运行仿真（不要暂停状态）；\n"
          "   4) 若车辆是某个 PROTO 的内部子节点，确认 DEF 是否给在最外层可移动的 Solid 上。\n")
    # 继续也许仍然有效，但大概率不会动，直接退出更明确：
    raise SystemExit(1)

# ===== 正式回放：先把车放到首个点并 resetPhysics =====
x0, y0, z0, yaw0 = path[0]
set_pose(x0, y0, z0, yaw0)
car.resetPhysics()
if sup.step(TIME_STEP) == -1: raise SystemExit(0)

def angle_diff(a, b):
    return (b - a + math.pi) % (2*math.pi) - math.pi

if not SMOOTH_FOLLOW:
    # 逐帧回放：严格设置每一帧的位置和朝向
    for (x, y, z, yaw) in path:
        set_pose(x, y, z, yaw)
        # 不必每帧 resetPhysics，会卡顿；必要时每隔若干帧调用一次
        if sup.step(TIME_STEP) == -1: break
    print("✅ 轨迹回放完成。")
else:
    # 平滑跟随（看起来更自然）
    for i in range(1, len(path)):
        tx, ty, tz, tyaw = path[i]
        while True:
            cx, cy, cz = get_pos()
            cyaw = rot_f.getSFRotation()[3]
            dx, dy, dz = tx - cx, ty - cy, tz - cz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)
            dyaw = angle_diff(cyaw, tyaw)

            if dist < POS_EPS and abs(dyaw) < ANG_EPS:
                set_pose(tx, ty, tz, tyaw)
                if sup.step(TIME_STEP) == -1: break
                break

            step_len = LIN_SPEED * (TIME_STEP / 1000.0)
            if dist > POS_EPS and step_len < dist:
                r = step_len / dist
                nx, ny, nz = cx + dx*r, cy + dy*r, cz + dz*r
            else:
                nx, ny, nz = tx, ty, tz

            step_ang = ANG_SPEED * (TIME_STEP / 1000.0)
            if abs(dyaw) > ANG_EPS and step_ang < abs(dyaw):
                nyaw = cyaw + (step_ang if dyaw > 0 else -step_ang)
            else:
                nyaw = tyaw

            trans_f.setSFVec3f([nx, ny, nz])
            rot_f.setSFRotation(ROT_AXIS + [nyaw])
            if sup.step(TIME_STEP) == -1: break

    print("✅ 平滑跟随完成。")

