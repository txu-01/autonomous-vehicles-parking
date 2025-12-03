from controller import Supervisor, Keyboard
import os, csv, math, re, datetime

# === 配置 ===
CAR_DEF = "CAR"
PARKING_DEF = "PARKING_SLOT"
RANDOM_SPAWN = False   # ❌ 关闭随机出生
AREA_SIZE = 30.0
MIN_POINT_GAP = 0.05
UP_AXIS = 'z'
LINE_COLOR = (0.0, 1.0, 0.0)
FLOAT_HEIGHT = 0.2
TIME_STEP = 32

# 固定出生点
FIXED_SPAWN = [-13.0472, -7.45975, -0.0294448]

# === 存储路径目录 ===
BASE_DIR = r"E:\my_project V4(1)\my_project\car_path"
os.makedirs(BASE_DIR, exist_ok=True)

def next_index(base_dir):
    """生成路径文件编号"""
    existing = [f for f in os.listdir(base_dir) if re.match(r"car_path_\d+\.csv", f)]
    if not existing:
        return 0
    nums = [int(re.findall(r"\d+", f)[0]) for f in existing]
    return max(nums) + 1

def dist(a, b):
    """计算两点距离"""
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)

# === 初始化 Supervisor 与键盘 ===
sup = Supervisor()
keyboard = Keyboard()
keyboard.enable(TIME_STEP)

def get_node(def_name):
    node = sup.getFromDef(def_name)
    if node is None:
        print(f"[keyboard_logger] ❌ ERROR: DEF {def_name} not found.")
    return node

def get_translation(node):
    return node.getField("translation").getSFVec3f()

def reset_car_pose(car_node, spawn):
    """设置汽车位置并清除速度"""
    car_node.getField("translation").setSFVec3f(spawn)
    car_node.getField("rotation").setSFRotation([0, 1, 0, 0])
    try:
        car_node.resetPhysics()
    except AttributeError:
        v = car_node.getField("velocity")
        if v: v.setSFVec3f([0, 0, 0])
        av = car_node.getField("angularVelocity")
        if av: av.setSFVec3f([0, 0, 0])

# === 坐标轴索引 ===
AXIS_INDEX = {'x': 0, 'y': 1, 'z': 2}
UP_I = AXIS_INDEX[UP_AXIS]

# === 获取节点 ===
car = get_node(CAR_DEF)
parking = get_node(PARKING_DEF)

base_height = 0.0
if parking:
    base_height = get_translation(parking)[UP_I]
print(f"[keyboard_logger] Base ground height = {base_height}")

# ✅ 重置物理状态
sup.simulationResetPhysics()

root = sup.getRoot().getField("children")

# ✅ 加强版：删除所有旧轨迹（DRIVE_PATH, DRIVE_PATH_1, PATH_2 等）
def delete_old_path():
    global root
    i = 0
    while i < root.getCount():
        n = root.getMFNode(i)
        def_name = n.getDef()
        if def_name and (def_name.startswith("DRIVE_PATH") or def_name.startswith("PATH")):
            print(f"[keyboard_logger] 🧹 Removed old node DEF {def_name}")
            root.removeMF(i)
            # 删除后当前 index 上是下一个节点，所以不自增 i
            continue
        i += 1

delete_old_path()  # 开局先清一次

# ✅ 固定出生点
reset_car_pose(car, FIXED_SPAWN)
print(f"[keyboard_logger] 🚗 Spawned CAR at fixed position {FIXED_SPAWN}")

# === 创建路径线的帮助函数 ===
r, g, b = LINE_COLOR
shape_str = f"""
DEF DRIVE_PATH Shape {{
  appearance Appearance {{
    material Material {{
      diffuseColor {r} {g} {b}
      emissiveColor {r} {g} {b}
    }}
  }}
  geometry IndexedLineSet {{
    coord Coordinate {{ point [] }}
    coordIndex []
  }}
  castShadows FALSE
  isPickable FALSE
}}
"""

def create_empty_path():
    """在场景中创建一条空的 DRIVE_PATH 线，并返回其 coord/index 字段"""
    global root
    root.importMFNodeFromString(-1, shape_str)
    shape_node = root.getMFNode(root.getCount() - 1)
    geom = shape_node.getField("geometry").getSFNode()
    coord_field = geom.getField("coord").getSFNode().getField("point")
    index_field = geom.getField("coordIndex")
    return coord_field, index_field

coord_field, index_field = create_empty_path()

# === 数据记录 ===
# 每条记录: [x, y, z, yaw, key]
path_data = []
last_pos = None
point_count = 0

print("✅ 启动成功：记录 ↑↓←→ / 空格 对应的车位置。按 P 保存并退出，按 C 清空所有轨迹。")

try:
    while sup.step(TIME_STEP) != -1:
        key = keyboard.getKey()
        key_name = None

        if key == keyboard.UP:
            key_name = "UP"
        elif key == keyboard.DOWN:
            key_name = "DOWN"
        elif key == keyboard.LEFT:
            key_name = "LEFT"
        elif key == keyboard.RIGHT:
            key_name = "RIGHT"
        elif key == 32:
            key_name = "SPACE"
        elif key == ord('P'):
            # 保存路径文件
            idx = next_index(BASE_DIR)
            filename = f"car_path_{idx}.csv"
            path_file = os.path.join(BASE_DIR, filename)
            with open(path_file, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["x", "y", "z", "yaw", "key"])
                writer.writerows(path_data)
            print(f"✅ 已保存 {len(path_data)} 条记录 → {filename}")
            break
        elif key == ord('C'):
            # 手动清空所有轨迹并重新开始
            delete_old_path()
            coord_field, index_field = create_empty_path()
            path_data.clear()
            last_pos = None
            point_count = 0
            print("[keyboard_logger] ♻️ 已清空所有轨迹，重新开始记录。")
            # 不继续往下记录当前这一帧的位置
            continue

        # 获取当前位置与朝向
        trans_f = car.getField("translation")
        rot_f   = car.getField("rotation")
        pos_raw = trans_f.getSFVec3f()
        rot     = rot_f.getSFRotation()

        # 画线时把高度抬一点（视觉用）
        pos = [pos_raw[0], pos_raw[1], pos_raw[2] + FLOAT_HEIGHT]
        yaw = rot[3]  # 假设 rotation=[0,1,0,yaw]

        # 仅在移动超过阈值时添加新点
        if last_pos is None or dist(pos, last_pos) >= MIN_POINT_GAP:
            coord_field.insertMFVec3f(-1, pos)
            if index_field.getCount() > 0:
                index_field.removeMF(index_field.getCount() - 1)
            index_field.insertMFInt32(-1, point_count)
            index_field.insertMFInt32(-1, -1)
            last_pos = pos
            point_count += 1
            path_data.append([pos_raw[0], pos_raw[1], pos_raw[2], yaw, key_name or "NONE"])

finally:
    print(f"[keyboard_logger] ✅ 结束运行，共记录 {len(path_data)} 条数据。")
