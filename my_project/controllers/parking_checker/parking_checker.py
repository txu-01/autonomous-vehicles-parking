from controller import Supervisor
import math

TIME_STEP = 64
sup = Supervisor()

# ---- 基本参数 ----
car = sup.getFromDef("CAR")                # 车辆 DEF
slot_names = ["SLOT1", "SLOT2", "SLOT3"]   # 车位 DEF
CAR_LENGTH = 0.4
CAR_WIDTH  = 0.2                           # 车辆矩形（车身俯视）尺寸

# ---------- 3D 旋转工具 ----------
def axis_angle_to_quat(ax, ay, az, angle):
    half = angle * 0.5
    s = math.sin(half)
    return (math.cos(half), ax*s, ay*s, az*s)  # (w,x,y,z)

def quat_conj(q):  # 共轭
    w,x,y,z = q
    return (w, -x, -y, -z)

def quat_mul(a, b):  # 四元数相乘
    aw,ax,ay,az = a
    bw,bx,by,bz = b
    return (
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw
    )

def rotate_vec(q, v):  # 用四元数旋转向量 v=(x,y,z)
    vx,vy,vz = v
    qv = (0.0, vx, vy, vz)
    res = quat_mul(quat_mul(q, qv), quat_conj(q))
    return (res[1], res[2], res[3])

# ---------- 车辆四角（世界坐标，3D） ----------
def get_car_corners_world():
    tx, ty, tz = car.getField("translation").getSFVec3f()
    rx, ry, rz, ra = car.getField("rotation").getSFRotation()
    q_car = axis_angle_to_quat(rx, ry, rz, ra)

    hl, hw = CAR_LENGTH*0.5, CAR_WIDTH*0.5
    # 车体在自身局部系（俯视）矩形：X 前后，Z 左右（Y 为车高，取 0）
    locals_ = [( hl, 0.0,  hw),
               ( hl, 0.0, -hw),
               (-hl, 0.0, -hw),
               (-hl, 0.0,  hw)]
    pts = []
    for lx,ly,lz in locals_:
        ox,oy,oz = rotate_vec(q_car, (lx,ly,lz))  # 旋转到世界系
        pts.append((tx+ox, ty+oy, tz+oz))
    return pts

# ---------- 构建车位（自动读 Box 尺寸，兼容 Appearance/PBR） ----------
def build_slot(def_name):
    node = sup.getFromDef(def_name)
    if node is None:
        print(f"[warn] slot '{def_name}' not found"); return None

    # 取 Shape
    ch = node.getField("children"); shape = None
    for i in range(ch.getCount()):
        n = ch.getMFNode(i)
        if n.getTypeName() == "Shape":
            shape = n; break
    if shape is None:
        print(f"[warn] slot '{def_name}' has no Shape"); return None

    # 取颜色字段
    app = shape.getField("appearance").getSFNode()
    if app is None:
        print(f"[warn] slot '{def_name}' has no appearance"); return None
    color_field = None
    try:
        mat_f = app.getField("material")
        if mat_f is not None and mat_f.getSFNode() is not None:
            color_field = mat_f.getSFNode().getField("diffuseColor")
    except: pass
    if color_field is None:
        try: color_field = app.getField("baseColor")
        except:
            print(f"[warn] slot '{def_name}' has no color field"); return None

    # 取 Box 尺寸
    geo = shape.getField("geometry").getSFNode()
    sx, sy, sz = geo.getField("size").getSFVec3f() if geo else (2.0, 0.02, 1.0)

    # 位置 & 旋转
    tx, ty, tz = node.getField("translation").getSFVec3f()
    rx, ry, rz, ra = node.getField("rotation").getSFRotation()
    q_slot = axis_angle_to_quat(rx, ry, rz, ra)
    q_slot_inv = quat_conj(q_slot)  # 单位四元数的逆等于共轭

    # 厚度轴 = 三个尺寸里最小的那个；只在另外两个轴上做包含判定
    sizes = [sx, sy, sz]
    thk_axis = int(min(range(3), key=lambda i: sizes[i]))
    plane_axes = [i for i in range(3) if i != thk_axis]
    half = [s*0.5 for s in sizes]

    return {
        "name": def_name,
        "center": (tx, ty, tz),
        "q": q_slot, "q_inv": q_slot_inv,
        "half": half,
        "plane_axes": plane_axes,
        "color": color_field,
        "inside_prev": False
    }

slots = [s for s in (build_slot(n) for n in slot_names) if s is not None]

# ---------- 主循环（四角全在内才绿，离开立即红） ----------
while sup.step(TIME_STEP) != -1:
    corners_w = get_car_corners_world()

    for s in slots:
        cx, cy, cz = s["center"]
        all_in = True

        for (wx, wy, wz) in corners_w:
            # 世界 -> 车位局部：先平移到车位中心，再用车位旋转的逆
            lx, ly, lz = rotate_vec(s["q_inv"], (wx - cx, wy - cy, wz - cz))

            # 只在“两个最大尺寸轴”上判断包含（忽略最薄厚度轴）
            for ax in s["plane_axes"]:
                val = (lx, ly, lz)[ax]
                if abs(val) > s["half"][ax] + 1e-6:
                    all_in = False
                    break
            if not all_in:
                break

        if all_in:
            s["color"].setSFColor([0, 1, 0])  # 绿色
            if not s["inside_prev"]:
                print(f"✅ Parking success in {s['name']}")
                s["inside_prev"] = True
        else:
            s["color"].setSFColor([1, 0, 0])  # 红色
            s["inside_prev"] = False







