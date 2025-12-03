from controller import Supervisor
import csv, os, math, datetime

TIME_STEP   = 32
CAR_DEF     = "CAR"   # 用 DEF 名称
CSV_PATH    = r"D:\文档\my_project\car_path\car_path_2.csv"   # 目标路径
OUT_DIR     = r"D:\文档\my_project\datarecorder"               # 输出目录
DRAW_PATH   = True
PRINT_EVERY = 0.5

def angle_diff(a, b):
    return (b - a + math.pi) % (2*math.pi) - math.pi

def load_path(p):
    pts=[]
    with open(p, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            pts.append((float(r["x"]), float(r["y"]), float(r["z"]), float(r["yaw"])))
    if len(pts) < 2: raise RuntimeError("路径点不足 2。")
    return pts

def project_point_to_segment(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    vv = vx*vx + vy*vy
    if vv < 1e-12:
        return (ax, ay), 0.0, math.hypot(px-ax, py-ay)
    t = max(0.0, min(1.0, (wx*vx + wy*vy)/vv))
    qx, qy = ax + t*vx, ay + t*vy
    d = math.hypot(px - qx, py - qy)
    return (qx, qy), t, d

def signed_cte(px, py, ax, ay, bx, by):
    (qx, qy), t, d = project_point_to_segment(px, py, ax, ay, bx, by)
    vx, vy = bx - ax, by - ay
    sx, sy = px - qx, py - qy
    cross = vx*sy - vy*sx
    sign = 1.0 if cross > 0 else -1.0 if cross < 0 else 0.0
    return sign*d, (qx,qy), t

def ts_name(prefix):
    return prefix + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"

sup = Supervisor()
car = sup.getFromDef(CAR_DEF)
if car is None: raise RuntimeError(f"找不到 DEF={CAR_DEF}")

path = load_path(CSV_PATH)
os.makedirs(OUT_DIR, exist_ok=True)
out_csv = os.path.join(OUT_DIR, ts_name("metrics_"))
wf = open(out_csv, "w", newline="", encoding="utf-8-sig")
w  = csv.writer(wf)
w.writerow(["t","seg_idx","x","y","yaw","tx","ty","tyaw","cte","heading_err","speed"])
print(f"[metrics] writing to: {out_csv}")

# 路径可视化（避免 PBRA 警告，用 Appearance/Material）
if DRAW_PATH and len(path) >= 2:
    pts  = "\n".join([f"{x} {y} {z}," for (x,y,z,_) in path])
    idxs = ", ".join(str(i) for i in range(len(path))) + ", -1"
    shape = f"""
    DEF DRIVE_PATH Shape {{
      appearance Appearance {{ material Material {{ diffuseColor 0 1 0 }} }}
      geometry IndexedLineSet {{
        coord Coordinate {{ point [ {pts} ] }}
        coordIndex [ {idxs} ]
      }}
    }}"""
    sup.getRoot().getField("children").importMFNodeFromString(-1, shape)

t=0.0; last_print=0.0
prev_x = prev_y = None
while sup.step(TIME_STEP) != -1:
    dt = TIME_STEP/1000.0; t += dt

    pos = car.getField("translation").getSFVec3f()
    rot = car.getField("rotation").getSFRotation()
    cx, cy, cz = pos[0], pos[1], pos[2]
    cyaw = rot[3]

    speed = 0.0
    if prev_x is not None:
        speed = math.hypot(cx - prev_x, cy - prev_y)/dt
    prev_x, prev_y = cx, cy

    # 在所有段上找最小 |cte| 的段
    best = (1e9, 0, (path[0][0], path[0][1]), 0.0)
    for i in range(len(path)-1):
        ax, ay, _, _ = path[i]
        bx, by, _, _ = path[i+1]
        cte, proj, ti = signed_cte(cx, cy, ax, ay, bx, by)
        if abs(cte) < best[0]:
            best = (abs(cte), i, proj, ti)
    abs_cte, seg_idx, (qx,qy), ti = best

    # 段内插值航向（用 CSV 的 yaw 做期望航向）
    _, _, _, yaw_a = path[seg_idx]
    _, _, _, yaw_b = path[seg_idx+1]
    tyaw = yaw_a + (yaw_b - yaw_a)*ti

    s_cte, _, _ = signed_cte(cx, cy, path[seg_idx][0], path[seg_idx][1],
                                   path[seg_idx+1][0], path[seg_idx+1][1])
    heading_err = angle_diff(cyaw, tyaw)

    w.writerow([
        f"{t:.3f}", seg_idx,
        f"{cx:.6f}", f"{cy:.6f}", f"{cyaw:.6f}",
        f"{qx:.6f}", f"{qy:.6f}", f"{tyaw:.6f}",
        f"{s_cte:.6f}", f"{heading_err:.6f}", f"{speed:.6f}"
    ])
    wf.flush()

    if t - last_print >= PRINT_EVERY:
        last_print = t
        print(f"[t={t:5.2f}] seg={seg_idx:4d}  cte={s_cte:+.3f}  head_err={heading_err:+.3f}  v={speed:.2f} m/s")
