from controller import Robot
import csv, math, os, io, math as _m, bisect

# ===================== 用户可改参数 =====================
TIME_STEP = 32
CSV_PATH  = r"E:\my_project V4(1)\my_project\generated_parking_trajectory_3_20251113_035922.csv"

# 车辆参数
L           = 2.60
R_WHEEL     = 0.30

# Pure Pursuit / 纯跟踪参数（精度优先）
LD_BASE     = 0.30   # 前瞻距离略小，弯道更贴
LD_KV       = 0.03   # 减少随速度放大
MAX_STEER   = 0.60

# 速度控制：整体缩放
V_SCALE     = 1.00   # =1 完全按录制速度；>1 更快，<1 更慢

# 录制采样时间（参考）
LOG_DT      = 0.064

# 参考速度清洗（只用来限制极端值）
V_MIN_REF   = 0.05   # 允许比较低的速度
V_MAX_REF   = 2.00   # 限制异常尖峰

# 实际执行速度限制
V_MAX       = 1.80   # 轮速上限
ACC_MAX     = 0.80   # 加速度限制（m/s^2）

STOP_DIST   = 0.40   # 离终点 0.4m 内开始明显减速
END_EPS     = 0.10   # 终点判定

# 中途最低车速（防止极端低速导致数值抖，只有很小作用）
V_MIN_RUN   = 0.20   # 不再强制提速，只作为防抖下限（可调小/0）

# 终点对准
FINAL_ALIGN_DIST = 1.0   # 距终点 <= 1m 时直接盯最后点

# 倒车扩张
REVERSE_EXPAND_PTS = 10

# 符号开关
INVERT_FY         = True
INVERT_STEER_CMD  = False

PRINT_EVERY = 1.0

# 设备名
STEER_LEFT_NAME   = "left_steer"
STEER_RIGHT_NAME  = "right_steer"
WHEEL_LEFT_NAME   = "left_front_wheel"
WHEEL_RIGHT_NAME  = "right_front_wheel"
GPS_NAME          = "gps"
IMU_CANDS         = ["inertial unit","inertial_unit","imu","IMU"]

# ===================== CSV 读取 =====================
def try_open_text(path):
    for enc in ("utf-8-sig", "gbk"):
        try:
            with io.open(path, "r", encoding=enc) as f:
                return io.StringIO(f.read())
        except Exception:
            continue
    raise RuntimeError(f"CSV 打开失败（编码不兼容）：{path}")

def sniff_delimiter(sample):
    import csv as _csv
    s = _csv.Sniffer()
    try:
        return s.sniff(sample, delimiters=",;\t ").delimiter
    except Exception:
        return ","

def read_csv_points_and_dirs(path):
    """
    返回:
      P:       [(x,y,z,yaw), ...]
      dir_pts: 对应每个点的方向 +1(前进) / -1(倒车)
      v_pts:   每个点记录的速度幅值 v>=0（来自 v 列，如没有则填 0）
    """
    if not os.path.isfile(path):
        raise RuntimeError(f"找不到 CSV：{path}")
    buf = try_open_text(path)
    head = buf.read(4096); buf.seek(0)
    delim = sniff_delimiter(head)
    reader = csv.DictReader(buf, delimiter=delim)
    need = {"x","y","z","yaw","key"}
    if not need.issubset({(c or "").strip() for c in (reader.fieldnames or [])}):
        raise RuntimeError(f"CSV 表头应至少包含 {need}，实际为：{reader.fieldnames}")

    P = []
    dir_pts = []
    v_pts = []
    for r in reader:
        try:
            x   = float(r["x"])
            y   = float(r["y"])
            z   = float(r["z"])
            yaw = float(r["yaw"])
            key = str(r.get("key","NONE")).strip().upper()

            # 速度列（可选）
            v_str = r.get("v", "")
            try:
                v = float(v_str) if v_str != "" else 0.0
            except Exception:
                v = 0.0
            v = max(0.0, v)

            if key == "DOWN":
                d = -1
            else:
                d = +1

            P.append((x,y,z,yaw))
            dir_pts.append(d)
            v_pts.append(v)
        except Exception:
            continue

    if len(P) < 2:
        raise RuntimeError("CSV 有效点 < 2。")
    print(f"[pp] CSV 已加载 {len(P)} 点，前3行：")
    for i in range(min(3,len(P))):
        print(f"  #{i}: x={P[i][0]:.3f} y={P[i][1]:.3f} z={P[i][2]:.3f} yaw={P[i][3]:.3f}")
    return P, dir_pts, v_pts

# ===================== 工具函数 =====================
def unwrap(angles):
    out=[angles[0]]
    for a in angles[1:]:
        d=(a-out[-1]+math.pi)%(2*math.pi)-math.pi
        out.append(out[-1]+d)
    return out

def body_error(dx, dy, yaw):
    fx =  math.cos(yaw)*dx + math.sin(yaw)*dy
    fy = -math.sin(yaw)*dx + math.cos(yaw)*dy
    return fx, fy

def is_finite_tuple(t):
    return all(_m.isfinite(v) for v in t)

def project_to_segment(px, py, ax, ay, bx, by):
    vx,vy = bx-ax, by-ay
    wx,wy = px-ax, py-ay
    vv = vx*vx+vy*vy
    if vv < 1e-12: return (ax,ay), 0.0
    t = (wx*vx+wy*vy)/vv
    t = max(0.0, min(1.0, t))
    return (ax+t*vx, ay+t*vy), t

# ===================== 主程序 =====================
robot = Robot()

# 设备
ls  = robot.getDevice(STEER_LEFT_NAME)
rs  = robot.getDevice(STEER_RIGHT_NAME)
lw  = robot.getDevice(WHEEL_LEFT_NAME)
rw  = robot.getDevice(WHEEL_RIGHT_NAME)
for d in (ls,rs,lw,rw):
    if d is None:
        raise RuntimeError("转向/车轮设备名不匹配，请在 Scene Tree 校对名称。")
lw.setPosition(float("inf")); rw.setPosition(float("inf"))
lw.setVelocity(0.0);          rw.setVelocity(0.0)
ls.setPosition(0.0);          rs.setPosition(0.0)

gps = robot.getDevice(GPS_NAME)
if gps is None:
    raise RuntimeError(f"找不到 GPS '{GPS_NAME}'")
gps.enable(TIME_STEP)

imu=None
for n in IMU_CANDS:
    try:
        dev = robot.getDevice(n)
        if dev:
            dev.enable(TIME_STEP); imu=dev; print(f"[pp] 使用 IMU: {n}")
            break
    except:
        pass

def wait_sensors():
    print("[pp] 等待 GPS/IMU 就绪…")
    ok_gps = False
    for _ in range(500):
        if robot.step(TIME_STEP) == -1:
            break
        gv = gps.getValues()
        ok_gps = is_finite_tuple(gv)
        if ok_gps:
            break
    if not ok_gps:
        raise RuntimeError("GPS 仍未就绪（值为 NaN），请检查设备或多给几步时间。")

wait_sensors()
gx, gy, gz = gps.getValues()
print(f"[pp] GPS_now=({gx:.3f},{gy:.3f},{gz:.3f})")

# 读取 CSV
P, dir_pts_raw, v_pts_raw = read_csv_points_and_dirs(CSV_PATH)

# xy 平面
pts_world  = [(p[0], p[1]) for p in P]
yaws_csv   = unwrap([p[3] for p in P])
N = len(pts_world)
print(f"[pp] 总点数: {N}")

# ======== 倒车方向扩张 ========
dir_pts = [+1]*N
for i, d in enumerate(dir_pts_raw):
    if d == -1:
        start = max(0, i - REVERSE_EXPAND_PTS)
        end   = min(N-1, i + REVERSE_EXPAND_PTS)
        for j in range(start, end+1):
            dir_pts[j] = -1

num_down_raw = sum(1 for d in dir_pts_raw if d==-1)
num_down_exp = sum(1 for d in dir_pts if d==-1)
print(f"[pp] 原始 DOWN 点数 = {num_down_raw}, 扩张后 DOWN 点数 = {num_down_exp}")

# ======== 弧长表 ========
s = [0.0]
for i in range(1, N):
    dx = pts_world[i][0] - pts_world[i-1][0]
    dy = pts_world[i][1] - pts_world[i-1][1]
    ds = math.hypot(dx, dy)
    if not math.isfinite(ds):
        ds = 0.0
    s.append(s[-1]+ds)
print(f"[pp] 路径总长度 ≈ {s[-1]:.2f} m")

# ======== 参考速度表：直接用 v 列并按弧长插值 ========
v_ref_pts = []
for i in range(N):
    v = v_pts_raw[i] if i < len(v_pts_raw) else v_pts_raw[-1]
    v = max(V_MIN_REF, min(V_MAX_REF, v))  # 简单清洗
    v_ref_pts.append(v)

def get_v_ref(s_pos):
    k = bisect.bisect_left(s, s_pos)
    if k <= 0:
        return v_ref_pts[0]
    elif k >= len(s):
        return v_ref_pts[-1]
    i = k - 1
    seg_len = (s[i+1] - s[i]) if (s[i+1] > s[i]) else 1e-9
    ratio = (s_pos - s[i]) / seg_len
    return (1.0 - ratio)*v_ref_pts[i] + ratio*v_ref_pts[i+1]

def nearest_s(px, py):
    """返回 (s0, 最近段索引 idx, 最近距离 dmin)"""
    best_d = 1e9
    best_idx = 0
    best_t = 0.0
    for i in range(len(pts_world)-1):
        (qx,qy), tseg = project_to_segment(px,py,
                                           pts_world[i][0],pts_world[i][1],
                                           pts_world[i+1][0],pts_world[i+1][1])
        d = math.hypot(px-qx, py-qy)
        if d < best_d:
            best_d = d
            best_idx = i
            best_t = tseg
    s0 = s[best_idx] + best_t * (s[best_idx+1]-s[best_idx])
    return s0, best_idx, best_d

# ===================== 状态 =====================
last_px = last_py = None
v_est   = 0.0
v_cmd   = 0.0
last_print_t = 0.0

s_prog        = None   # 弧长进度
dir_prog      = +1
last_dir_prog = +1

# ===================== 主循环 =====================
while robot.step(TIME_STEP) != -1:
    now = robot.getTime()
    gx, gy, gz = gps.getValues()
    if not is_finite_tuple((gx,gy,gz)):
        continue

    px, py = gx, gy

    # 航向
    if imu:
        try:
            cyaw = float(imu.getRollPitchYaw()[2])
        except Exception:
            cyaw = 0.0
    else:
        if last_px is not None:
            dx,dy = px-last_px, py-last_py
            cyaw = math.atan2(dy, dx) if abs(dx)+abs(dy) > 1e-4 else 0.0
        else:
            cyaw = 0.0

    # 速度估计（只用于前瞻距离）
    if last_px is not None:
        v_est = math.hypot(px-last_px, py-last_py) / (TIME_STEP/1000.0)
    last_px, last_py = px, py

    # 最近点 & 弧长
    s0, seg_idx, d2path = nearest_s(px, py)

    # 估计本周期沿路径行驶的弧长（用上一周期的控制速度）
    dt = TIME_STEP / 1000.0
    ds_est = abs(v_cmd) * dt   # m

    if s_prog is None:
        s_prog = s0
    else:
        s_pred = s_prog + ds_est
        s_prog = max(s_pred, s0)

    # 限制不超过总长度
    s_prog = min(s_prog, s[-1])

    # 当前索引 & 方向
    k_idx = bisect.bisect_left(s, s_prog)
    if k_idx <= 0:
        k_idx = 0
    elif k_idx >= N:
        k_idx = N-1

    dir_prog = dir_pts[k_idx]
    dir_str  = "FWD" if dir_prog > 0 else "REV"

    if dir_prog != last_dir_prog:
        v_cmd = 0.0
        print(f"[t={now:5.1f}] 🔁 方向切换为 {dir_str} @ s={s_prog:.2f} (idx={k_idx})")
        last_dir_prog = dir_prog

    dist_to_end = max(0.0, s[-1] - s_prog)

    # 路径走完就停
    if dist_to_end < END_EPS and abs(v_cmd) < 0.05:
        v_cmd = 0.0
        ls.setPosition(0.0); rs.setPosition(0.0)
        lw.setVelocity(0.0); rw.setVelocity(0.0)
        if now - last_print_t >= PRINT_EVERY:
            last_print_t = now
            print(f"[t={now:5.1f}] ✅ CSV 路径走完，停车 s={s_prog:.2f}/{s[-1]:.2f} d2path={d2path:.2f}")
        continue

    # ---- 选取目标点：沿弧长前瞻 ----
    if dist_to_end < FINAL_ALIGN_DIST:
        tx, ty = pts_world[-1]
    else:
        Ld = LD_BASE + LD_KV * v_est
        target_s = min(s_prog + Ld, s[-1])
        k = bisect.bisect_left(s, target_s)
        if k <= 0:
            i, tseg = 0, 0.0
        elif k >= len(s):
            i, tseg = len(s)-2, 1.0
        else:
            i = k-1
            seg_len = (s[i+1] - s[i]) if (s[i+1] > s[i]) else 1e-9
            tseg = (target_s - s[i]) / seg_len
        tx = pts_world[i][0] + tseg*(pts_world[i+1][0]-pts_world[i][0])
        ty = pts_world[i][1] + tseg*(pts_world[i+1][1]-pts_world[i][1])

    # 根据方向选择控制用航向
    if dir_prog > 0:
        yaw_use = cyaw
    else:
        yaw_use = cyaw + math.pi

    # 车身坐标系误差
    fx, fy = body_error(tx-px, ty-py, yaw_use)
    if INVERT_FY:
        fy = -fy

    Ld_eff = max(1e-6, math.hypot(fx, fy))
    delta = math.atan2(2*L*fy, Ld_eff*Ld_eff)
    delta = max(-MAX_STEER, min(MAX_STEER, delta))
    if INVERT_STEER_CMD:
        delta = -delta

    # 参考速度（来自 CSV v 列）
    v_ref = get_v_ref(s_prog) * V_SCALE

    # 防止极端低速抖动（很轻微的下限）
    v_ref = max(v_ref, V_MIN_RUN)

    # 接近终点时按 STOP_DIST 比例减速
    if dist_to_end < STOP_DIST:
        scale = max(0.4, dist_to_end / STOP_DIST)
        v_ref *= scale

    v_ref = min(v_ref, V_MAX)
    v_tgt = v_ref if dir_prog > 0 else -v_ref

    # 加速度限制
    dv_max = ACC_MAX * dt
    if v_cmd < v_tgt:
        v_cmd = min(v_cmd + dv_max, v_tgt)
    else:
        v_cmd = max(v_cmd - dv_max, v_tgt)

    # 下发控制
    ls.setPosition(delta); rs.setPosition(delta)
    w = v_cmd / R_WHEEL
    lw.setVelocity(w);     rw.setVelocity(w)

    if now - last_print_t >= PRINT_EVERY:
        last_print_t = now
        print(f"[t={now:5.1f}] {dir_str} s={s_prog:6.2f}/{s[-1]:.2f} "
              f"pos=({px:7.2f},{py:7.2f}) d2path={d2path:.2f} "
              f"delta={delta:+.2f} v={v_cmd:.2f} dist_end={dist_to_end:.2f}")
