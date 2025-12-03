from controller import Supervisor, Keyboard
import csv
import os

TIME_STEP = 64
sup = Supervisor()
keyboard = Keyboard()
keyboard.enable(TIME_STEP)

CAR_DEF = "CAR"
CSV_FILE = r"D:\文档\my_project\car_path\car_path.csv"

car = sup.getFromDef(CAR_DEF)
trans_field = car.getField("translation")
rot_field = car.getField("rotation")

path = []

print("✅ 键盘监视器启动。使用方向键控制，按空格键保存路径。")

while sup.step(TIME_STEP) != -1:
    key = keyboard.getKey()
    if key != -1:
        # 记录当前的车位置
        pos = trans_field.getSFVec3f()
        rot = rot_field.getSFRotation()
        path.append([pos[0], pos[1], pos[2], rot[3]])  # 保存 yaw 角
        print(f"记录点: {pos}")

        # 按空格键时保存CSV
        if key == 32:  # Space
            os.makedirs(os.path.dirname(CSV_FILE), exist_ok=True)
            with open(CSV_FILE, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["x", "y", "z", "yaw"])
                writer.writerows(path)
            print(f"✅ 已保存路径，共 {len(path)} 个点 → {CSV_FILE}")
            break
