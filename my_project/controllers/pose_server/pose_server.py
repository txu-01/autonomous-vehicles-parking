from controller import Supervisor
import struct

TIME_STEP = 32
CAR_DEF = "CAR"
TX_NAME = "pose_tx"   # Supervisor 的 Emitter 设备名
UP_AXIS = "z"         # 你的世界 z 是高度轴

sup = Supervisor()
car = sup.getFromDef(CAR_DEF)
if car is None:
    raise RuntimeError(f"DEF {CAR_DEF} not found.")

tx = sup.getDevice(TX_NAME)  # 在 Supervisor 机器人里添加一个 Emitter，名字叫 pose_tx
channel = 1
tx.setChannel(channel)

while sup.step(TIME_STEP) != -1:
    pos = car.getField("translation").getSFVec3f()
    rot = car.getField("rotation").getSFRotation()  # [ax, ay, az, angle]
    yaw = rot[3]  # 绕 z 轴
    # 发送 x,y,z,yaw（4个float，16字节）
    packet = struct.pack("ffff", pos[0], pos[1], pos[2], yaw)
    tx.send(packet)
