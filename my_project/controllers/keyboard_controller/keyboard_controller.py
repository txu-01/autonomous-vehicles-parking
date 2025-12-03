from controller import Robot, Keyboard

TIME_STEP = 64
MAX_SPEED = 20.0
MAX_STEER = 0.5  # 最大转向角度 (弧度)

robot = Robot()
keyboard = Keyboard()
keyboard.enable(TIME_STEP)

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

speed = 0.0
steering = 0.0

while robot.step(TIME_STEP) != -1:
    key = keyboard.getKey()
    brake = False

    while key != -1:
        if key == Keyboard.UP:
            speed = MAX_SPEED
        elif key == Keyboard.DOWN:
            speed = -MAX_SPEED
        elif key == Keyboard.LEFT:
            steering = -MAX_STEER   # 左转
        elif key == Keyboard.RIGHT:
            steering = MAX_STEER    # 右转
        elif key == ord(' '):  # 空格键刹车
            brake = True
        key = keyboard.getKey()

    if brake:
        speed = 0.0
        steering = 0.0

    # 设置速度和方向
    left_wheel.setVelocity(speed)
    right_wheel.setVelocity(speed)
    left_steer.setPosition(steering)
    right_steer.setPosition(steering)

    # 松开键时——轻微惯性
    if not brake:
        speed *= 0.85     # 逐渐减速
        steering *= 0.6   # 方向盘慢慢回正









