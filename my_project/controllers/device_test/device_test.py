from controller import Robot

robot = Robot()
time_step = 64

count = robot.getNumberOfDevices()
print("Device count:", count)

for i in range(count):
    dev = robot.getDeviceByIndex(i)
    print("Device", i, ":", dev.getName())

while robot.step(time_step) != -1:
    pass

