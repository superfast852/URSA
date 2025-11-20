from hardware.VESC import VESCInterface
from hardware.xbctrl import XboxController
import numpy as np
import time

running = True
max_speed = 10000
vesc_bias = 0.05
ctrl = XboxController()
vesc = VESCInterface(steer_bias=vesc_bias)

def terminate():
    global running
    if running:
        vesc.close()
        ctrl.alive = False
        print("Shutting down...")
    running = False
def change_speed(add):
    global max_speed
    max_speed += add
    print("Max Speed:", max_speed, "eRPM")
def change_bias(add):
    global vesc_bias
    vesc_bias += add
    vesc_bias = max(min(vesc_bias, 1.0), 0.0)
    print("VESC Bias:", vesc_bias)
    vesc.sb = vesc_bias
ctrl.setTrigger("Start", terminate)
ctrl.setTrigger("UD", change_speed, add=2500)
ctrl.setTrigger("DD", change_speed, add=-2500)
ctrl.setTrigger("LD", change_bias, add=-0.05)
ctrl.setTrigger("RD", change_bias, add=0.05)

def getInputs():
    v = (ctrl.RT-ctrl.LT)*max_speed
    steer = ctrl.LJoyX*45
    return v, steer

grid = np.zeros((800, 800))
res = 30/800
try:
    while running:
        v, steer = getInputs()
        vesc.set_rpm(int(v))
        vesc.set_servo(steer)
        time.sleep(1/10)
except KeyboardInterrupt:
    pass
finally:
    terminate()