from modules.fastslam_gpu import SLAM, np
from modules.betterlog import setup_enhanced_logging, logging
from modules.fg_log import FoxGloveLogger

from hardware.rplidar import RPLidar, find_port_by_vid_pid
from hardware.VESC import VESCInterface
from hardware.xbctrl import XboxController
import atexit
import time

setup_enhanced_logging("INFO", "logs/app.log", True, True, True, 30)
logger = logging.getLogger(__name__)
translation_std = 1.0
rotation_std = np.deg2rad(30.0)
running = True
max_speed = 10000
vesc_bias = 0.05

ctrl = XboxController()
slam = SLAM(20, 700, 100, 0.7, (translation_std, translation_std, rotation_std), thick_register=True, lo=0.85)
fg = FoxGloveLogger("slam_run.mcap")
lidar = RPLidar()
vesc = VESCInterface()
atexit.register(vesc.close)
lidar.start_scanning()
pose = slam.particles.get_particle(0)[0]  # get an initial pose for calculations.
odom = np.array([0, 0, 0], dtype=np.float32)


def calc_odom(rpm, theta, steer_deg, dt):
    """
    Same odometry model as giving_up.py.
    """
    v = rpm * (np.pi * 0.038 / (60 * 11.838))  # wheel radius 0.038, reduction 11.838
    steer = np.deg2rad(steer_deg)

    dx = v * np.cos(theta)
    dy = v * np.sin(theta)
    dtheta = v / 0.324 * np.tan(steer)  # wheelbase = 0.324m
    return np.array([dx, dy, dtheta]) * dt


def terminate():
    global running
    if running:
        lidar.disconnect()
        lidar.cleanup()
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
    v = (ctrl.RT - ctrl.LT) * max_speed
    steer = ctrl.LJoyX * 45
    return v, steer

last_rpm = 0.0
start = time.time()
try:
    while running:
        dt = time.time() - start
        start = time.time()
        v, steer = getInputs()
        vesc.set_rpm(int(v))
        vesc.set_servo(steer)
        scan = lidar.get()
        slam_scan = lidar.process_scan(scan)
        measurements = vesc.get_latest_values()
        if measurements is not None:
            rpm = measurements.rpm
            vbat = measurements.v_in
            if vbat < 11.0:
                print("Low battery:", vbat)
        else:
            rpm = last_rpm

        pose, weight, map = slam.update(np.array(odom), slam_scan)
        pose[:2] -= map.map_center
        pose[:2] *= map.px2m
        fg.log(pose, map.map, map.resolution, scan)
        last_rpm = rpm
        time.sleep(1 / 30)
except KeyboardInterrupt:
    pass
finally:
    terminate()

