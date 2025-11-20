from hardware.rplidar import RPLidar
from hardware.VESC import VESCInterface
import time
import numpy as np

class Robot:
    def __init__(self, max_speed=10000, steer_bias=0.05):
        self.lidar = RPLidar()
        self.vesc = VESCInterface(steer_bias=steer_bias)
        self.lidar.start_scanning()
        self.cleanup_funcs = [self.vesc.close, self.lidar.disconnect, self.lidar.cleanup]
        self.odom = np.array([0, 0, 0], dtype=np.float32)
        self.alive = True

        self.rpm = 0.0
        self.last_rpm = 0.0
        self.vbat = 11.1
        self.steer = 0.0

        self.max_speed = max_speed

        self.start = time.time()
        self.measurements = self.vesc.get_latest_values()
        self.odom = np.array([0, 0, 0], dtype=np.float32)

    @property
    def steer_bias(self):
        return self.vesc.sb

    @steer_bias.setter
    def steer_bias(self, b):
        self.vesc.sb = b

    def calc_odom(self):
        """
        Same odometry model as giving_up.py.
        """
        dt = time.time() - self.start
        self.start = time.time()
        v = self.rpm * (np.pi * 0.038 / (60 * 11.838))  # wheel radius 0.038, reduction 11.838

        dx = v * np.cos(self.odom[2])
        dy = v * np.sin(self.odom[2])
        dtheta = v / 0.324 * np.tan(self.steer)  # wheelbase = 0.324m
        return np.array([dx, dy, dtheta]) * dt

    def update(self, v, steer):
        v = int(np.clip(v, -1, 1)*self.max_speed)
        steer = np.clip(steer, -45, 45)
        self.vesc.set_rpm(v)
        self.vesc.set_servo(steer)
        self.steer = np.deg2rad(steer)

        scan = self.lidar.get()
        m = self.vesc.get_latest_values()
        if m is not None:
            self.rpm = m.rpm
            self.vbat = m.v_in
            self.measurements = m
            if self.vbat < 11.0:
                print("Low battery:", self.vbat)
        else:
            self.rpm = self.last_rpm
        self.last_rpm = self.rpm

        dx = self.calc_odom()
        self.odom += dx

        return dx, scan

    def set_odom(self, odom):
        self.odom = np.array(odom)

    def exit(self):
        if self.alive:
            print("[ROBOT] Shutting down...")
            for func in self.cleanup_funcs:
                func()
            self.alive = False

if __name__ == '__main__':
    from modules.betterlog import setup_enhanced_logging, logging
    from modules.fg_log import FoxGloveLogger
    from hardware.xbctrl import XboxController
    import atexit
    from modules.fastslam_gpu import SLAM

    setup_enhanced_logging("INFO", "logs/app.log", True, True, True, 30)
    logger = logging.getLogger(__name__)
    translation_std = 1.0
    rotation_std = np.deg2rad(30.0)
    running = True
    max_speed = 10000
    vesc_bias = 0.05

    ctrl = XboxController()
    robot = Robot()
    slam = SLAM(5, 400, 30, 0.7, (translation_std, translation_std, rotation_std), thick_register=True, lo=0.85)
    fg = FoxGloveLogger("slam_run.mcap")
    pose = slam.particles.get_particle(0)[0]  # get an initial pose for calculations.
    odom = np.array([0, 0, 0], dtype=np.float32)
    atexit.register(robot.exit)

    def change_speed(add):
        robot.max_speed += add
        print("Max Speed:", robot.max_speed, "eRPM")


    def change_bias(add):
        robot.steer_bias = max(min(robot.steer_bias + add, 0.5), -0.5)
        print("VESC Bias:", robot.steer_bias)


    ctrl.setTrigger("Start", robot.exit)
    ctrl.setTrigger("UD", change_speed, add=2500)
    ctrl.setTrigger("DD", change_speed, add=-2500)
    ctrl.setTrigger("LD", change_bias, add=-0.05)
    ctrl.setTrigger("RD", change_bias, add=0.05)


    def getInputs():
        v = (ctrl.RT - ctrl.LT)
        steer = ctrl.LJoyX * 45
        return v, steer


    def getInputs():
        v = (ctrl.RT - ctrl.LT) * max_speed
        steer = ctrl.LJoyX * 45
        return v, steer


    try:
        while running:
            v, steer = getInputs()
            dx, scan = robot.update(v, steer)
            slam_scan = robot.lidar.process_scan(scan)
            pose, weight, map = slam.update(dx, slam_scan)
            pose[:2] -= map.map_center
            pose[:2] *= map.px2m
            fg.log(pose, map.map, map.resolution, scan)
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass
    finally:
        robot.exit()