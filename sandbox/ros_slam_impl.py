import rclpy
from rclpy.node import Node
import numpy as np
import time

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry, OccupancyGrid
from geometry_msgs.msg import TransformStamped, PoseStamped
from tf2_ros import TransformBroadcaster
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

def pointcloud_to_numpy(point_cloud):
    return np.frombuffer(point_cloud.data, dtype=np.float32).reshape(-1, 4)

import time

class ROS2SLAM(Node):
    """
    Provides:
        update(scan_xy, rpm, steer_deg, dt) -> (pose(x,y,yaw), occupancy_grid_msg)

    Responsibilities:
        - Publish TF: map->odom->base_link and base_link->laser
        - Publish LaserScan from arbitrary-angle XY points
        - Publish Odometry from telemetry
        - Subscribe to SLAM toolbox's map and pose outputs
    """

    def __init__(self):
        super().__init__("slam_interface")

        # State
        self.odom = np.zeros(3, dtype=np.float32)  # x, y, theta
        self.latest_map = None
        self.latest_pose = None

        # Publishers
        self.scan_pub = self.create_publisher(LaserScan, "/scan", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.pose_pub = self.create_publisher(PoseStamped, "/slam_pose", 10)

        # Subscribers
        self.create_subscription(
            OccupancyGrid, "/map", self._map_callback, 10
        )
        self.create_subscription(
            PoseStamped, "/slam_toolbox/pose", self._pose_callback, 10
        )

        # TF
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_broadcaster = StaticTransformBroadcaster(self)
        self._publish_static_tf()
        self.prev_stamp = time.perf_counter()


    # -----------------------------------------------------------
    # SLAM OUTPUT CALLBACKS
    # -----------------------------------------------------------

    def _map_callback(self, msg):
        self.latest_map = msg

    def _pose_callback(self, msg):
        self.latest_pose = msg

    # -----------------------------------------------------------
    # STATIC TF
    # -----------------------------------------------------------

    def _publish_static_tf(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "base_link"
        t.child_frame_id = "laser"
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.1
        t.transform.rotation.w = 1.0
        self.static_broadcaster.sendTransform(t)

    # -----------------------------------------------------------
    # ODOMETRY
    # -----------------------------------------------------------

    def calc_odom(self, rpm, theta, steer_deg, dt):
        """
        Same odometry model as giving_up.py.
        """
        v = rpm * (np.pi * 0.038 / (60 * 11.838))  # wheel radius 0.038, reduction 11.838
        steer = np.deg2rad(steer_deg)

        dx = v * np.cos(theta)
        dy = v * np.sin(theta)
        dtheta = v / 0.324 * np.tan(steer)  # wheelbase = 0.324m

        return np.array([dx, dy, dtheta]) * dt

    def _publish_odometry(self, stamp):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"

        odom.pose.pose.position.x = float(self.odom[0])
        odom.pose.pose.position.y = float(self.odom[1])
        odom.pose.pose.position.z = 0.0

        yaw = float(self.odom[2])
        odom.pose.pose.orientation.z = np.sin(yaw / 2)
        odom.pose.pose.orientation.w = np.cos(yaw / 2)

        self.odom_pub.publish(odom)

    # -----------------------------------------------------------
    # SCAN CONVERSION
    # -----------------------------------------------------------

    def _points_to_laserscan(self, pts):
        if pts is None or len(pts) == 0:
            return None

        # pts[:,0] = distance, pts[:,1] = angle (rad)
        angles = pts[:, 1]
        ranges = pts[:, 0]

        # Normalize angles to [-pi, pi]
        angles = (angles + np.pi) % (2 * np.pi) - np.pi

        # Sort by angle
        order = np.argsort(angles)
        angles = angles[order]
        ranges = ranges[order]

        # Define uniform scan grid
        angle_min = -np.pi
        angle_max = np.pi
        angle_increment = np.deg2rad(0.5)  # A2 ≈ 0.54° real resolution

        n = int((angle_max - angle_min) / angle_increment) + 1
        scan_ranges = np.full(n, np.inf)

        # Bin-and-min
        idx = ((angles - angle_min) / angle_increment).astype(int)
        valid = (idx >= 0) & (idx < n)

        for i_ang, r in zip(idx[valid], ranges[valid]):
            if 0.05 < r < 30.0:
                if r < scan_ranges[i_ang]:
                    scan_ranges[i_ang] = r

        # Replace unfilled bins
        scan_ranges[np.isinf(scan_ranges)] = 30.0

        # Build LaserScan
        scan = LaserScan()
        scan.header.frame_id = "laser"
        scan.header.stamp = self.get_clock().now().to_msg()
        scan.angle_min = angle_min
        scan.angle_max = angle_min + (n - 1) * angle_increment
        scan.angle_increment = angle_increment
        scan.range_min = 0.00
        scan.range_max = 30.0
        scan.ranges = scan_ranges.tolist()

        # Set scan timing (approx)
        scan_time = 1.0 / 7.0  # A2 ~7 Hz
        scan.scan_time = scan_time
        scan.time_increment = scan_time / n

        return scan

    # -----------------------------------------------------------
    # TF PUBLISHING
    # -----------------------------------------------------------

    def _publish_tf(self, stamp):
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "odom"
        t.child_frame_id = "base_link"

        t.transform.translation.x = float(self.odom[0])
        t.transform.translation.y = float(self.odom[1])
        t.transform.translation.z = 0.0

        yaw = float(self.odom[2])
        t.transform.rotation.z = np.sin(yaw / 2)
        t.transform.rotation.w = np.cos(yaw / 2)

        self.tf_broadcaster.sendTransform(t)

    # -----------------------------------------------------------
    # PUBLIC UPDATE METHOD
    # -----------------------------------------------------------

    def update(self, scan_points, rpm, steer_deg, dt=None):
        """
        Call every cycle in full_ctrl_demo.py.

        Args:
            scan_points    : Nx2 numpy array in distance, angle
            rpm            : motor rpm from VESC
            steer_deg      : servo steering in degrees
            dt             : time step

        Returns:
            pose (x,y,yaw)
            map_msg (OccupancyGrid or None)
        """

        # ---- Update internal odometry ----
        if dt is None:
            dt = time.perf_counter() - self.prev_stamp
            self.prev_stamp = time.perf_counter()
        d = self.calc_odom(rpm, self.odom[2], steer_deg, dt)
        self.odom += d
        stamp = self.get_clock().now().to_msg()

        # ---- Publish TF first (required for slam_toolbox) ----
        self._publish_tf(stamp)

        # ---- Publish odometry ----
        # self._publish_odometry(stamp)

        # ---- Publish scan ----
        scan_msg = self._points_to_laserscan(scan_points)
        if scan_msg:
            scan_msg.header.stamp = stamp
            scan_msg.header.frame_id = "laser"
            self.scan_pub.publish(scan_msg)

        # ---- Spin once to let SLAM process ----
        rclpy.spin_once(self, timeout_sec=0)

        # Output
        pose = (
            float(self.odom[0]),
            float(self.odom[1]),
            float(self.odom[2])
        )

        return pose, self.latest_map

rclpy.init()
slam = ROS2SLAM()

def use_datadir():
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory
    from foxglove.schemas import PointCloud
    import msgpack
    data_dir = "../data/sm_run1/"

    with open(data_dir + "telem.msgpack", "rb") as f:
        telem = msgpack.unpack(f)
        last_telem = telem[0]

    def get_telem(i=0):
        global last_telem
        curr = telem[i]
        if curr[0] is None:
            return last_telem
        last_telem = curr
        return curr
    with open(data_dir + "full_ctrl_demo.mcap", "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])

        for i, items in enumerate(reader.iter_decoded_messages(topics=["/lidar/points"])):
            pc: PointCloud = items[3]
            scan = pointcloud_to_numpy(pc)[:, :2]

            # Get telemetry
            readings = get_telem(i)
            pose, map = slam.update(scan, readings[0]["rpm"], readings[1])
            time.sleep(0.1)

running = True
max_speed = 10000
vesc_bias = 0.05
def use_real():
    global running, max_speed, vesc_bias
    from hardware.VESC import VESCInterface
    from hardware.rplidar import RPLidar, find_port_by_vid_pid
    from hardware.xbctrl import XboxController
    from modules.fg_log import FoxGloveLogger
    import numpy as np
    import time


    ctrl = XboxController()
    vesc = VESCInterface(steer_bias=vesc_bias)
    lidar = RPLidar()
    lidar.start_scanning()
    logger = FoxGloveLogger("data/sm_run2/ros_slam_data.mcap")

    def terminate():
        global running
        if running:
            lidar.disconnect()
            lidar.cleanup()
            vesc.close()
            ctrl.alive = False
            logger.writer.close()
            logger.server.stop()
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

    def get_map(msg):
        grid = np.array(msg.data).reshape(msg.info.height, msg.info.width)
        prob = np.zeros_like(grid, dtype=np.float32)

        # Free = 0%
        prob[grid == 0] = 0.0

        # Occupied = 100%
        prob[grid == 100] = 1.0

        # Unknown
        prob[grid == -1] = 0.5

        return prob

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
    try:
        while running:
            v, steer = getInputs()
            vesc.set_rpm(int(v))
            vesc.set_servo(steer)
            scan = lidar.get()
            measurements = vesc.get_latest_values()
            if measurements is not None:
                rpm = measurements.rpm
            else:
                rpm = last_rpm
            pose, map_msg = slam.update(scan[:, :2], rpm, steer)
            if map_msg is not None:
                grid: np.ndarray = get_map(map_msg)
                logger.log_fixed(np.array(pose), grid, map_msg.info.resolution, scan)
            else:
                continue
            last_rpm = rpm
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass
    finally:
        terminate()

use_real()