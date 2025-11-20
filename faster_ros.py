import rclpy
from rclpy.node import Node
from rclpy.time import Time
import numpy as np
from hardware.xbctrl import XboxController
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry, OccupancyGrid
from geometry_msgs.msg import TransformStamped, PoseStamped, PoseWithCovarianceStamped
from tf2_ros import TransformBroadcaster, TransformException
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

import time
from Robot import Robot


class ROS2SLAM(Node):
    def __init__(self):
        super().__init__("slam_interface")

        # State
        self.odom = np.zeros(3, dtype=np.float32)  # x, y, theta (Accumulated Wheel Odometry ONLY)
        self.latest_map = None
        self.latest_map_pose = None  # Pose in 'map' frame

        # Publishers
        self.scan_pub = self.create_publisher(LaserScan, "/scan", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)

        # Subscribers
        self.create_subscription(OccupancyGrid, "/map", self._map_callback, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/pose", self._pose_callback, 10)

        # TF
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_broadcaster = StaticTransformBroadcaster(self)
        self._publish_static_tf()
        self.prev_stamp = time.perf_counter()
        # FIX 2: Add TF Listener to look up map->base_link
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def _map_callback(self, msg):
        self.latest_map = msg

    def _pose_callback(self, msg):
        # We store this for logic, but we DO NOT touch self.odom
        self.latest_map_pose = msg.pose.pose

    def get_map_position(self):
        """
        Call this in your main loop to get the TRUE robot position
        (Wheel Odom + SLAM Correction)
        """
        try:
            # Look up transform from 'map' to 'base_link'
            t = self.tf_buffer.lookup_transform(
                'map',
                'base_link',
                rclpy.time.Time())  # Get latest available

            return t.transform.translation.x, t.transform.translation.y
        except TransformException:
            return None

    def _publish_static_tf(self):
        t = TransformStamped()
        # Use Time(seconds=0) so static TF is valid for all history
        t.header.stamp = Time(seconds=0).to_msg()
        t.header.frame_id = "base_link"
        t.child_frame_id = "laser"
        t.transform.translation.z = 0.1
        t.transform.rotation.w = 1.0
        self.static_broadcaster.sendTransform(t)

    def calc_odom(self, rpm, theta, steer_deg, dt):
        # Bicycle model kinematics
        v = rpm * (np.pi * 0.038 / (60 * 11.838))
        steer = np.deg2rad(steer_deg)
        dx = v * np.cos(theta)
        dy = v * np.sin(theta)
        dtheta = v / 0.324 * np.tan(steer)
        return np.array([dx, dy, dtheta]) * dt

    def _publish_odometry(self, stamp):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"

        # Position
        odom.pose.pose.position.x = float(self.odom[0])
        odom.pose.pose.position.y = float(self.odom[1])
        odom.pose.pose.position.z = 0.0

        # Quaternion from Yaw
        yaw = float(self.odom[2])
        odom.pose.pose.orientation.z = np.sin(yaw / 2)
        odom.pose.pose.orientation.w = np.cos(yaw / 2)

        self.odom_pub.publish(odom)

        # TF: odom -> base_link
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "odom"
        t.child_frame_id = "base_link"
        t.transform.translation.x = float(self.odom[0])
        t.transform.translation.y = float(self.odom[1])
        t.transform.rotation.z = np.sin(yaw / 2)
        t.transform.rotation.w = np.cos(yaw / 2)
        self.tf_broadcaster.sendTransform(t)

    def _points_to_laserscan(self, pts):
        if pts is None or len(pts) == 0:
            return None

        angles = pts[:, 1]
        ranges = pts[:, 0]

        # Normalize angles to [-pi, pi]
        angles = (angles + np.pi) % (2 * np.pi) - np.pi

        # Optimized Vectorized Binning
        angle_min, angle_max = -np.pi, np.pi
        angle_increment = np.deg2rad(0.5)
        n = int((angle_max - angle_min) / angle_increment) + 1

        # Initialize with infinity (no obstacle)
        scan_ranges = np.full(n, np.inf, dtype=np.float32)

        # Calculate indices
        indices = ((angles - angle_min) / angle_increment).astype(int)

        # Filter valid indices
        mask = (indices >= 0) & (indices < n) & (ranges > 0.05) & (ranges < 12.0)

        # Use "minimum.at" to quickly find the closest point per bin without a Python loop
        # This replaces the 'for' loop and is much faster
        np.minimum.at(scan_ranges, indices[mask], ranges[mask])

        # Fill remaining infinities with max range (standard practice for 'clear')
        # Or leave as inf if you want SLAM toolbox to treat it as "unknown/clear"
        scan_ranges[np.isinf(scan_ranges)] = 12.0

        scan = LaserScan()
        scan.header.frame_id = "laser"
        scan.header.stamp = self.get_clock().now().to_msg()
        scan.angle_min = angle_min
        scan.angle_max = angle_min + (n - 1) * angle_increment
        scan.angle_increment = angle_increment
        scan.range_min = 0.05
        scan.range_max = 12.0
        scan.ranges = scan_ranges.tolist()

        scan.scan_time = 1.0 / 7.0
        scan.time_increment = scan.scan_time / n

        return scan

    def update(self, scan_points, rpm, steer_deg=None, dt=None, stamp=None):
        if stamp is None:
            stamp = self.get_clock().now()
        stamp = stamp.to_msg()
        # Calculate time delta if not provided
        if dt is None:
            now = time.perf_counter()
            dt = now - self.prev_stamp
            self.prev_stamp = now

        # 1. Update Odom State
        if steer_deg is not None:
            # Calculate internally
            d = self.calc_odom(rpm, self.odom[2], steer_deg, dt)
        else:
            # User passed pre-calculated dx/dy/dtheta in the 'rpm' variable
            d = rpm

        self.odom += d

        # 2. Get Timestamp once for both Odom and Scan so they match
        # stamp = self.get_clock().now().to_msg()

        # 3. Publish Odom & TF (odom->base_link)
        self._publish_odometry(stamp)

        # 4. Publish Scan
        scan_msg = self._points_to_laserscan(scan_points)
        if scan_msg:
            scan_msg.header.stamp = stamp
            self.scan_pub.publish(scan_msg)

        # 5. Spin ROS
        rclpy.spin_once(self, timeout_sec=0)

        return self.latest_map_pose, self.latest_map

def use_real():
    # REMEMBER:
    # sudo apt install ros-humble-foxglove-bridge
    # ros2 launch foxglove_bridge foxglove_bridge_launch.xml

    ctrl = XboxController()
    robot = Robot()
    rclpy.init()
    slam = ROS2SLAM()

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

    try:
        while robot.alive:
            v, steer = getInputs()
            dx, scan = robot.update(v, steer)
            slam.update(scan[:, :2], dx)
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass
    finally:
        robot.exit()
        slam.destroy_node()
        rclpy.shutdown()


use_real()