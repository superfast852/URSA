#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import numpy as np
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from nav_msgs.msg import OccupancyGrid, Odometry
from geometry_msgs.msg import TransformStamped, PoseStamped
from tf2_ros import TransformBroadcaster
import struct
import msgpack


class SLAMPublisher(Node):
    def __init__(self, data_dir="./data/sm_run1/"):
        super().__init__('slam_publisher')
        self.data_dir = data_dir

        # QoS profiles
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )

        # Publishers
        self.scan_pub = self.create_publisher(LaserScan, '/scan', sensor_qos)
        self.odom_pub = self.create_publisher(Odometry, '/odom', reliable_qos)
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', reliable_qos)
        self.pose_pub = self.create_publisher(PoseStamped, '/slam_pose', reliable_qos)

        # Transform broadcaster
        self.tf_broadcaster = TransformBroadcaster(self)

        # State
        self.odom = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.last_telem = None

        # Load telemetry data
        with open(self.data_dir + "telem.msgpack", "rb") as f:
            self.telem = msgpack.unpack(f)
            self.last_telem = self.telem[0]

        self.get_logger().info('SLAM Publisher initialized')

        # Publish static transforms once
        self.publish_static_transforms()

    def publish_transforms(self, timestamp):
        """Publish TF tree: map -> odom -> base_footprint"""

        # Odom to base_footprint transform (from odometry)
        # This is the main transform SLAM Toolbox needs
        t_odom_base = TransformStamped()
        t_odom_base.header.stamp = timestamp
        t_odom_base.header.frame_id = 'odom'
        t_odom_base.child_frame_id = 'base_footprint'
        t_odom_base.transform.translation.x = float(self.odom[0])
        t_odom_base.transform.translation.y = float(self.odom[1])
        t_odom_base.transform.translation.z = 0.0

        # Convert yaw to quaternion
        yaw = float(self.odom[2])
        t_odom_base.transform.rotation.x = 0.0
        t_odom_base.transform.rotation.y = 0.0
        t_odom_base.transform.rotation.z = np.sin(yaw / 2.0)
        t_odom_base.transform.rotation.w = np.cos(yaw / 2.0)

        # Broadcast transform
        self.tf_broadcaster.sendTransform(t_odom_base)

    def calc_odom(self, rpm, dt, theta=0.0, steer=0.0):
        """Calculate odometry from wheel RPM and steering angle"""
        v = rpm * (np.pi * 0.038 / (60 * 11.838))
        steer = np.deg2rad(steer)

        dx = v * np.cos(theta)
        dy = v * np.sin(theta)
        dtheta = v / 0.324 * np.tan(steer)

        return np.array([dx, dy, dtheta]) * dt

    def get_telem(self, i=0):
        """Get telemetry data for index i"""
        if i >= len(self.telem):
            return self.last_telem

        curr = self.telem[i]
        if curr[0] is None:
            return self.last_telem

        self.last_telem = curr
        return curr

    def pointcloud_to_laserscan(self, points):
        """Convert 2D point cloud to LaserScan message"""
        if len(points) == 0:
            return None

        # Calculate angles and ranges
        angles = np.arctan2(points[:, 1], points[:, 0])
        ranges = np.linalg.norm(points, axis=1)

        # Sort by angle
        sorted_indices = np.argsort(angles)
        angles = angles[sorted_indices]
        ranges = ranges[sorted_indices]

        # Create LaserScan message with fixed angular resolution
        scan = LaserScan()
        scan.angle_min = -np.pi
        scan.angle_max = np.pi
        scan.angle_increment = np.deg2rad(0.5)  # 0.5 degree resolution
        scan.range_min = 0.1
        scan.range_max = 30.0

        # Initialize ranges array with max range
        num_readings = int((scan.angle_max - scan.angle_min) / scan.angle_increment)
        scan.ranges = [float(scan.range_max)] * num_readings

        # Fill in actual measurements
        for angle, range_val in zip(angles, ranges):
            if scan.range_min <= range_val <= scan.range_max:
                index = int((angle - scan.angle_min) / scan.angle_increment)
                if 0 <= index < num_readings:
                    scan.ranges[index] = float(range_val)

        return scan

    def publish_odometry(self, timestamp):
        """Publish odometry message"""
        odom_msg = Odometry()
        odom_msg.header.stamp = timestamp
        odom_msg.header.frame_id = 'odom'
        odom_msg.child_frame_id = 'base_footprint'

        # Position
        odom_msg.pose.pose.position.x = float(self.odom[0])
        odom_msg.pose.pose.position.y = float(self.odom[1])
        odom_msg.pose.pose.position.z = 0.0

        # Orientation (yaw to quaternion)
        yaw = float(self.odom[2])
        odom_msg.pose.pose.orientation.x = 0.0
        odom_msg.pose.pose.orientation.y = 0.0
        odom_msg.pose.pose.orientation.z = np.sin(yaw / 2.0)
        odom_msg.pose.pose.orientation.w = np.cos(yaw / 2.0)

        # Covariance (simplified)
        odom_msg.pose.covariance[0] = 0.1  # x
        odom_msg.pose.covariance[7] = 0.1  # y
        odom_msg.pose.covariance[35] = 0.1  # yaw

        self.odom_pub.publish(odom_msg)

    def publish_scan(self, scan_data, timestamp):
        """Publish laser scan"""
        scan = self.pointcloud_to_laserscan(scan_data)
        if scan is None:
            return

        scan.header.stamp = timestamp
        scan.header.frame_id = 'laser'

        self.scan_pub.publish(scan)

    def publish_static_transforms(self):
        """Publish base_footprint to laser as a static transform"""
        from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

        if not hasattr(self, 'static_broadcaster'):
            self.static_broadcaster = StaticTransformBroadcaster(self)

        t_base_laser = TransformStamped()
        t_base_laser.header.stamp = self.get_clock().now().to_msg()
        t_base_laser.header.frame_id = 'base_footprint'
        t_base_laser.child_frame_id = 'laser'
        t_base_laser.transform.translation.x = 0.0
        t_base_laser.transform.translation.y = 0.0
        t_base_laser.transform.translation.z = 0.1
        t_base_laser.transform.rotation.w = 1.0

        self.static_broadcaster.sendTransform(t_base_laser)

    def publish_pose(self, timestamp):
        """Publish current SLAM pose estimate"""
        pose_msg = PoseStamped()
        pose_msg.header.stamp = timestamp
        pose_msg.header.frame_id = 'map'

        pose_msg.pose.position.x = float(self.odom[0])
        pose_msg.pose.position.y = float(self.odom[1])
        pose_msg.pose.position.z = 0.0

        yaw = float(self.odom[2])
        pose_msg.pose.orientation.x = 0.0
        pose_msg.pose.orientation.y = 0.0
        pose_msg.pose.orientation.z = np.sin(yaw / 2.0)
        pose_msg.pose.orientation.w = np.cos(yaw / 2.0)

        self.pose_pub.publish(pose_msg)


class SLAMRunner:
    def __init__(self, data_dir="./data/sm_run1/"):
        rclpy.init()
        self.publisher = SLAMPublisher(data_dir)
        self.data_dir = data_dir

    def run_from_mcap(self):
        """Run SLAM from MCAP file"""
        from mcap.reader import make_reader
        from mcap_protobuf.decoder import DecoderFactory
        from foxglove.schemas import PointCloud

        def pointcloud_to_numpy(point_cloud):
            return np.frombuffer(point_cloud.data, dtype=np.float32).reshape(-1, 4)

        import time

        with open(self.data_dir + "full_ctrl_demo.mcap", "rb") as f:
            reader = make_reader(f, decoder_factories=[DecoderFactory()])

            for i, items in enumerate(reader.iter_decoded_messages(topics=["/lidar/points"])):
                pc: PointCloud = items[3]
                scan = pointcloud_to_numpy(pc)[:, :2]

                # Get telemetry
                readings = self.publisher.get_telem(i)

                # Calculate odometry
                dx = self.publisher.calc_odom(
                    readings[0]["rpm"],
                    1 / 30,
                    self.publisher.odom[2],
                    readings[1]
                )
                self.publisher.odom += dx

                # Create timestamp - use current time
                timestamp = self.publisher.get_clock().now().to_msg()

                # IMPORTANT: Publish transforms BEFORE scan/odom
                # Transforms must be published slightly in the past for SLAM
                self.publisher.publish_transforms(timestamp)

                # Small delay to ensure transform is available
                time.sleep(0.001)

                # Now publish data that references the transforms
                self.publisher.publish_odometry(timestamp)
                self.publisher.publish_scan(scan, timestamp)
                self.publisher.publish_pose(timestamp)

                # Spin once to process callbacks
                rclpy.spin_once(self.publisher, timeout_sec=0)

                # Add a delay to simulate real-time playback
                time.sleep(0.033)  # ~30 Hz

                if i % 10 == 0:
                    self.publisher.get_logger().info(
                        f'Published frame {i}, pos: ({self.publisher.odom[0]:.2f}, '
                        f'{self.publisher.odom[1]:.2f}), yaw: {np.rad2deg(self.publisher.odom[2]):.1f}°'
                    )

    def cleanup(self):
        """Cleanup ROS2 resources"""
        self.publisher.destroy_node()
        rclpy.shutdown()


def main():
    runner = SLAMRunner()

    try:
        runner.run_from_mcap()
    except KeyboardInterrupt:
        pass
    finally:
        runner.cleanup()


if __name__ == '__main__':
    main()