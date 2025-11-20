#!/usr/bin/env python3
"""
Diagnostic script to debug VESC odometry and SLAM issues
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import msgpack
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from foxglove.schemas import PointCloud


class OdometryDiagnostics:
    def __init__(self, data_dir="./data/sm_run1/"):
        self.data_dir = data_dir

        # Vehicle parameters - ADJUST THESE
        self.wheel_diameter = 2*0.038  # meters (38mm seems very small!)
        self.gear_ratio = 11.838
        self.wheelbase = 0.324  # meters

        # Load telemetry
        with open(self.data_dir + "telem.msgpack", "rb") as f:
            self.telem = msgpack.unpack(f)

        # Storage for diagnostics
        self.rpms = []
        self.speeds = []
        self.steering_angles = []
        self.positions = []
        self.scan_sizes = []
        self.scan_ranges = []

    def calc_odom(self, rpm, dt, theta=0.0, steer=0.0):
        """Calculate odometry - same as your code"""
        v = rpm * (np.pi * self.wheel_diameter / (60 * self.gear_ratio))
        steer_rad = np.deg2rad(steer)

        dx = v * np.cos(theta)
        dy = v * np.sin(theta)
        dtheta = v / self.wheelbase * np.tan(steer_rad)

        return np.array([dx, dy, dtheta]) * dt, v

    def pointcloud_to_numpy(self, point_cloud):
        """Convert Foxglove PointCloud to numpy"""
        return np.frombuffer(point_cloud.data, dtype=np.float32).reshape(-1, 4)

    def analyze_data(self):
        """Run full analysis on the data"""
        odom = np.array([0.0, 0.0, 0.0])
        last_telem = self.telem[0]

        print("=" * 60)
        print("ODOMETRY DIAGNOSTICS")
        print("=" * 60)
        print(f"Vehicle Parameters:")
        print(f"  Wheel Diameter: {self.wheel_diameter * 1000:.1f}mm")
        print(f"  Gear Ratio: {self.gear_ratio:.3f}")
        print(f"  Wheelbase: {self.wheelbase * 1000:.1f}mm")
        print(
            f"  Max theoretical speed: {self.wheel_diameter * np.pi * 10000 / (60 * self.gear_ratio):.2f} m/s @ 10k RPM\n")
        print()

        with open(self.data_dir + "full_ctrl_demo.mcap", "rb") as f:
            reader = make_reader(f, decoder_factories=[DecoderFactory()])

            for i, items in enumerate(reader.iter_decoded_messages(topics=["/lidar/points"])):
                pc: PointCloud = items[3]
                scan = self.pointcloud_to_numpy(pc)[:, :2]

                # Get telemetry
                if i < len(self.telem) and self.telem[i][0] is not None:
                    curr_telem = self.telem[i]
                    last_telem = curr_telem
                else:
                    curr_telem = last_telem

                rpm = curr_telem[0]["rpm"]
                steer = curr_telem[1]

                # Calculate odometry
                dx, v = self.calc_odom(rpm, 1 / 30, odom[2], steer)
                odom += dx

                # Store diagnostics
                self.rpms.append(rpm)
                self.speeds.append(v)
                self.steering_angles.append(steer)
                self.positions.append(odom.copy())
                self.scan_sizes.append(len(scan))

                # Scan range statistics
                if len(scan) > 0:
                    ranges = np.linalg.norm(scan, axis=1)
                    self.scan_ranges.append({
                        'min': np.min(ranges),
                        'max': np.max(ranges),
                        'mean': np.mean(ranges)
                    })

        self.positions = np.array(self.positions)
        self._print_diagnostics()
        self._plot_diagnostics()

    def _print_diagnostics(self):
        """Print diagnostic information"""
        print("Data Analysis:")
        print(f"  Total frames: {len(self.rpms)}")
        print()

        print("RPM Statistics:")
        print(f"  Min: {np.min(self.rpms):.1f}")
        print(f"  Max: {np.max(self.rpms):.1f}")
        print(f"  Mean: {np.mean(self.rpms):.1f}")
        print(f"  Std: {np.std(self.rpms):.1f}")
        print()

        print("Speed Statistics (m/s):")
        print(f"  Min: {np.min(self.speeds):.3f}")
        print(f"  Max: {np.max(self.speeds):.3f}")
        print(f"  Mean: {np.mean(self.speeds):.3f}")
        print(f"  Std: {np.std(self.speeds):.3f}")
        print()

        print("Steering Angle Statistics (degrees):")
        print(f"  Min: {np.min(self.steering_angles):.1f}")
        print(f"  Max: {np.max(self.steering_angles):.1f}")
        print(f"  Mean: {np.mean(self.steering_angles):.1f}")
        print(f"  Std: {np.std(self.steering_angles):.1f}")
        print()

        print("LiDAR Scan Statistics:")
        print(f"  Min points per scan: {np.min(self.scan_sizes)}")
        print(f"  Max points per scan: {np.max(self.scan_sizes)}")
        print(f"  Mean points per scan: {np.mean(self.scan_sizes):.1f}")
        print(f"  Std points per scan: {np.std(self.scan_sizes):.1f}")

        # Check for scan consistency issues
        scan_variation = np.std(self.scan_sizes)
        if scan_variation > 50:
            print(f"  ⚠️  WARNING: Large scan size variation ({scan_variation:.1f})")
            print("     This can cause SLAM issues!")
        print()

        print("Range Statistics (meters):")
        if len(self.scan_ranges) > 0:
            mean_ranges = [r['mean'] for r in self.scan_ranges]
            max_ranges = [r['max'] for r in self.scan_ranges]
            print(f"  Mean range: {np.mean(mean_ranges):.2f}m")
            print(f"  Max range: {np.max(max_ranges):.2f}m")
        print()

        print("Total Distance Traveled:")
        total_dist = 0
        for i in range(1, len(self.positions)):
            total_dist += np.linalg.norm(self.positions[i, :2] - self.positions[i - 1, :2])
        print(f"  {total_dist:.2f} meters")
        print()

        # Odometry sanity checks
        print("Odometry Sanity Checks:")

        # Check for excessive speeds
        max_reasonable_speed = 5.0  # m/s
        if np.max(self.speeds) > max_reasonable_speed:
            print(f"  ⚠️  WARNING: Very high speeds detected ({np.max(self.speeds):.2f} m/s)")
            print("     Check wheel diameter and gear ratio!")

        # Check for zero movement
        if total_dist < 1.0:
            print(f"  ⚠️  WARNING: Very little movement detected ({total_dist:.2f}m)")
            print("     Robot might not be moving or odometry is broken!")

        # Check for drift
        final_pos = self.positions[-1]
        if np.abs(final_pos[2]) > np.pi / 2:  # More than 90 degrees rotation
            print(f"  ⚠️  WARNING: Large rotation detected ({np.rad2deg(final_pos[2]):.1f}°)")
            print("     Check steering calibration!")

        print("=" * 60)

    def _plot_diagnostics(self):
        """Create diagnostic plots"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('SLAM Odometry Diagnostics', fontsize=16)

        # Plot 1: RPM over time
        ax = axes[0, 0]
        ax.plot(self.rpms)
        ax.set_title('RPM vs Frame')
        ax.set_xlabel('Frame')
        ax.set_ylabel('RPM')
        ax.grid(True)

        # Plot 2: Speed over time
        ax = axes[0, 1]
        ax.plot(self.speeds)
        ax.set_title('Speed vs Frame')
        ax.set_xlabel('Frame')
        ax.set_ylabel('Speed (m/s)')
        ax.grid(True)

        # Plot 3: Steering angle over time
        ax = axes[0, 2]
        ax.plot(self.steering_angles)
        ax.set_title('Steering Angle vs Frame')
        ax.set_xlabel('Frame')
        ax.set_ylabel('Angle (degrees)')
        ax.grid(True)

        # Plot 4: Trajectory (X-Y)
        ax = axes[1, 0]
        ax.plot(self.positions[:, 0], self.positions[:, 1], 'b-', linewidth=2)
        ax.plot(self.positions[0, 0], self.positions[0, 1], 'go', markersize=10, label='Start')
        ax.plot(self.positions[-1, 0], self.positions[-1, 1], 'ro', markersize=10, label='End')
        ax.set_title('Odometry Trajectory')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.axis('equal')
        ax.grid(True)
        ax.legend()

        # Plot 5: Scan point count
        ax = axes[1, 1]
        ax.plot(self.scan_sizes)
        ax.set_title('LiDAR Points per Scan')
        ax.set_xlabel('Frame')
        ax.set_ylabel('Number of Points')
        ax.grid(True)

        # Plot 6: Heading over time
        ax = axes[1, 2]
        ax.plot(np.rad2deg(self.positions[:, 2]))
        ax.set_title('Heading vs Frame')
        ax.set_xlabel('Frame')
        ax.set_ylabel('Heading (degrees)')
        ax.grid(True)

        plt.tight_layout()
        plt.show()


def main():
    # Create diagnostics object
    diag = OdometryDiagnostics()

    print("Running diagnostics on VESC odometry and LiDAR data...")
    print()

    # Run analysis
    diag.analyze_data()

    print("\nRecommendations:")
    print("1. If speeds look wrong, check wheel_diameter and gear_ratio")
    print("2. If trajectory looks curved when driving straight, check steering zero point")
    print("3. If scan sizes vary a lot, your LaserScan conversion needs fixing")
    print("4. Compare odometry trajectory to actual robot path")
    print("5. If SLAM fails, try reducing translation_std and rotation_std")


if __name__ == '__main__':
    main()