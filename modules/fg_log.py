import foxglove as fg
from foxglove.channels import PoseInFrameChannel, GridChannel, FrameTransformChannel, PointCloudChannel
from foxglove.schemas import (
    PoseInFrame,
    Pose,
    Quaternion,
    Timestamp,
    Grid,
    Vector2,
    Vector3,
    FrameTransform,
    PackedElementField,
    PackedElementFieldNumericType,
    PointCloud,
)
import numpy as np
DEFAULT_POSE = Pose(position=Vector3(x=0, y=0, z=0),
                    orientation=Quaternion(x=0, y=0, z=0, w=1))

def convert_2d_to_3d_pose(x, y, theta):
    half_theta = theta * 0.5
    qz = np.sin(half_theta)
    qw = np.cos(half_theta)
    return Pose(
        position=Vector3(x=x, y=y, z=0.0),
        orientation=Quaternion(x=0.0, y=0.0, z=qz, w=qw)
    )

class FoxGloveLogger:
    def __init__(self, filename):
        self.writer = fg.open_mcap(filename, allow_overwrite=True)
        self.server = fg.start_server(host="0.0.0.0")

        self.tf_channel = FrameTransformChannel("/tf")
        self.pose_channel = PoseInFrameChannel("/pose")
        # Point cloud channel instead of LaserScanChannel
        self.lidar_channel = PointCloudChannel("/lidar/points")
        self.map_channel = GridChannel("/map")

    def log_tf(self, parent, child, pose):
        """
        parent: str (e.g., 'map')
        child: str (e.g., 'base_link')
        pose:  [x, y, theta]
        """
        x, y, theta = pose
        position = Vector3(x=x, y=y, z=0.0)
        orientation = Quaternion(x=0.0, y=0.0, z=np.sin(theta / 2), w=np.cos(theta / 2))

        tf_msg = FrameTransform(
            timestamp=Timestamp.now(),
            parent_frame_id=parent,
            child_frame_id=child,
            translation=position,
            rotation=orientation
        )
        self.tf_channel.log(tf_msg)

    def log(self, pose: np.ndarray, grid: np.ndarray, resolution: float, scan: np.ndarray):
        """
        Logs the current SLAM state to the foxglove server.
        :param pose: 2D pose in meters, centered.
        :param grid: 2D square array of occupancy grid. Expects values to be 0-1.
        :param resolution: Meters per pixel, or coefficient of pixel to meter conversion.
        :param scan: 2D array [range, angle, intensity] in meters/radians. Angles do NOT need
                     to be equally spaced.
        :return:
        """
        timestamp = Timestamp.now()
        self.log_tf("map", "base_link", pose)
        self.log_tf("base_link", "lidar", [0, 0, 0])
        pose = convert_2d_to_3d_pose(*pose)
        pose_msg = PoseInFrame(
            timestamp=timestamp,
            frame_id="map",
            pose=pose,
        )

        flat = (grid * 255).astype(np.uint8).flatten()
        h, w = grid.shape
        cell_stride = 1  # bytes per cell
        row_stride = w * cell_stride
        origin_x = - (w * resolution) / 2.0
        origin_y = - (h * resolution) / 2.0
        map_center = Pose(
            position=Vector3(x=origin_x, y=origin_y, z=0),
            orientation=Quaternion(x=0, y=0, z=0, w=1)
        )
        grid_msg = Grid(
            timestamp=Timestamp.now(),
            frame_id="map",
            pose=map_center,
            column_count=w,
            cell_size=Vector2(x=resolution, y=resolution),
            row_stride=row_stride,
            cell_stride=cell_stride,
            fields=[
                PackedElementField(
                    name="occupancy",
                    offset=0,
                    type=PackedElementFieldNumericType.Uint8
                )
            ],
            data=flat.tobytes()
        )

        # Build point cloud from [range, angle, intensity]
        # scan shape: (N, 3) -> [r, theta, intensity]
        ranges = scan[:, 0]
        angles = scan[:, 1]
        intensities = scan[:, 2]

        # Polar -> Cartesian in lidar frame
        xs = ranges * np.cos(angles)
        ys = ranges * np.sin(angles)
        zs = np.zeros_like(xs)

        # Pack as [x, y, z, intensity] float32
        points = np.stack([xs, ys, zs, intensities], axis=1).astype(np.float32)
        point_stride = points.shape[1] * 4  # 4 bytes per float32

        pointcloud_msg = PointCloud(
            timestamp=Timestamp.now(),
            frame_id="lidar",
            pose=DEFAULT_POSE,
            point_stride=point_stride,
            fields=[
                PackedElementField(
                    name="x",
                    offset=0,
                    type=PackedElementFieldNumericType.Float32,
                ),
                PackedElementField(
                    name="y",
                    offset=4,
                    type=PackedElementFieldNumericType.Float32,
                ),
                PackedElementField(
                    name="z",
                    offset=8,
                    type=PackedElementFieldNumericType.Float32,
                ),
                PackedElementField(
                    name="intensity",
                    offset=12,
                    type=PackedElementFieldNumericType.Float32,
                ),
            ],
            data=points.tobytes(),
        )

        self.pose_channel.log(pose_msg)
        self.map_channel.log(grid_msg)
        self.lidar_channel.log(pointcloud_msg)

    def log_fixed(self, pose: np.ndarray, grid: np.ndarray, resolution: float, scan: np.ndarray):
        timestamp = Timestamp.now()

        # --------------------------
        # Correct: keep 2D and 3D poses separate
        # --------------------------
        pose2d = pose  # (x, y, theta)
        x, y, theta = pose2d
        pose3d = convert_2d_to_3d_pose(x, y, theta)

        # --------------------------
        # Correct: TF publication
        # --------------------------
        # map -> base_link
        self.log_tf("map", "base_link", pose2d)

        # base_link -> lidar
        # keep consistent naming with your ROS TF tree
        self.log_tf("base_link", "lidar", [0.0, 0.0, 0.0])

        pose_msg = PoseInFrame(
            timestamp=timestamp,
            frame_id="map",
            pose=pose3d,
        )

        # --------------------------
        # Correct: Grid origin = (0,0) in map frame
        # slam_toolbox places map origin in map frame already
        # --------------------------
        flat = (grid * 255).astype(np.uint8).flatten()
        h, w = grid.shape
        cell_stride = 1
        row_stride = w * cell_stride
        origin_x = - (w * resolution) / 2.0
        origin_y = - (h * resolution) / 2.0
        map_center = Pose(
            position=Vector3(x=origin_x, y=origin_y, z=0),
            orientation=Quaternion(x=0, y=0, z=0, w=1)
        )

        grid_msg = Grid(
            timestamp=timestamp,
            frame_id="map",
            pose=map_center,
            column_count=w,
            cell_size=Vector2(x=resolution, y=resolution),
            row_stride=row_stride,
            cell_stride=cell_stride,
            fields=[
                PackedElementField(
                    name="occupancy",
                    offset=0,
                    type=PackedElementFieldNumericType.Uint8
                )
            ],
            data=flat.tobytes(),
        )

        # --------------------------
        # Point cloud
        # --------------------------
        ranges = scan[:, 0]
        angles = scan[:, 1]
        intensities = scan[:, 2]

        xs = ranges * np.cos(angles)
        ys = ranges * np.sin(angles)
        zs = np.zeros_like(xs)

        points = np.stack([xs, ys, zs, intensities], axis=1).astype(np.float32)
        point_stride = points.shape[1] * 4
        pointcloud_msg = PointCloud(
            timestamp=timestamp,
            frame_id="lidar",
            pose=DEFAULT_POSE,
            point_stride=point_stride,
            fields=[
                PackedElementField(
                    name="x",
                    offset=0,
                    type=PackedElementFieldNumericType.Float32,
                ),
                PackedElementField(
                    name="y",
                    offset=4,
                    type=PackedElementFieldNumericType.Float32,
                ),
                PackedElementField(
                    name="z",
                    offset=8,
                    type=PackedElementFieldNumericType.Float32,
                ),
                PackedElementField(
                    name="intensity",
                    offset=12,
                    type=PackedElementFieldNumericType.Float32,
                ),
            ],
            data=points.tobytes(),
        )
        # --------------------------
        # Publish everything
        # --------------------------
        self.pose_channel.log(pose_msg)
        self.map_channel.log(grid_msg)
        self.lidar_channel.log(pointcloud_msg)
