from matplotlib import pyplot as plt
import cv2
import numpy as np
from modules.custom_sim import RobotSimulation, wall_following
from modules.fastslam_gpu import SLAM
from modules.tools import normalize_angle, opencv_to_gif
import msgpack
import foxglove as fg
from foxglove.channels import PoseInFrameChannel, LaserScanChannel, GridChannel, FrameTransformChannel
from foxglove.schemas import PoseInFrame, Pose, Vector3, Quaternion, Timestamp, LaserScan, Grid, Vector2, Vector3, FrameTransform, PackedElementField, PackedElementFieldNumericType
import time
DEFAULT_POSE = Pose(position=Vector3(x=0, y=0, z=0),
                  orientation=Quaternion(x=0, y=0, z=0, w=1))

# -----------------------
# Pose conversion helper
# -----------------------
def convert_2d_to_3d_pose(x, y, theta):
    half_theta = theta * 0.5
    qz = np.sin(half_theta)
    qw = np.cos(half_theta)
    return Pose(
        position=Vector3(x=x, y=y, z=0.0),
        orientation=Quaternion(x=0.0, y=0.0, z=qz, w=qw)
    )

# -----------------------
# Foxglove setup
# -----------------------
filename = "test_recording.mcap"
writer = fg.open_mcap(filename, allow_overwrite=True)
server = fg.start_server(host="0.0.0.0")

tf_channel = FrameTransformChannel("/tf")
pose_channel = PoseInFrameChannel("/pose")
lidar_channel = LaserScanChannel("/lidar/points")
map_channel = GridChannel("/map")

translation_std = 1.0
rotation_std = np.deg2rad(10.0)

# -----------------------
# Logging functions
# ----------------------
def log_tf(parent, child, pose):
    """
    parent: str (e.g., 'map')
    child: str (e.g., 'base_link')
    pose:  [x, y, theta]
    """
    x, y, theta = pose
    position = Vector3(x=x, y=y, z=0.0)
    orientation = Quaternion(x=0.0, y=0.0, z=np.sin(theta/2), w=np.cos(theta/2))

    tf_msg = FrameTransform(
        timestamp=Timestamp.now(),
        parent_frame_id=parent,
        child_frame_id=child,
        translation=position,
        rotation=orientation
    )
    tf_channel.log(tf_msg)

def log_state(pose, grid: np.ndarray, resolution, scan):
    timestamp = Timestamp.now()
    log_tf("map", "base_link", pose)
    log_tf("base_link", "lidar", [0, 0, 0])
    pose = convert_2d_to_3d_pose(*pose)
    pose_msg = PoseInFrame(
        timestamp=timestamp,
        frame_id="map",
        pose=pose,
    )

    flat = (grid*255).astype(np.uint8).flatten()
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

    start_angle = scan[0, 1]
    end_angle = scan[-1, 1]
    ranges = list(scan[:, 0])
    intensities = list(scan[:, 2])

    scan_msg = LaserScan(
        timestamp=Timestamp.now(),
        frame_id="lidar",
        pose=DEFAULT_POSE,
        start_angle=start_angle,
        end_angle=end_angle,
        ranges=ranges,
        intensities=intensities
    )

    pose_channel.log(pose_msg)
    map_channel.log(grid_msg)
    lidar_channel.log(scan_msg)




# -----------------------
# SLAM + simulation loop
# -----------------------
slam = SLAM(40, 700, 30, 0.7, (translation_std, translation_std, rotation_std), thick_register=True, lo=0.85)

with open("../data/hall/scans.mpk", "rb") as f:
    scans = msgpack.load(f)
with open("../data/hall/states.mpk", "rb") as f:
    states = msgpack.load(f)

for i in range(len(scans)):
    scan, state = np.array(scans[i]), states[i]
    v, gamma, *odom, dt = state
    pose, weight, map = slam.update(np.array(odom), scan)
    pose[:2] -= map.map_center
    pose[:2] *= map.px2m
    # Log everything
    log_state(pose, map.map, map.resolution, scan)

    # Visualize if needed
    frame = slam.animate_alpha(False)
    cv2.imshow("FastSLAM", frame)
    cv2.waitKey(1)
