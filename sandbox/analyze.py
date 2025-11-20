from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from foxglove.schemas import PointCloud
import matplotlib.pyplot as plt
import msgpack
from modules.fastslam_gpu import SLAM, np
translation_std = 0.5
rotation_std = np.deg2rad(25.0)
data_dir = "../data/sm_run1/"

slam = SLAM(20, 700, 100, 0.7, (translation_std, translation_std, rotation_std), thick_register=True)
pose = slam.particles.get_particle(0)[0]  # get an initial pose for calculations.
odom = np.array([0, 0, 0], dtype=np.float32)
fig, ax = plt.subplots()
with open(data_dir + "telem.msgpack", "rb") as f:
    telem = msgpack.unpack(f)
    last_telem = telem[0]


def pointcloud_to_numpy(point_cloud):
    """
    Convert Foxglove PointCloud protobuf message to numpy array

    Args:
        point_cloud: Foxglove PointCloud protobuf message

    Returns:
        numpy array with shape (n_points, n_fields) containing the lidar scan data
    """
    return np.frombuffer(point_cloud.data, dtype=np.float32).reshape(-1, 4)


def calc_odom(rpm, dt, theta = 0, steer=0):
    v = rpm * (np.pi*0.038/(60*11.838))
    steer = np.deg2rad(steer)
    print(v, steer)
    dx = v * np.cos(theta)
    dy = v * np.sin(theta)
    dtheta = v/0.324 * np.tan(steer)
    return np.array([dx, dy, dtheta])*dt

def get_telem(i=0):
    global last_telem
    curr = telem[i]
    if curr[0] is None:
        return last_telem
    last_telem = curr
    return curr

last_v = 0
with open(data_dir + "full_ctrl_demo.mcap", "rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    print(reader.get_header(), reader.get_summary().statistics)
    for i, items in enumerate(reader.iter_decoded_messages(topics=["/lidar/points"])):
        pc: PointCloud = items[3]
        scan = pointcloud_to_numpy(pc)[:, :2]
        readings = get_telem(i)
        dx = calc_odom(readings[0]["rpm"], 1/30, odom[2], readings[1])
        odom += dx
        pose, weight, map = slam.update(np.array(odom), scan)
        slam.animate_alpha(True)

