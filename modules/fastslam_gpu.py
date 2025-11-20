from time import time
import cv2
import numpy as np
from modules.mapping import Map
from modules.cu_modules import icp, cp, update_map
from modules.tools import normalize_angle
import matplotlib.pyplot as plt
# TODO: work on mapping next. First getting it up and running, then reducing to uint8 and fp32
# TODO: let's keep the poses in pixel space. At the end of the day, it's all pixel ops.

cp.set_printoptions(suppress=True, precision=6)


# Stable, unit-consistent motion noise (pixels for x/y, radians for theta)
# Sigma parameters are standard deviations per step in their respective units.
# Noise does NOT scale quadratically with motion to avoid blow-ups/NaNs.
def get_movement_noise(sigma_x, sigma_y, sigma_theta, dx, dy, dtheta, n_particles):
    """
    Generate zero-mean Gaussian noise for odometry update.
    Inputs dx, dy are in pixels; dtheta in radians. Sigmas are std-devs in the same units.
    """
    # Optionally scale a bit with motion magnitude to reflect dead-reckoning uncertainty
    trans_mag = float(abs(dx) + abs(dy))
    ang_mag = float(abs(dtheta))
    # Keep a modest, bounded scaling to remain stable
    scale_t = 1.0 + 0.05 * min(trans_mag, 50.0)
    scale_r = 0.05 * min(ang_mag, 1.0)

    sx = max(1e-6, sigma_x) * scale_t
    sy = max(1e-6, sigma_y) * scale_t
    sth = max(1e-6, sigma_theta) * scale_r

    noise_x = cp.random.normal(0, sx, n_particles)
    noise_y = cp.random.normal(0, sy, n_particles)
    noise_theta = cp.random.normal(0, sth, n_particles)
    return cp.array([noise_x, noise_y, noise_theta])

class ParticleSystem:
    """Class to efficiently manage all particles using vectorized operations"""

    def __init__(self, num_particles, map_size=400, map_m=20, conf=0.51):
        """
        Initialize particle system with vectorized storage

        Args:
            num_particles: Number of particles to maintain
            map_size: Size of occupancy grid in cells (width, height)
            map_m: Map size in meters
        """
        # Store poses as a single NumPy array [x, y, theta] for each particle
        self.map_center = [map_size // 2, map_size // 2]
        self.poses = cp.ones((num_particles, 3))
        self.poses[:, :2] *= map_size // 2
        self.poses[:, 2] = 0
        self.weights = cp.ones(num_particles) / num_particles
        self.errors = cp.zeros(num_particles)
        # Maps are still stored individually (can't easily vectorize heterogeneous objects)
        self.map_arrs = cp.full((num_particles, map_size, map_size), 0.5, dtype=cp.float32)
        # Store map parameters
        self.map_size = map_size
        self.map_m = map_m
        self.conf = conf

    def get_particle(self, index):
        """Get particle data as a tuple (pose, weight, map)"""
        return (cp.asnumpy(self.poses[index]), cp.asnumpy(self.weights[index]),
                Map(cp.asnumpy(self.map_arrs[index]), self.map_m, self.conf))

    def set_particle(self, index, pose, weight, map_obj=None):
        """Set particle data"""
        self.poses[index] = pose
        self.weights[index] = weight
        if map_obj is not None:
            self.map_arrs[index] = map_obj

    def copy_particle(self, source_idx, target_idx):
        """Copy a particle from source to target index"""
        self.poses[target_idx] = self.poses[source_idx].copy()
        self.weights[target_idx] = self.weights[source_idx]
        # Deep copy the map
        self.map_arrs[target_idx] = self.map_arrs[source_idx].copy()

    def __getitem__(self, idx):
        return self.get_particle(idx)

# TODO: add smooth initialization. Pass in an initial LiDAR scan, either by a dedicated method
# or ignoring movement in the first iteration.
class SLAM:
    def __init__(self, n_particles, map_px, map_m, resample_threshold=0.5, odom_noise=(10, 10, 10),
                 lo = 0.8,
                 max_laser_dist=cp.inf,
                 thick_register=False
                 ):
        """
        Particle Filter SLAM (or GMapping) implementation in python, with some assistance from CUDA.
        :param n_particles: The desired number of particles, or guesses to use.
        :param map_px: The desired size of the map in pixels. Note that the map will always be square.
        :param map_m: The expected size of the world in meters. This affects a lot of things, so make sure it's correct!
        :param resample_threshold:
        :param odom_noise:
        :param lo: Likelihood of occupancy increment
        :param max_laser_dist: pretty self-explanatory
        :param thick_register: lmao
        """
        self.n_particles = n_particles
        self.map_px = map_px
        self.map_m = map_m
        self.resample_threshold = resample_threshold
        self.particles = ParticleSystem(n_particles, map_px, map_m)

        self.best_particle_idx = 0
        self.odom_noise = odom_noise
        self.mld = max_laser_dist
        self.thick = thick_register

        # Coordinate conversion functions (STANDARDIZED)
        self.m2px_scale = map_px / map_m
        self.px2m_scale = map_m / map_px

        # Log-odds parameters
        self.lo = lo

        self.prev_scan = None
        self.x0_guess = cp.zeros(3)
        self.ctr = cp.array(self.particles.map_center)

    def m2px(self, x_m, y_m):
        """Convert meters to pixel coordinates"""
        return (x_m * self.m2px_scale, y_m * self.m2px_scale)

    def px2m(self, x_px, y_px):
        """Convert pixel coordinates to meters"""
        return (x_px * self.px2m_scale, y_px * self.px2m_scale)

    def update(self, odom, scan):
        """
        Updates the particle filter with the given odometry and LiDAR scan data.
        :param odom: Expected to be the difference in movement between the current and previous odometry reading ([dx, dy, dtheta])
        :param scan: The 2D lidar scan in cartesian coordinates, as a Nx2-shaped array (in METERS, robot frame)
        :return: The estimated best particle's pose, weight and map (object) in that order.
        """
        self.scan = cp.asarray(scan*self.m2px_scale)
        # We could add the map center to the scan directly, or to the poses when transforming
        # 2: Update each particle with the scan
        if self.prev_scan is not None:  # to ensure initialization :)
            # yes. this does everything.
            self.predict_particle_motion(odom)
            icp(self.scan, self.particles.map_arrs, self.particles.poses, self.particles.weights, 0, sigma_z=1.25)
        self.particles.poses[:, 2] = normalize_angle(self.particles.poses[:, 2])
        self.prev_scan = scan  # TODO: do we REALLY need to copy the entire scan?
        self.update_maps(self.scan)
        # 3: Normalize weights
        total_weight = cp.sum(self.particles.weights)
        if total_weight > 0:
            self.particles.weights /= total_weight
        else:
            self.particles.weights = cp.full(self.n_particles, 1/self.n_particles)

        # 4: Check if resampling is needed
        # n_eff = 1.0 / cp.sum(self.particles.weights ** 2)
        # if n_eff < self.n_particles * self.resample_threshold:  # this seems wrong.
        #     self.resample_particles()
        self.best_particle_idx = cp.argmax(self.particles.weights)
        return self.particles.get_particle(self.best_particle_idx)

    def predict_particle_motion(self, odom):  # TODO: check if this motion model is fine.
        """
        Apply motion model with noise to all particles
        Assumes odom is in world coordinates [dx, dy, dtheta]
        """
        dx, dy, dtheta = odom
        dx, dy = self.m2px(dx, dy)
        n_particles = self.n_particles

        # Extract current orientations
        theta = self.particles.poses[:, 2]
        noise_x, noise_y, noise_theta = get_movement_noise(*self.odom_noise, dx, dy, dtheta, n_particles=n_particles)
        # If odometry is in robot frame, transform to world frame

        # dx = dx * np.cos(theta) - dy * np.sin(theta)
        # dy = dx * np.sin(theta) + dy * np.cos(theta)
        self.particles.poses[:, 0] += dx + noise_x
        self.particles.poses[:, 1] += dy + noise_y
        self.particles.poses[:, 2] += dtheta + noise_theta

        # Normalize angles to [-pi, pi]
        self.particles.poses[:, 2] = cp.arctan2(
            cp.sin(self.particles.poses[:, 2]),
            cp.cos(self.particles.poses[:, 2])
        )

    def update_maps(self, scan):
        """
        Updates every particle's map on GPU with the current lidar scan. Assumes EVERYTHING is on pixels.
        """
        # the update takes in scans and poses in pixels, which works well for us
        update_map(scan, self.particles.map_arrs, self.particles.poses, self.lo, self.thick)



    def resample_particles(self):
        """Resample particles using systematic resampling"""
        print("Resampling...")

        # Create new particle system
        new_particles = ParticleSystem(self.n_particles, self.map_px, self.map_m)

        # Systematic resampling
        cum_weights = cp.cumsum(self.particles.weights)
        step = 1.0 / self.n_particles
        r = cp.random.uniform(0, step)

        indices = cp.zeros(self.n_particles, dtype=int)
        for i in range(self.n_particles):
            u = r + i * step
            indices[i] = cp.searchsorted(cum_weights, u)

        # Copy resampled particles
        for new_idx, old_idx in enumerate(indices):
            new_particles.poses[new_idx] = self.particles.poses[old_idx].copy()
            new_particles.map_arrs[new_idx] = self.particles.map_arrs[old_idx].copy()
            new_particles.weights[new_idx] = 1.0 / self.n_particles

        self.particles = new_particles

    def animate(self, show=False):
        best_pose, _, map = self.particles.get_particle(self.best_particle_idx)
        img = map.animate(show=False)
        # Draw all particles
        for p_pose in self.particles.poses:
            px, py = self.m2px(p_pose[0], p_pose[1])
            px_map = int(px + map.map_center[0])
            py_map = int(py + map.map_center[1])
            if 0 <= px_map < img.shape[1] and 0 <= py_map < img.shape[0]:
                cv2.circle(img, (px_map, py_map), 3, (0, 0, 255), -1)
        px, py = self.m2px(*best_pose[:2])
        px_map = int(px + map.map_center[0])
        py_map = int(py + map.map_center[1])
        if 0 <= px_map < img.shape[1] and 0 <= py_map < img.shape[0]:
            cv2.circle(img, (px_map, py_map), 3, (0, 255, 0), -1)
        if show:
            cv2.imshow("Map", img)
            cv2.waitKey(1)
        else:
            return img

    def animate_alpha(self, show=True):
        best_pose, _, map = self.particles.get_particle(self.best_particle_idx)

        # Base map image (BGR)
        img = map.animate(show=False)
        # Create transparent overlay (same size, 3-channel BGR)
        overlay = np.zeros_like(img, dtype=np.uint8)
        alpha_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)

        # Normalize weights to [0, 1] for blending
        weights = self.particles.weights
        max_weight = np.max(weights)
        alpha_values = weights / max_weight if max_weight > 0 else weights

        for i, p_pose in enumerate(self.particles.poses):
            px, py = p_pose[:2]# self.m2px(p_pose[0], p_pose[1])
            px_map = int(px)
            py_map = int(py)
            if 0 <= px_map < img.shape[1] and 0 <= py_map < img.shape[0]:
                alpha = float(alpha_values[i])
                cv2.circle(overlay, (px_map, py_map), 3, (0, 0, 255), -1)
                cv2.circle(alpha_mask, (px_map, py_map), 3, alpha, -1)

        # Blend overlay using the alpha mask
        alpha_mask = alpha_mask[:, :, np.newaxis]  # HxWx1
        img_blended = (overlay * alpha_mask + img * (1 - alpha_mask)).astype(np.uint8)

        # Draw best particle in solid green
        px, py = self.m2px(*best_pose[:2])
        px_map = int(px + map.map_center[0])
        py_map = int(py + map.map_center[1])
        if 0 <= px_map < img.shape[1] and 0 <= py_map < img.shape[0]:
            cv2.circle(img_blended, (px_map, py_map), 3, (0, 255, 0), -1)
        if show:
            cv2.imshow("Map", img_blended)
            cv2.waitKey(1)
        else:
            return img_blended
