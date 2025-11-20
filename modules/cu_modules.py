import cupy as cp
import numpy as np
from cupyx.scipy.ndimage import distance_transform_edt, map_coordinates
import matplotlib.pyplot as plt
# TODO: adapt to work with uint8 and fp32.
# TODO: work on mapping next. First getting it up and running, then reducing to uint8 and fp32
# TODO: we can add weights dependent on the certainty of the correlation.
fig, match_ax = plt.subplots()

def icp(scan, maps, poses, weights, ax=None, sigma_z=1.0, max_dist=100, max_iter=15):
    # Precompute distance transform and normalized gradients (per-particle)
    scan = cp.asarray(scan)
    edts, gy, gx = get_map_tools(maps)

    for iter in range(max_iter):
        # Get correspondences (returns q1s in meters, normals unit length)
        q1s, n = get_correlations(scan, maps, poses, ax, edts, gy, gx)

        # Update transform in pixel domain
        poses, errors, update_iters = normal_update_transform(scan, q1s, n, poses, max_dist)
        #if update_iters < 3:
        #    break
    # --- compute FastSLAM measurement weights ---
    log_w = -errors / (2.0 * sigma_z ** 2)
    log_w -= cp.max(log_w)  # stabilize exponentiation
    weights[:] = cp.exp(log_w)
    weights /= cp.sum(weights) + 1e-12

def get_map_tools(maps):
    edts = distance_transform_edt((maps < 0.55).astype(cp.int32))
    gy, gx = cp.gradient(edts, axis=(1, 2))  # gy = dΦ/dy, gx = dΦ/dx
    return edts, gy, gx

def ldim_transform(pts, poses, get_mat=False):
    Rs = cp.array([[cp.cos(poses[:, 2]), -cp.sin(poses[:, 2])],
                   [cp.sin(poses[:, 2]), cp.cos(poses[:, 2])]])
    ts = cp.array([poses[:, 0], poses[:, 1]]).T
    if get_mat:
        return (pts @ Rs).T + ts[:, None, :], Rs
    return (pts @ Rs).T + ts[:, None, :]

def normal_update_transform(pts, q1s, n, poses, max_len=5):
    """
    Update the ICP transform based on the correlations, and the current scan.
    Points, poses and correlations must all be in pixel frame
    :param pts: Nx2 array of 2 points from a lidar scan
    :param q1s: PxNx2 array of first correlated point
    :param n: PxNx2 array of normal of q1
    :param poses: Px3 array of poses
    :param max_len: float determining the maximum point-to-line distance (also used for robust loss scale)
    :return: updated poses, per-particle robust MSE error, iterations performed
    """

    # Transform and solve with robust weighting (Huber) on point-to-line residuals
    huber_delta = max_len * 1.0  # scale for robust loss
    eps = 1e-9

    for i in range(10):
        pts_part, jac_diff = ldim_transform(pts, poses, get_mat=True)
        # Residual: signed point-to-line distance along normal
        dist = cp.sum((pts_part - q1s) * n, axis=2)  # (P, N)

        # Inlier mask by hard distance gate
        valid = (cp.abs(dist) < max_len)

        # Jacobian terms for small angle update (reuse existing pattern)
        jac_diff[1] *= -1
        jac = (pts @ jac_diff).T  # (P, N, 2)
        mu = cp.sum(jac * n[:, :, ::-1], axis=2)  # (P, N)
        vectors = cp.dstack((n, mu))  # (P, N, 3) -> [nx, ny, J_theta]

        # Robust Huber weights per correspondence
        abs_r = cp.abs(dist)
        w_r = cp.where(abs_r <= huber_delta, 1.0, huber_delta / (abs_r + eps))  # (P, N)
        # Combine with validity mask
        w = w_r * valid

        # Build normal equations with weights
        w_expand = w[:, :, None]  # (P, N, 1)
        v_w = vectors * cp.sqrt(w_expand)  # pre-weighted vectors
        # H = sum_i w_i v_i v_i^T
        H = cp.einsum('pni,pnj->pij', v_w, v_w)  # (P, 3, 3)
        # b = - sum_i w_i r_i v_i
        b = -cp.einsum('pn,pni->pi', (w * dist), vectors)  # (P, 3)

        dx = cp.linalg.solve(H, b)
        poses += dx

        if cp.all(cp.linalg.norm(dx, axis=1) < 1e-3):
            break

    # Final robust error per particle: weighted MSE of residuals
    abs_r = cp.abs(dist)
    w_r = cp.where(abs_r <= huber_delta, 1.0, huber_delta / (abs_r + eps))
    w = w_r * valid
    w_sum = cp.sum(w, axis=1) + eps
    mse = cp.sum(w * (dist ** 2), axis=1) / w_sum

    return poses, mse, i

def get_correlations(scan, maps, poses, ax, edts, gy, gx):
    """
    Fast one-pass correspondence computation using precomputed EDT and gradients.
    Vectorized across all particles (no Python loops).

    Parameters
    ----------
    scan : (N,2) float32 cupy array
        Scan points in local coordinates (pixel units).
    maps : (P,H,W) uint8/bool cupy array
        Occupancy maps (1 = obstacle, 0 = free).
    poses : (P,3) float32 cupy array
        [x, y, theta] poses per particle (pixel coordinates).
    ax : matplotlib axis (optional)
        For visualization (can be None).
    edts, gy, gx : (P,H,W) float32 cupy arrays
        Euclidean distance transform and its gradients.

    Returns
    -------
    q1s : (P,N,2) float32 cupy array
        Closest points (in map pixel coordinates) for each scan point.
    normals : (P,N,2) float32 cupy array
        Normals at q1 (unit vectors in pixel space).
    """

    P, H, W = maps.shape
    N = scan.shape[0]

    # Transform scan points into each particle's map pixel coordinates
    transformed_scans = ldim_transform(scan, poses)  # (P,N,2)

    # --- Vectorized batched sampling setup ---
    # coords expected as (P, 2, N) in [y, x] pixel space
    coords = cp.stack([transformed_scans[...,1], transformed_scans[...,0]]).transpose(1,0,2)

    # Flatten maps (each particle occupies a vertical band of H rows)
    edts_big = edts.reshape(P*H, W)
    gx_big   = gx.reshape(P*H, W)
    gy_big   = gy.reshape(P*H, W)

    # Offset y-coordinates per particle
    y = coords[:, 0, :] + (cp.arange(P)[:, None] * H)
    x = coords[:, 1, :]
    y_flat = y.ravel()
    x_flat = x.ravel()

    # Combined coords for batch sampling
    coords_big = cp.stack([y_flat, x_flat])

    # --- Single-pass interpolation (one kernel per field) ---
    current_dist = map_coordinates(edts_big, coords_big, order=1).reshape(P, N)
    current_gx   = map_coordinates(gx_big,   coords_big, order=1).reshape(P, N)
    current_gy   = map_coordinates(gy_big,   coords_big, order=1).reshape(P, N)

    # --- Compute normals ---
    norm = cp.sqrt(current_gx**2 + current_gy**2 + 1e-9)
    nx = current_gx / norm
    ny = current_gy / norm
    normals = cp.stack([nx, ny], axis=-1)

    # --- Compute correspondences directly ---
    q1s = transformed_scans - current_dist[:, :, None] * normals

    # Invert the normal direction if it's not pointing to the scan (dot product)
    # --- Optional visualization ---
    if ax:
        match_ax.clear()
        match_ax.imshow(edts[0].get())
        match_ax.scatter(*transformed_scans[0].T.get(), s=2, c='yellow', label='scan pts')
        match_ax.scatter(*q1s[0].T.get(), s=2, c='cyan', label='corr pts')
        match_ax.legend()
        plt.draw()
        plt.pause(0.5)

    return q1s, normals

map_log_module = r"""
__device__ void swap(int& a, int& b) noexcept {
    int temp = a;
    a = b;
    b = temp;
}

__device__ void swap2(int2& a) {
    swap(a.x, a.y);
}

__device__ int2 transform_2d(float2 point, float3 pose) {
    float c, s;
    __sincosf(pose.z, &s, &c);
    int px = __float2int_rn(point.x * c - point.y * s + pose.x);
    int py = __float2int_rn(point.x * s + point.y * c + pose.y);
    return make_int2(px, py);
}

__device__ float lo_update(float x, float step)
{
    float denominator = x + step*(1.0-x);
    float out;
    if (denominator < 0.0001f || isnan(denominator) || isinf(denominator) || isnan(x) || isinf(x)){
        out = 0.0001f;
    }else{
        out = x/denominator;
    }
    if (out < 0.0001f) out = 0.0001f;
    if (out > 0.9999f) out = 0.9999f;
    return out;
}

__device__ void mark_pixel_thick(int x, int y, float *map, int map_size, float step) {
    // Mark the main pixel and its 4-connected neighbors
    if (x >= 0 && x < map_size && y >= 0 && y < map_size) {
        map[y * map_size + x] = lo_update(map[y * map_size + x], step);
    }
    // Mark neighbors to create thicker lines
    // step = step/2.0;

    if (x-1 >= 0 && x-1 < map_size && y >= 0 && y < map_size) {
        map[y * map_size + (x-1)] = lo_update(map[y * map_size + (x-1)], step);
    }
    if (x+1 >= 0 && x+1 < map_size && y >= 0 && y < map_size) {
        map[y * map_size + (x+1)] = lo_update(map[y * map_size + (x+1)], step);
    }
    if (x >= 0 && x < map_size && y-1 >= 0 && y-1 < map_size) {
        map[(y-1) * map_size + x] = lo_update(map[(y-1) * map_size + x], step);
    }
    if (x >= 0 && x < map_size && y+1 >= 0 && y+1 < map_size) {
        map[(y+1) * map_size + x] = lo_update(map[(y+1) * map_size + x], step);
    }
    //
    if (x+1 >= 0 && x+1 < map_size && y-1 >= 0 && y-1 < map_size){
        map[(y-1)*map_size + (x+1)] = lo_update(map[(y-1)*map_size + (x+1)], step);
    }
    if (x-1 >= 0 && x-1 < map_size && y-1 >= 0 && y-1 < map_size){
        map[(y-1)*map_size + (x-1)] = lo_update(map[(y-1)*map_size + (x-1)], step);
    }
    if (x-1 >= 0 && x-1 < map_size && y+1 >= 0 && y+1 < map_size) {
        map[(y+1)*map_size + (x-1)] = lo_update(map[(y+1)*map_size + (x-1)], step);
    }
    if (x+1 >= 0 && x+1 < map_size && y+1 >= 0 && y+1 < map_size){
        map[(y+1)*map_size + (x+1)] = lo_update(map[(y+1)*map_size + (x+1)], step);
    }
    //
}

__device__ void bresenham(int2 &pose, int2 &point, float *map, int map_size, float step, int thick=0) {
    int2 og = point;
    float neg_step = expf(step)/2.0f;
    step = expf(-step);
    float og_val = map[og.y * map_size + og.x];
    bool isSteep = abs(point.y - pose.y) > abs(point.x - pose.x);
    if (isSteep) {
        swap2(point);
        swap2(pose);
    }
    if (pose.x > point.x) {
        swap(pose.x, point.x);
        swap(pose.y, point.y);
    }
    int dx = point.x - pose.x;
    int dy = abs(point.y - pose.y);
    int err = dx / 2;
    int y = pose.y;
    int ystep = (pose.y < point.y) ? 1 : -1;
    int map_x, map_y;

    for (int x = pose.x; x < point.x; x++) {
        if (isSteep) {
            map_x = y;
            map_y = x;
        } else {
            map_x = x;
            map_y = y;
        }
        if (thick)
        {
            mark_pixel_thick(map_x, map_y, map, map_size, neg_step);
        }
        else if (map_x >= 0 && map_x < map_size && map_y >= 0 && map_y < map_size) {
            int idx = map_y * map_size + map_x;
            map[idx] = lo_update(map[idx], neg_step);
            // map[idx] = x/(x + -2*step*(1-x));
        }
        err -= dy;
        if (err < 0) {
            y += ystep;
            err += dx;
        }
    }

    // Mark endpoint as obstacle
    if (thick)
    {
        mark_pixel_thick(og.x, og.y, map, map_size, step);
    }
    if (og.x >= 0 && og.x < map_size && og.y >= 0 && og.y < map_size)
    {
        map[og.y * map_size + og.x] = lo_update(og_val, step);
    }
}

extern "C" __global__ void update_map(float2 *scan, float *maps, float3 *poses, int map_size, float step, int thick=0) {
    float3 center = make_float3(map_size / 2, map_size / 2, 0.0f);
    unsigned int curr_particle = blockIdx.x;
    float *map_ptr = maps + curr_particle * map_size * map_size;
    float3 pose = poses[curr_particle];
    // pose.x -= center.x;
    // pose.y -= center.y;
    int2 pose_px = make_int2(static_cast<int>(pose.x), static_cast<int>(pose.y));
    int2 point = transform_2d(scan[threadIdx.x], pose);
    bresenham(pose_px, point, map_ptr, map_size, step, thick);
}

"""
update_map_kernel = cp.RawKernel(map_log_module, 'update_map')

def update_map(scan, maps, poses, step, thick=0):
    if maps.ndim == 2:
        maps = np.expand_dims(maps, 0)
    if poses.ndim == 1:
        poses = np.expand_dims(poses, 0)

    n_particles = len(poses)
    points = len(scan)
    map_size = maps.shape[1]

    assert scan.shape == (points, 2)
    assert maps.shape == (n_particles, map_size, map_size)
    assert poses.shape == (n_particles, 3)

    scan = cp.ascontiguousarray(cp.asarray(scan), dtype=cp.float32)
    maps = cp.ascontiguousarray(cp.asarray(maps), dtype=cp.float32)
    poses = cp.ascontiguousarray(cp.asarray(poses), dtype=cp.float32)

    update_map_kernel(
        (n_particles, 1), (points, 1, 1), (
            scan, maps, poses, np.int32(map_size), np.float32(step), np.int32(thick)
        )
    )
    # return cp.asnumpy(maps)  # TODO: sometimes an illegal memory access happens here. Check bounds checking.


if __name__ == "__main__":
    from mapping import Map
    import cv2
    from custom_sim import LidarSim
    from time import perf_counter
    import matplotlib.pyplot as plt


    def transform_points(points: np.ndarray, pose):
        R = np.array([
            [np.cos(pose[2]), -np.sin(pose[2])],
            [np.sin(pose[2]), np.cos(pose[2])]
        ])
        return (R @ points.T).T + pose[:2]


    def bad_transform_points(points, tx, ty, theta):
        transformed = transform_points(points, tx, ty, theta)
        return transformed - 2 * np.array([tx, ty])


    map = Map(255 - cv2.threshold(cv2.imread("./lmap2.png", cv2.IMREAD_GRAYSCALE), 20, 255, cv2.THRESH_BINARY)[1])
    pose = np.array([*map.map_center, 0.0])
    tgt_pose = pose + [55, 50, np.pi / 4]
    lidar = LidarSim(map)
    ax = True

    def single_scan_match():
        global pose
        src = lidar.getScan(pose, True)
        src += map.map_center  # there we go :o
        tgt = lidar.getScan(tgt_pose, True)
        tgt += map.map_center

        src = src.round().astype(np.int32)
        img = np.full((map.map.shape[0], map.map.shape[1]), 0.5)
        r_idx, c_idx = src[:, 1], src[:, 0]
        img[r_idx, c_idx] = 1.0

        # icp(cp.array(src), cp.array([map.map] * 3), cp.array([[0., 0., 0.]] * 3), map.px2m, None)
        nscan, nmap, npose = cp.array(tgt), cp.array([img] * 4), cp.array([[0., 0., 0.]] * 4)
        ws = cp.zeros((4,))
        icp(nscan, nmap, npose, ws, ax)
        pose = npose[0]
        err = ws[0]
        print(npose, err, ws)

    def map_match():
        src = lidar.getScan(tgt_pose, True)
        src += map.map_center  # there we go :o
        # src *= map.px2m
        # plt.imshow(map_img, cmap="gray")
        # plt.show()
        # plt.imshow(map.map)
        # plt.scatter(*src.T, s=2)
        # plt.show()

        # icp(cp.array(src), cp.array([map.map] * 3), cp.array([[0., 0., 0.]] * 3), map.px2m, None)
        nscan, nmap, npose = cp.array(src), cp.array([map.map] * 4), cp.array([[0., 0., 0.]] * 4)
        ws = cp.zeros((4,))
        start = perf_counter()
        icp(nscan, nmap, npose, ws, ax)
        pose = npose[0]
        err = ws[0]
        print(f"ogicp time: {1 / (perf_counter() - start)}")
        print(npose, err, ws)
        print(np.rad2deg(pose[2]))
        # ax.clear()
        # ax.imshow(map.map)
        # ax.scatter(*(transform_points(src.copy(), pose.get())).T, c='g', s=2)
        # plt.draw()
        # plt.show()

    single_scan_match()