# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>, Hao Xiang <haxiang@g.ucla.edu>,
# License: TDG-Attribution-NonCommercial-NoDistrib


"""
Utility functions related to point cloud
"""

import open3d as o3d
import numpy as np


def _read_pcd_binary_fast(pcd_file):
    """
    Fast pure-NumPy binary/ASCII PCD reader supporting XYZ and XYZI float32 clouds.
    Returns (N, 4) float32 array with zero-padded intensity if absent, or None on fallback.
    """
    try:
        with open(pcd_file, 'rb') as f:
            fields = None
            sizes = None
            types = None
            counts = None
            points_n = None
            data_mode = None
            while True:
                line = f.readline()
                if not line:
                    return None
                s = line.decode('ascii', errors='ignore').strip()
                if not s or s.startswith('#'):
                    continue
                parts = s.split()
                key = parts[0].upper()
                if key == 'FIELDS':
                    fields = [p.lower() for p in parts[1:]]
                elif key == 'SIZE':
                    sizes = [int(p) for p in parts[1:]]
                elif key == 'TYPE':
                    types = [p.upper() for p in parts[1:]]
                elif key == 'COUNT':
                    counts = [int(p) for p in parts[1:]]
                elif key == 'POINTS':
                    points_n = int(parts[1])
                elif key == 'DATA':
                    data_mode = parts[1].lower()
                    break
            if data_mode != 'binary' or fields is None or sizes is None or types is None:
                return None
            if counts is None:
                counts = [1] * len(fields)
            # Only fast-path standard unpacked float32 fields (e.g. x y z or x y z intensity)
            if not all(t == 'F' and sz == 4 and c == 1 for t, sz, c in zip(types, sizes, counts)):
                return None
            ncols = len(fields)
            if 'x' not in fields or 'y' not in fields or 'z' not in fields:
                return None
            raw = f.read()
            arr = np.frombuffer(raw, dtype=np.float32)
            if points_n is not None:
                expected = points_n * ncols
                if arr.size < expected:
                    return None
                arr = arr[:expected]
            arr = arr.reshape(-1, ncols)
            ix, iy, iz = fields.index('x'), fields.index('y'), fields.index('z')
            out = np.zeros((arr.shape[0], 4), dtype=np.float32)
            out[:, 0] = arr[:, ix]
            out[:, 1] = arr[:, iy]
            out[:, 2] = arr[:, iz]
            if 'intensity' in fields:
                out[:, 3] = arr[:, fields.index('intensity')]
            elif 'i' in fields:
                out[:, 3] = arr[:, fields.index('i')]
            # Filter any NaN/Inf points
            valid = np.isfinite(out[:, 0]) & np.isfinite(out[:, 1]) & np.isfinite(out[:, 2])
            if not np.all(valid):
                out = out[valid]
            return out
    except Exception:
        return None


def pcd_to_np(pcd_file):
    """
    Read pcd and return numpy array of shape (N, 4) float32 [x, y, z, intensity].
    Supports both OPV2V (intensity stored in colors[:, 0]) and TruckV2X (binary XYZ without color/intensity).
    """
    fast_np = _read_pcd_binary_fast(pcd_file)
    if fast_np is not None:
        return fast_np

    pcd = o3d.io.read_point_cloud(pcd_file)
    xyz = np.asarray(pcd.points, dtype=np.float32)
    if xyz.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)
    colors = np.asarray(pcd.colors, dtype=np.float32)
    if colors.shape[0] == xyz.shape[0] and colors.shape[1] >= 1:
        intensity = colors[:, 0:1]
    else:
        intensity = np.zeros((xyz.shape[0], 1), dtype=np.float32)
    pcd_np = np.hstack((xyz, intensity))
    return np.asarray(pcd_np, dtype=np.float32)


def mask_points_in_box3d(points, box_corner, margin=0.0):
    """
    Return boolean mask of points strictly inside an oriented 3D box defined by 8 corners (8, 3).
    Corner layout follows opencood.utils.box_utils.create_bbx:
      0:(+l,-w,-h), 1:(+l,+w,-h), 2:(-l,+w,-h), 3:(-l,-w,-h), 4:(+l,-w,+h), ...
    """
    if points.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    p = points[:, :3]
    # Fast AABB pre-filter
    bmin = box_corner.min(axis=0) - margin
    bmax = box_corner.max(axis=0) + margin
    in_aabb = (
        (p[:, 0] >= bmin[0]) & (p[:, 0] <= bmax[0]) &
        (p[:, 1] >= bmin[1]) & (p[:, 1] <= bmax[1]) &
        (p[:, 2] >= bmin[2]) & (p[:, 2] <= bmax[2])
    )
    mask = np.zeros((p.shape[0],), dtype=bool)
    if not np.any(in_aabb):
        return mask

    p_sub = p[in_aabb]
    c0 = box_corner[0]
    e1 = box_corner[1] - c0  # along +y (width)
    e2 = box_corner[3] - c0  # along -x (length)
    e3 = box_corner[4] - c0  # along +z (height)

    n1 = float(np.dot(e1, e1))
    n2 = float(np.dot(e2, e2))
    n3 = float(np.dot(e3, e3))
    if n1 < 1e-8 or n2 < 1e-8 or n3 < 1e-8:
        return mask

    rel = p_sub - c0
    l1 = rel @ e1 / n1
    l2 = rel @ e2 / n2
    l3 = rel @ e3 / n3

    m1 = margin / np.sqrt(n1) if margin > 0 else 0.0
    m2 = margin / np.sqrt(n2) if margin > 0 else 0.0
    m3 = margin / np.sqrt(n3) if margin > 0 else 0.0

    inside = (
        (l1 >= -m1) & (l1 <= 1.0 + m1) &
        (l2 >= -m2) & (l2 <= 1.0 + m2) &
        (l3 >= -m3) & (l3 <= 1.0 + m3)
    )
    mask[in_aabb] = inside
    return mask


def count_points_in_boxes3d(points, boxes_corners):
    """
    Fast exact count of 3D points inside each oriented 3D bounding box.

    Parameters
    ----------
    points : np.ndarray
        (N, 3) or (N, 4) float32 point cloud.
    boxes_corners : np.ndarray
        (M, 8, 3) float32/float64 box corners in the same coordinate frame as points.

    Returns
    -------
    counts : np.ndarray
        (M,) int32 array of point counts inside each box.
    """
    M = boxes_corners.shape[0]
    counts = np.zeros((M,), dtype=np.int32)
    if M == 0 or points.shape[0] == 0:
        return counts

    p = points[:, :3]
    # Global bounding box pre-filter across all M boxes
    gmin = boxes_corners.min(axis=(0, 1))
    gmax = boxes_corners.max(axis=(0, 1))
    gmask = (
        (p[:, 0] >= gmin[0]) & (p[:, 0] <= gmax[0]) &
        (p[:, 1] >= gmin[1]) & (p[:, 1] <= gmax[1]) &
        (p[:, 2] >= gmin[2]) & (p[:, 2] <= gmax[2])
    )
    p = p[gmask]
    if p.shape[0] == 0:
        return counts

    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    bmin = boxes_corners.min(axis=1)  # (M, 3)
    bmax = boxes_corners.max(axis=1)  # (M, 3)

    for i in range(M):
        in_aabb = (
            (px >= bmin[i, 0]) & (px <= bmax[i, 0]) &
            (py >= bmin[i, 1]) & (py <= bmax[i, 1]) &
            (pz >= bmin[i, 2]) & (pz <= bmax[i, 2])
        )
        if not np.any(in_aabb):
            continue
        p_sub = p[in_aabb]
        bc = boxes_corners[i]
        c0 = bc[0]
        e1 = bc[1] - c0
        e2 = bc[3] - c0
        e3 = bc[4] - c0
        n1 = float(np.dot(e1, e1))
        n2 = float(np.dot(e2, e2))
        n3 = float(np.dot(e3, e3))
        if n1 < 1e-8 or n2 < 1e-8 or n3 < 1e-8:
            continue
        rel = p_sub - c0
        l1 = rel @ e1
        ok = (l1 >= 0.0) & (l1 <= n1)
        if not np.any(ok):
            continue
        rel = rel[ok]
        l2 = rel @ e2
        ok = (l2 >= 0.0) & (l2 <= n2)
        if not np.any(ok):
            continue
        rel = rel[ok]
        l3 = rel @ e3
        counts[i] = int(np.sum((l3 >= 0.0) & (l3 <= n3)))
    return counts


def mask_points_by_range(points, limit_range):
    """
    Remove the lidar points out of the boundary.

    Parameters
    ----------
    points : np.ndarray
        Lidar points under lidar sensor coordinate system.

    limit_range : list
        [x_min, y_min, z_min, x_max, y_max, z_max]

    Returns
    -------
    points : np.ndarray
        Filtered lidar points.
    """

    mask = (points[:, 0] > limit_range[0]) & (points[:, 0] < limit_range[3])\
           & (points[:, 1] > limit_range[1]) & (
                   points[:, 1] < limit_range[4]) \
           & (points[:, 2] > limit_range[2]) & (
                   points[:, 2] < limit_range[5])

    points = points[mask]

    return points


def mask_ego_points(points):
    """
    Remove the lidar points of the ego vehicle itself.

    Parameters
    ----------
    points : np.ndarray
        Lidar points under lidar sensor coordinate system.

    Returns
    -------
    points : np.ndarray
        Filtered lidar points.
    """
    mask = (points[:, 0] >= -1.95) & (points[:, 0] <= 2.95) \
           & (points[:, 1] >= -1.1) & (points[:, 1] <= 1.1)
    points = points[np.logical_not(mask)]

    return points


def shuffle_points(points):
    shuffle_idx = np.random.permutation(points.shape[0])
    points = points[shuffle_idx]

    return points


def lidar_project(lidar_data, extrinsic):
    """
    Given the extrinsic matrix, project lidar data to another space.

    Parameters
    ----------
    lidar_data : np.ndarray
        Lidar data, shape: (n, 4)

    extrinsic : np.ndarray
        Extrinsic matrix, shape: (4, 4)

    Returns
    -------
    projected_lidar : np.ndarray
        Projected lida data, shape: (n, 4)
    """

    lidar_xyz = lidar_data[:, :3].T
    # (3, n) -> (4, n), homogeneous transformation
    lidar_xyz = np.r_[lidar_xyz, [np.ones(lidar_xyz.shape[1])]]
    lidar_int = lidar_data[:, 3]

    # transform to ego vehicle space, (3, n)
    project_lidar_xyz = np.dot(extrinsic, lidar_xyz)[:3, :]
    # (n, 3)
    project_lidar_xyz = project_lidar_xyz.T
    # concatenate the intensity with xyz, (n, 4)
    projected_lidar = np.hstack((project_lidar_xyz,
                                 np.expand_dims(lidar_int, -1)))

    return projected_lidar


def projected_lidar_stack(projected_lidar_list):
    """
    Stack all projected lidar together.

    Parameters
    ----------
    projected_lidar_list : list
        The list containing all projected lidar.

    Returns
    -------
    stack_lidar : np.ndarray
        Stack all projected lidar data together.
    """
    stack_lidar = []
    for lidar_data in projected_lidar_list:
        stack_lidar.append(lidar_data)

    return np.vstack(stack_lidar)


def downsample_lidar(pcd_np, num):
    """
    Downsample the lidar points to a certain number.

    Parameters
    ----------
    pcd_np : np.ndarray
        The lidar points, (n, 4).

    num : int
        The downsample target number.

    Returns
    -------
    pcd_np : np.ndarray
        The downsampled lidar points.
    """
    assert pcd_np.shape[0] >= num

    selected_index = np.random.choice((pcd_np.shape[0]),
                                      num,
                                      replace=False)
    pcd_np = pcd_np[selected_index]

    return pcd_np


def downsample_lidar_minimum(pcd_np_list):
    """
    Given a list of pcd, find the minimum number and downsample all
    point clouds to the minimum number.

    Parameters
    ----------
    pcd_np_list : list
        A list of pcd numpy array(n, 4).
    Returns
    -------
    pcd_np_list : list
        Downsampled point clouds.
    """
    minimum = np.Inf

    for i in range(len(pcd_np_list)):
        num = pcd_np_list[i].shape[0]
        minimum = num if minimum > num else minimum

    for (i, pcd_np) in enumerate(pcd_np_list):
        pcd_np_list[i] = downsample_lidar(pcd_np, minimum)

    return pcd_np_list
