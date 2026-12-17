"""Calibrate a square-pixel pinhole camera from metric court landmarks."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .camera import Camera
from .court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D


def _landmarks(court_kp_uv, net_kp_uv):
    xyz = COURT_KEYPOINTS_3D
    uv = np.asarray(court_kp_uv, dtype=float)
    if net_kp_uv is not None:
        xyz = np.vstack((xyz, NET_TOP_POINTS_3D))
        uv = np.vstack((uv, net_kp_uv))
    valid = np.isfinite(uv).all(axis=1)
    return xyz[valid], uv[valid]


def _normalize(points):
    center = points.mean(axis=0)
    distance = np.linalg.norm(points - center, axis=1).mean()
    if distance == 0:
        raise ValueError("Landmarks do not determine a homography")
    scale = np.sqrt(2) / distance
    transform = np.array([[scale, 0, -scale * center[0]],
                          [0, scale, -scale * center[1]], [0, 0, 1]])
    return (points - center) * scale, transform


def _homography(xy, uv):
    xy, world = _normalize(xy)
    uv, image = _normalize(uv)
    homogeneous = np.column_stack((xy, np.ones(len(xy))))
    zero = np.zeros_like(homogeneous)
    rows_u = np.hstack((homogeneous, zero, -uv[:, :1] * homogeneous))
    rows_v = np.hstack((zero, homogeneous, -uv[:, 1:] * homogeneous))
    _, singular, vt = np.linalg.svd(np.vstack((rows_u, rows_v)), full_matrices=False)
    if singular[-2] <= singular[0] * 1e-12:
        raise ValueError("Landmarks do not determine a homography")
    return np.linalg.solve(image, vt[-1].reshape(3, 3) @ world)


def calibrate(court_kp_uv, width, height, net_kp_uv=None) -> Camera:
    """Fit focal length in pixels and court-to-camera pose using finite landmarks.

    The principal point is the image centre (width/2, height/2) in pixels.
    Court landmarks lie at z = 0 metres and optional net landmarks fix height.
    """
    court_xyz, court_uv = _landmarks(court_kp_uv, None)
    if len(court_uv) < 6:
        raise ValueError("At least six finite court keypoints are required")
    center = np.array([width / 2, height / 2])
    unit = float(max(width, height))
    h = _homography(court_xyz[:, :2], (court_uv - center) / unit)
    a, b = h[:, :2].T
    # K^-1 h1 and K^-1 h2 must be orthogonal with equal norms.
    coeff = np.array([a[2] * b[2], a[2]**2 - b[2]**2])
    rhs = -np.array([a[:2] @ b[:2], a[:2] @ a[:2] - b[:2] @ b[:2]])
    denom = coeff @ coeff
    focal_sq = coeff @ rhs / denom if denom > 1e-24 else 1.0
    focal = np.sqrt(focal_sq) if focal_sq > 0 else 1.0

    pose = h.copy()
    pose[:2] /= focal
    pose *= 2 / (np.linalg.norm(pose[:, 0]) + np.linalg.norm(pose[:, 1]))
    if (court_xyz[:, :2] @ pose[2, :2] + pose[2, 2]).mean() < 0:
        pose *= -1
    axes = np.column_stack((pose[:, :2], np.cross(pose[:, 0], pose[:, 1])))
    u, _, vt = np.linalg.svd(axes)
    u[:, -1] *= np.linalg.det(u @ vt)
    rotvec = Rotation.from_matrix(u @ vt).as_rotvec()
    xyz, uv = _landmarks(court_kp_uv, net_kp_uv)

    def residual(state):
        points = Rotation.from_rotvec(state[1:4]).apply(xyz) + state[4:]
        depth = np.maximum(points[:, 2:], 1e-6)
        return (np.exp(state[0]) * unit * points[:, :2] / depth + center - uv).ravel()

    state = least_squares(
        residual, np.r_[np.log(focal), rotvec, pose[:, 2]], x_scale="jac",
        ftol=1e-11, xtol=1e-11, gtol=1e-11,
    ).x
    f = unit * np.exp(state[0])
    k = np.array([[f, 0, center[0]], [0, f, center[1]], [0, 0, 1]])
    return Camera(k, Rotation.from_rotvec(state[1:4]).as_matrix(), state[4:], width, height)


def calibration_error(cam, court_kp_uv, net_kp_uv=None) -> float:
    """Return RMS Euclidean reprojection error in pixels over finite landmarks."""
    xyz, uv = _landmarks(court_kp_uv, net_kp_uv)
    if not len(uv):
        return float("nan")
    return float(np.sqrt(np.mean(np.sum((cam.project(xyz) - uv)**2, axis=1))))
