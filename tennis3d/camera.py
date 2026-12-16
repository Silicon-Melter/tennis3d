"""Pinhole broadcast cameras in a metric world frame."""

from dataclasses import dataclass

import numpy as np

from .court import COURT_KEYPOINTS_3D, HALF_LENGTH, NET_TOP_POINTS_3D


@dataclass
class Camera:
    """Pinhole intrinsics in pixels, a rotation matrix, and a translation in metres."""

    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int

    def project(self, X: np.ndarray) -> np.ndarray:
        """Project world positions in metres to image coordinates in pixels."""
        points = np.asarray(X, dtype=np.float64) @ self.R.T + self.t
        uv = np.full((len(points), 2), np.nan)
        front = points[:, 2] > 0
        homogeneous = points[front] @ self.K.T
        uv[front] = homogeneous[:, :2] / homogeneous[:, 2, None]
        return uv

    def center(self) -> np.ndarray:
        """Return the camera centre in world metres."""
        return -self.R.T @ self.t

    def ray(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert pixels to a world-space origin in metres and unit directions."""
        pixels = np.column_stack((uv, np.ones(len(uv))))
        directions = np.linalg.solve(self.K, pixels.T).T @ self.R
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        return self.center(), directions

    @classmethod
    def look_at(cls, eye, target, f, width, height, up=(0, 0, 1), roll=0.0):
        """Aim from eye to target in metres, with focal length in pixels and roll in radians."""
        eye = np.asarray(eye, dtype=np.float64)
        forward = np.asarray(target, dtype=np.float64) - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        c, s = np.cos(roll), np.sin(roll)
        rotation = np.array([c * right + s * down, c * down - s * right, forward])
        intrinsics = np.array(
            [[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64,
        )
        return cls(intrinsics, rotation, -rotation @ eye, width, height)


def sample_broadcast_camera(rng, width=1280, height=720) -> Camera:
    """Sample a camera covering the court and net in an image sized in pixels."""
    eye = [
        rng.uniform(-1.5, 1.5),
        rng.uniform(-HALF_LENGTH - 18, -HALF_LENGTH - 6),
        rng.uniform(4, 12),
    ]
    target = [rng.uniform(-0.5, 0.5), rng.uniform(-2, 4), 0]
    roll = np.deg2rad(rng.uniform(-1, 1))
    cam = Camera.look_at(eye, target, 1.0, width, height, roll=roll)
    landmarks = np.vstack((COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D))
    principal_point = cam.K[:2, 2]
    extent = np.max(np.abs(cam.project(landmarks) - principal_point), axis=0)
    f_max = np.min(0.9 * principal_point / extent)
    cam.K[0, 0] = cam.K[1, 1] = f_max * rng.uniform(0.85, 1.0)
    return cam
