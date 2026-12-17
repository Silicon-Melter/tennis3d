"""Anti-aliasing tests for tennis3d.render. Expected values come from geometry computed here."""

import numpy as np
import pytest

from tennis3d import render as rd
from tennis3d.camera import Camera
from tennis3d.court import net_height
from tennis3d.physics import BALL_RADIUS

COURT = np.array(rd.COURT_COLOR, dtype=float)
LINE = np.array(rd.LINE_COLOR, dtype=float)
SURR = np.array(rd.SURROUND_COLOR, dtype=float)
SKY = np.array(rd.SKY_COLOR, dtype=float)
BALL = np.array(rd.BALL_COLOR, dtype=float)
FPS = 50.0
LINE_WIDTH = 0.05  # metres, the painted width of the doubles sideline


def inside(cam, uv, margin=10):
    return (margin <= uv[0] <= cam.width - 1 - margin) and (margin <= uv[1] <= cam.height - 1 - margin)


def world_dir(cam, u, v):
    """World direction of the pixel ray, scaled so that its camera-Z component is one."""
    return cam.R.T @ (np.linalg.inv(cam.K) @ np.array([u, v, 1.0]))


def camera_z(cam, point):
    return float((cam.R @ np.asarray(point, dtype=float) + cam.t)[2])


def ground_hit(cam, u, v):
    """Return (ray length in metres, camera Z in metres, ground point) for a pixel."""
    origin, direction = cam.center(), world_dir(cam, u, v)
    assert direction[2] < 0, "pixel ray does not point at the ground"
    t = -origin[2] / direction[2]
    point = origin + t * direction
    return t * np.linalg.norm(direction), camera_z(cam, point), point


def net_not_in_front(cam, u, v, ground_t):
    """Assert the net, tape and posts are not crossed by the pixel ray before the ground."""
    origin, direction = cam.center(), world_dir(cam, u, v)
    if abs(direction[1]) < 1e-12:
        return
    t = -origin[1] / direction[1]
    if 0 < t < ground_t:
        point = origin + t * direction
        assert abs(point[0]) > 6.7 or point[2] > 1.3, "net or post is in front of the pixel"


# ------------------------------------------------------------------ ball scenes

def ball_scene(r_px, offset=(0.0, 0.0), f=1200.0, w=640, h=360, ball=(2.0, -3.0, 1.5)):
    """Camera aimed at a ball whose disc has radius r_px; the projected centre is shifted by offset px."""
    zc = f * BALL_RADIUS / r_px
    elevation = np.deg2rad(35)
    centre = np.array(ball, dtype=float)
    eye = centre + zc * np.array([0.0, -np.cos(elevation), np.sin(elevation)])
    cam = Camera.look_at(eye, centre, f, w, h)
    # Moving along the camera x and y axes keeps camera Z fixed and shifts the projection.
    position = centre + offset[0] * zc / f * cam.R[0] + offset[1] * zc / f * cam.R[1]
    uv = cam.project(position[None])[0]
    np.testing.assert_allclose(uv, [w / 2 + offset[0], h / 2 + offset[1]], atol=1e-6)
    assert inside(cam, uv)
    assert abs(camera_z(cam, position) - zc) < 1e-6
    return cam, position, zc, uv


def alpha_window(cam, bg, frame, uv, half_u, half_v, channel=0):
    """Per-pixel ball alpha in a window, recovered on one channel against a flat background."""
    u0, v0 = int(round(uv[0])), int(round(uv[1]))
    window = (slice(v0 - half_v, v0 + half_v + 1), slice(u0 - half_u, u0 + half_u + 1))
    assert u0 - half_u >= 0 and v0 - half_v >= 0
    assert u0 + half_u < cam.width and v0 + half_v < cam.height
    background = bg[0][window].astype(float)
    assert np.ptp(background.reshape(-1, 3), axis=0).max() <= 1, "background not flat here"
    assert np.abs(background[0, 0] - COURT).max() <= 2, "background is not plain court"
    difference = BALL[channel] - COURT[channel]
    assert abs(difference) >= 60
    alpha = (frame[0][window][..., channel].astype(float) - background[..., channel]) / difference
    border = np.concatenate((alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]))
    assert np.abs(border).max() < 0.03, "ball ink reaches the edge of the measurement window"
    return alpha


def ball_in_front_of_ground(bg, zc, uv):
    u0, v0 = int(round(uv[0])), int(round(uv[1]))
    assert bg[1][v0, u0] > zc + 1.0


@pytest.mark.parametrize("r_px,tolerance,half", [(0.85, 0.15, 4), (4.0, 0.05, 9)])
def test_ink_conservation_static(r_px, tolerance, half):
    offsets = [(a, b) for a in (0.0, 0.25, 0.5) for b in (0.0, 0.25, 0.5)]
    totals = []
    for offset in offsets:
        cam, position, zc, uv = ball_scene(r_px, offset)
        assert abs(cam.K[0, 0] * BALL_RADIUS / zc - r_px) < 1e-9
        bg = rd.render_background(cam)
        ball_in_front_of_ground(bg, zc, uv)
        frame = rd.render_frame(cam, bg, position, np.zeros(3), FPS)
        totals.append(alpha_window(cam, bg, frame, uv, half, half).sum())
    expected = np.pi * r_px**2
    for offset, total in zip(offsets, totals):
        assert abs(total - expected) <= tolerance * expected, (offset, total, expected)
    if r_px < 1:
        assert max(totals) - min(totals) <= 0.15 * min(totals), totals


def test_ink_conservation_moving_ball():
    r_px = 0.85
    cam, position, zc, uv = ball_scene(r_px)
    bg = rd.render_background(cam)
    ball_in_front_of_ground(bg, zc, uv)
    expected = np.pi * r_px**2
    shutter, speed = 0.5, 30.0
    # Travel during the exposure, in px: far enough to smear over several pixels.
    smear = speed * shutter / FPS * cam.K[0, 0] / zc
    assert smear > 5

    still = rd.render_frame(cam, bg, position, np.zeros(3), FPS, shutter=shutter)
    velocity = speed * cam.R[0]  # across the view, at constant camera Z
    moving = rd.render_frame(cam, bg, position, velocity, FPS, shutter=shutter)
    a_still = alpha_window(cam, bg, still, uv, 10, 4)
    a_moving = alpha_window(cam, bg, moving, uv, 10, 4)
    assert abs(a_still.sum() - expected) <= 0.15 * expected
    assert abs(a_moving.sum() - expected) <= 0.15 * expected
    assert abs(a_moving.sum() - a_still.sum()) <= 0.15 * a_still.sum()
    assert np.count_nonzero(a_moving > 0.02) > np.count_nonzero(a_still > 0.02) + 3


@pytest.mark.parametrize("offset", [(0.0, 0.0), (0.4, 0.4), (-0.4, 0.4), (0.4, -0.4)])
def test_tiny_ball_has_depth_at_nearest_pixel(offset):
    # Radius 0.35 px: for the off-centre cases no pixel centre lies inside the disc.
    r_px = 0.35
    cam, position, zc, uv = ball_scene(r_px, offset)
    bg = rd.render_background(cam)
    ball_in_front_of_ground(bg, zc, uv)
    _, depth = rd.render_frame(cam, bg, position, np.zeros(3), FPS)
    u0, v0 = int(round(uv[0])), int(round(uv[1]))
    assert abs(float(depth[v0, u0]) - (zc - BALL_RADIUS)) < 0.01
    changed = np.argwhere(depth != bg[1])
    assert len(changed) >= 1
    assert np.abs(changed - [v0, u0]).max() <= 2


# ------------------------------------------------------------------ thin lines

def test_thin_line_continuity():
    f, w, h = 1200.0, 640, 360
    zc = f * LINE_WIDTH / 0.75
    target = np.array([5.485, -5.0, 0.0])
    elevation = np.deg2rad(25)
    eye = target + zc * np.array([0.0, -np.cos(elevation), np.sin(elevation)])
    cam = Camera.look_at(eye, target, f, w, h, roll=np.deg2rad(5))
    bg_rgb, bg_depth = rd.render_background(cam)

    def project(x, y):
        return cam.project(np.array([[x, y, 0.0]]))[0]

    channel = 0
    difference = LINE[channel] - COURT[channel]
    assert abs(difference) >= 60
    sums, expected = [], []
    for y in np.linspace(-6.0, -4.0, 10):
        centre = project(5.485, y)
        assert inside(cam, centre)
        # Projected width perpendicular to the line, and the length of a pixel row's cut across it.
        edge = project(5.485 + LINE_WIDTH / 2, y) - project(5.485 - LINE_WIDTH / 2, y)
        along = project(5.485, y + 0.1) - project(5.485, y - 0.1)
        along /= np.linalg.norm(along)
        perpendicular = abs(edge[0] * along[1] - edge[1] * along[0])
        assert 0.4 <= perpendicular <= 0.8, perpendicular
        cut = perpendicular / abs(along[1])
        v = int(round(centre[1]))
        c = int(round(centre[0] + (v - centre[1]) * along[0] / along[1]))
        assert c - 3 >= 0 and c + 3 < w
        section = bg_rgb[v, c - 3:c + 4, channel].astype(float)
        coverage = (section - COURT[channel]) / difference
        assert abs(coverage[0]) < 0.05 and abs(coverage[-1]) < 0.05
        sums.append(coverage.sum())
        expected.append(cut)
    for total, want in zip(sums, expected):
        assert total >= 0.5 * want, (sums, expected)
        assert abs(total - want) <= 0.35 * want, (sums, expected)


# ------------------------------------------------------------------ depth

def wide_camera():
    return Camera.look_at((0.0, -14.0, 6.0), (0.0, 0.0, 0.0), 300.0, 320, 180)


def test_depth_is_camera_z_at_image_corners():
    cam = wide_camera()
    _, depth = rd.render_background(cam)
    for u, v in [(15, 15), (304, 15), (15, 164), (304, 164)]:
        ray_length, expected, point = ground_hit(cam, u, v)
        net_not_in_front(cam, u, v, np.linalg.norm(point - cam.center()))
        assert abs(ray_length - expected) / expected > 0.03, "Z and ray length are too close to tell apart"
        assert abs(float(depth[v, u]) - expected) / expected < 0.005, (u, v)


def test_depth_is_camera_z_on_off_centre_net_pixel():
    cam = wide_camera()
    _, depth = rd.render_background(cam)
    uv = cam.project(np.array([[4.5, 0.0, 0.4]]))[0]
    assert inside(cam, uv)
    u, v = int(round(uv[0])), int(round(uv[1]))
    assert abs(u - cam.width / 2) > 60
    origin = cam.center()

    def net_point(du, dv):
        direction = world_dir(cam, u + du, v + dv)
        t = -origin[1] / direction[1]
        assert t > 0
        point = origin + t * direction
        # Plain net body (not tape or post), in front of the ground behind it.
        assert abs(point[0]) < 6.0
        assert 0.1 < point[2] < net_height(point[0]) - 0.1
        return point

    for du in (-2, 0, 2):
        for dv in (-2, 0, 2):
            net_point(du, dv)
    point = net_point(0, 0)
    expected = camera_z(cam, point)
    length = np.linalg.norm(point - origin)
    assert abs(length - expected) / expected > 0.03
    assert abs(float(depth[v, u]) - expected) / expected < 0.005


def test_depth_stays_point_sampled_near_the_horizon():
    # Close to the horizon depth varies fast across a pixel, so averaging it would show.
    cam = Camera.look_at((0.0, -14.0, 3.0), (0.0, 0.0, 2.2), 300.0, 320, 180)
    _, depth = rd.render_background(cam)
    d0, d1 = world_dir(cam, 160, 0)[2], world_dir(cam, 160, 100)[2]
    horizon = -d0 * 100 / (d1 - d0)  # row where the ray is level
    assert 20 < horizon < 160
    rows = [r for r in range(int(horizon), int(horizon) + 8) if 2.0 <= r - horizon <= 4.5]
    assert len(rows) >= 2
    for v in rows:
        for column in (60, 160, 260):
            _, expected, point = ground_hit(cam, column, v)
            net_not_in_front(cam, column, v, np.linalg.norm(point - cam.center()))
            assert abs(float(depth[v, column]) - expected) / expected < 0.005, (column, v)


# ------------------------------------------------------------------ colours

def flat_cam(target, offset=(0.0, -4.0, 5.0)):
    target = np.asarray(target, dtype=float)
    return Camera.look_at(target + offset, target, 1200.0, 640, 360)


@pytest.mark.parametrize("point,colour", [((2.0, -3.0, 0.0), COURT), ((10.0, -3.0, 0.0), SURR)])
def test_flat_ground_colour_unchanged(point, colour):
    cam = flat_cam(point)
    rgb, _ = rd.render_background(cam)
    uv = cam.project(np.array([point]))[0]
    assert inside(cam, uv)
    u, v = int(round(uv[0])), int(round(uv[1]))
    for du in (-2, 0, 2):
        for dv in (-2, 0, 2):
            _, _, hit = ground_hit(cam, u + du, v + dv)
            # Away from every painted line and from the court boundary.
            assert min(abs(abs(hit[0]) - 4.115), abs(abs(hit[0]) - 5.485), abs(hit[0])) > 0.5
            assert abs(hit[1]) > 1.0 and abs(abs(hit[1]) - 6.4) > 0.5
            assert abs(abs(hit[0]) - 7.485) > 0.5
            assert np.abs(rgb[v + dv, u + du].astype(float) - colour).max() <= 2


def test_flat_sky_colour_unchanged():
    cam = Camera.look_at((0.0, -20.0, 1.5), (0.0, 0.0, 1.5), 1200.0, 640, 360)
    rgb, depth = rd.render_background(cam)
    for u, v in [(320, 20), (100, 15), (500, 30)]:
        for du in (-2, 0, 2):
            for dv in (-2, 0, 2):
                assert world_dir(cam, u + du, v + dv)[2] > 0.05
                assert np.abs(rgb[v + dv, u + du].astype(float) - SKY).max() <= 2
                assert not np.isfinite(depth[v + dv, u + du])
