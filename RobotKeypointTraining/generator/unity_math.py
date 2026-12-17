"""Unity math conventions, reproduced exactly.

Unity's frame is left-handed (+X right, +Y up, +Z forward), but rotation formulas act on
component vectors exactly like the standard right-handed matrix formulas, so ordinary
rotation matrices on Unity component coordinates are correct. Handedness only matters when
converting to a camera convention, which happens in `camera.py`.

Quaternions are (x, y, z, w), as in Unity.
"""

from __future__ import annotations

import math

import numpy as np


def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_mul(a, b):
    """Unity `a * b` (apply b first, then a)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by + ay * bw + az * bx - ax * bz,
        aw * bz + az * bw + ax * by - ay * bx,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def quat_inverse(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([-q[0], -q[1], -q[2], q[3]]) / float(np.dot(q, q))


def quat_rotate(q, v):
    """Unity `q * v`."""
    qv = np.asarray(q[:3], dtype=np.float64)
    w = float(q[3])
    v = np.asarray(v, dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def quat_to_matrix(q):
    x, y, z, w = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def matrix_to_quat(m):
    """Rotation matrix to unit quaternion (x, y, z, w), w >= 0."""
    m = np.asarray(m, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    if q[3] < 0:
        q = -q
    return q / np.linalg.norm(q)


def angle_axis(angle_deg, axis):
    """Unity `Quaternion.AngleAxis(angle, axis)` (Rodrigues, axis normalised)."""
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = axis / n
    h = math.radians(angle_deg) * 0.5
    s = math.sin(h)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(h)])


def euler(x_deg, y_deg, z_deg):
    """Unity `Quaternion.Euler(x, y, z)`: rotate about Z, then X, then Y (q = qy * qx * qz)."""
    qx = angle_axis(x_deg, (1, 0, 0))
    qy = angle_axis(y_deg, (0, 1, 0))
    qz = angle_axis(z_deg, (0, 0, 1))
    return quat_mul(qy, quat_mul(qx, qz))


def look_rotation(forward, up=(0.0, 1.0, 0.0)):
    """Unity `Quaternion.LookRotation(forward, up)`."""
    f = np.asarray(forward, dtype=np.float64)
    f = f / np.linalg.norm(f)
    r = np.cross(np.asarray(up, dtype=np.float64), f)
    rn = np.linalg.norm(r)
    if rn < 1e-12:  # forward parallel to up: Unity falls back to FromToRotation(+Z, forward)
        return from_to_rotation((0, 0, 1), f)
    r = r / rn
    u = np.cross(f, r)
    return matrix_to_quat(np.stack([r, u, f], axis=1))


def from_to_rotation(a, b):
    """Unity `Quaternion.FromToRotation(a, b)`: the shortest-arc rotation."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    d = float(np.dot(a, b))
    if d < -0.999999:
        ortho = np.cross((1.0, 0.0, 0.0), a)
        if np.linalg.norm(ortho) < 1e-6:
            ortho = np.cross((0.0, 1.0, 0.0), a)
        return angle_axis(180.0, ortho)
    c = np.cross(a, b)
    q = np.array([c[0], c[1], c[2], 1.0 + d])
    return q / np.linalg.norm(q)


def trs(position, rotation, scale):
    """Unity `Matrix4x4.TRS`: scale first, then rotate, then translate."""
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(rotation) @ np.diag(np.asarray(scale, dtype=np.float64))
    m[:3, 3] = position
    return m


def round_to_int(x: float) -> int:
    """Unity `Mathf.RoundToInt`: round half to even (banker's rounding), like C# Math.Round."""
    return int(round(float(x)))


def project_on_plane(v, normal):
    v = np.asarray(v, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    nn = float(np.dot(n, n))
    if nn < 1e-15:
        return v
    return v - n * (np.dot(v, n) / nn)


def normalized(v):
    """Unity `Vector3.normalized`: zero vector when the magnitude is below 1e-5."""
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-5 else np.zeros(3)


def inside_unit_sphere(rng: np.random.Generator):
    """Volume-uniform point in the unit ball."""
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    return d * rng.random() ** (1.0 / 3.0)


def on_unit_sphere(rng: np.random.Generator):
    d = rng.normal(size=3)
    return d / np.linalg.norm(d)
