"""Offline marker-pose processing for Appendix D.4 (80 ms orientation smoothing)."""

import numpy as np


def normalize_quaternion(q):
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if q.shape[-1] != 4 or not np.isfinite(q).all() or (norm < 1e-10).any():
        raise ValueError("MoCap quaternions must be finite, nonzero wxyz.")
    return q / norm


def smooth_orientation(timestamps, quaternion, window_s=0.080):
    """Centered chordal mean after sign unwrapping; offline, not a causal filter.

    The paper specifies 80 ms, but not the averaging algorithm; this choice is explicit.
    """
    q = normalize_quaternion(quaternion).copy()
    if q.shape != (len(timestamps), 4) or (np.diff(timestamps) < 0).any() or window_s <= 0:
        raise ValueError("Invalid timestamped orientation sequence.")
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0:
            q[i] *= -1
    lo = np.searchsorted(timestamps, timestamps - window_s / 2, side="left")
    hi = np.searchsorted(timestamps, timestamps + window_s / 2, side="right")
    cumulative = np.concatenate((np.zeros((1, 4)), q.cumsum(0)))
    return normalize_quaternion(cumulative[hi] - cumulative[lo])


def quat_multiply(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return np.concatenate((aw * bw - (av * bv).sum(-1, keepdims=True), aw * bv + bw * av + np.cross(av, bv)), -1)


def quat_rotate(q, vector):
    uv = np.cross(q[..., 1:], vector)
    return vector + 2 * (q[..., :1] * uv + np.cross(q[..., 1:], uv))


def mocap_local_points(raw):
    """Use measured camera/base marker poses plus measured CAD/hand-eye transforms.

    Do not use nominal simulated head kinematics to generate hardware truth labels.
    Fixed transforms map target optical/root frame points into the marker frame.
    """
    timestamps = raw["mocap_timestamp_s"]
    ball = raw["ball_center_pos_w"]
    if ball.shape != (len(timestamps), 3) or not np.isfinite(ball).all():
        raise ValueError("MoCap must supply finite world-frame ball *center* positions.")
    result = {}
    for marker, target, output in (
        ("camera", "optical", "ball_camera_pos"),
        ("base", "root", "ball_base_pos"),
    ):
        pos = raw[f"{marker}_marker_pos_w"]
        q = smooth_orientation(timestamps, raw[f"{marker}_marker_quat_w"])
        offset = raw[f"{marker}_marker_to_{target}_pos"]
        mount = normalize_quaternion(raw[f"{marker}_marker_to_{target}_quat"])
        if (
            pos.shape != ball.shape
            or offset.shape != (3,)
            or mount.shape != (4,)
            or not np.isfinite(pos).all()
            or not np.isfinite(offset).all()
        ):
            raise ValueError("Invalid marker poses or fixed marker-to-target transforms.")
        world_target_pos = pos + quat_rotate(q, offset)
        world_target_quat = quat_multiply(q, np.broadcast_to(mount, q.shape))
        inverse = world_target_quat * np.array([1.0, -1.0, -1.0, -1.0])
        result[output] = quat_rotate(inverse, ball - world_target_pos).astype(np.float32)
    return result
