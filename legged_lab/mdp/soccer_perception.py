"""T2 kick 参考代码中的几何视觉模型；不依赖渲染相机或 PAM。

相机坐标约定：+Z 前方，X 用于水平角，Y 用于垂直角。
参数来源为仓库根目录的 t2_kick_cfg.py / t2_kick_env.py。
"""

import math

import torch


def ball_in_camera_fov(ball_to_camera, horizontal_fov_deg, vertical_fov_deg):
    horizontal_angle = torch.atan2(ball_to_camera[:, 0], ball_to_camera[:, 2])
    vertical_angle = torch.atan2(ball_to_camera[:, 1], ball_to_camera[:, 2])
    return (
        (ball_to_camera[:, 2] > 0)
        & (horizontal_angle.abs() < math.radians(horizontal_fov_deg) / 2)
        & (vertical_angle.abs() < math.radians(vertical_fov_deg) / 2)
    )


def joga_ball_in_image(point, radius, cfg):
    """Official Joga demo projectBbox visibility, without any image rendering.

    Camera coordinates: +X forward, +Y left, +Z up. Intrinsics refer to the
    rectified 416x416 detector stream. A partially visible sphere is included.
    The original device's curved rectification mask is not publicly specified;
    this reproduces the released demo's image-bounds gate, not that unknown mask.
    """
    x, y, z = point.unbind(-1)
    eps = 1e-6
    hu = torch.asin((radius / torch.sqrt(x.square() + y.square()).clamp_min(radius + eps)).clamp_max(1 - eps))
    hv = torch.asin((radius / torch.sqrt(x.square() + z.square()).clamp_min(radius + eps)).clamp_max(1 - eps))
    pu, pv = torch.atan2(y, x), torch.atan2(z, x)
    limit = math.radians(89)
    ua = cfg.camera_cx - cfg.camera_fx * (pu - hu).clamp(-limit, limit).tan()
    ub = cfg.camera_cx - cfg.camera_fx * (pu + hu).clamp(-limit, limit).tan()
    va = cfg.camera_cy - cfg.camera_fy * (pv - hv).clamp(-limit, limit).tan()
    vb = cfg.camera_cy - cfg.camera_fy * (pv + hv).clamp(-limit, limit).tan()
    return (
        (x > 0.05)
        & (torch.maximum(ua, ub) >= 0)
        & (torch.minimum(ua, ub) < cfg.camera_image_width)
        & (torch.maximum(va, vb) >= 0)
        & (torch.minimum(va, vb) < cfg.camera_image_height)
    )


def ball_detection_probability(relative_ball_yaw, in_fov, cfg):
    """参考 kick：身体后方为遮挡，7--8 m 衰减，8 m 后保持概率下限。"""
    occluded = relative_ball_yaw[:, 0] < cfg.camera_body_occlusion_x
    distance = relative_ball_yaw[:, :2].norm(dim=-1)
    distance_fraction = ((distance - cfg.detection_distance_start_m) / cfg.detection_distance_span_m).clamp(0, 1)
    clear_probability = cfg.detection_probability - cfg.detection_probability_drop * distance_fraction
    probability = torch.where(occluded, cfg.camera_body_occlusion_detect_prob, clear_probability)
    return in_fov.float() * probability, occluded


def add_t2_ball_angle_noise(ball_local_xy, camera_to_ball_height, noise_scale, angle_noise=None):
    """复用 kick 的朝向系平面角噪声公式，输出带噪声的朝向系球 xy。

    水平角噪声经过 sin(pitch) 补偿；高度来自相机与球心的世界高度差。
    angle_noise 可传入确定值，用于数值测试；正常训练独立均匀采样。
    """
    if angle_noise is None:
        angle_noise = torch.empty(len(ball_local_xy), 2, device=ball_local_xy.device).uniform_(
            -noise_scale, noise_scale
        )
    height = camera_to_ball_height.clamp_min(0.1)
    distance = ball_local_xy.norm(dim=-1)
    yaw = torch.atan2(ball_local_xy[:, 1], ball_local_xy[:, 0])
    pitch = torch.atan(distance / height)
    yaw = yaw + angle_noise[:, 0] / pitch.sin().clamp_min(0.1)
    pitch = (pitch + angle_noise[:, 1]).clamp(0, math.pi / 2 - 0.1)
    noisy_distance = height * pitch.tan()
    return torch.stack((yaw.cos(), yaw.sin()), dim=-1) * noisy_distance[:, None]


def sample_ball_delay_steps(count, step_dt, mean_delay_ms, std_delay_ms, max_delay_steps, device):
    """每次 reset 采样一次正态延迟，按策略步长取整并截断，参考 kick。"""
    mean_steps = mean_delay_ms / 1000.0 / step_dt
    std_steps = std_delay_ms / 1000.0 / step_dt
    delay = torch.normal(mean_steps, std_steps, size=(count,), device=device)
    return delay.round().clamp(0, max_delay_steps).long()
