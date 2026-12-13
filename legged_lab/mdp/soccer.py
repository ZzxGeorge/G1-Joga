"""Tensor-only Joga observation helpers and Table V rewards (no PAM / AMP)."""

import torch


class SoccerStepTracker:
    """按控制帧跟踪左右脚摆动。物理子步的 foot_air_time 在落地时已清零，不能直接用来发落脚奖。"""

    def __init__(self, zeros):
        self.air = zeros(2)
        self.start = zeros(2, 2)
        self.last_support = zeros(2, 2)
        self.supported = zeros(2, dtype=torch.bool)
        self.last_side = zeros(dtype=torch.long)

    def reset(self, ids):
        for buf in (self.air, self.start, self.last_support, self.supported, self.last_side):
            buf[ids] = 0

    def advance(self, s, direction, enabled, cfg, dt):
        ground = s["ground_contact"]
        feet = s["foot_pos_w"][:, :, :2]
        root = s["base_pos_w"][:, None, :2]
        # 只统计从真实支撑开始、另一脚承重且身体与摆动脚均前进的单脚落地。
        forward = (feet - self.last_support).mul(direction[:, None]).sum(-1)
        travel = (root - self.start).mul(direction[:, None]).sum(-1)
        valid = (
            s["first_ground_contact"]
            & self.supported
            & ground.flip(1)
            & ~s["first_ground_contact"].flip(1)
            & (self.air >= cfg.step_air_s[0])
            & (self.air <= cfg.step_air_s[1])
            & (s["swing_peak"] >= cfg.min_swing_height_m)
            & (forward >= cfg.min_step_m)
            & (travel >= cfg.min_step_m * 0.5)
            & enabled[:, None]
        )
        side = valid[:, 0].long() - valid[:, 1].long()
        s["valid_step"] = side != 0
        s["alternating_steps"] = (side * self.last_side) < 0
        s["step_travel"] = (valid * forward).sum(-1)
        self.last_side[:] = torch.where(side != 0, side, self.last_side)
        self.supported |= ground
        self.air[:] = torch.where(ground, 0.0, self.air + dt)
        self.start[:] = torch.where(ground[:, :, None], root, self.start)
        self.last_support[:] = torch.where(ground[:, :, None], feet, self.last_support)


def advance_ground_air_time(air_time, ground_force, dt, threshold):
    """Track flight using terrain-filtered normal forces, excluding ball/self contacts."""
    grounded = ground_force.norm(dim=-1) > threshold
    air_time[:] = torch.where(grounded, 0.0, air_time + dt)


def advance_step_events(s, b):
    """步态奖励和足球奖励共用同一套落地、摆动峰值与动作历史。"""
    b.swing_peak[:] = torch.maximum(b.swing_peak, s["foot_height"].clamp_min(0))
    s["first_ground_contact"] = s["ground_contact"] & ~b.previous_ground
    s["swing_peak"] = b.swing_peak.clone()
    s.update(command=b.command, action=b.action, previous_action=b.previous_action)


def advance_soccer_events(s, buffers, robot_cfg, stage, dt, loft_penalty):
    """Advance per-episode touch/trap/swing state exactly once per control step."""
    b = buffers
    new_touch = s["foot_ball_touch"] & ~b.previous_ball_contact
    s["first_ball_touch"] = new_touch & (b.touch_count == 0)
    b.touch_count += new_touch.long()
    # 保持固定形状，避免每个策略步在 GPU 上压缩布尔索引再写回。
    b.strike_age[:] = torch.where(b.has_struck, b.strike_age + dt, b.strike_age)
    b.strike_age.masked_fill_(new_touch & ~b.has_struck, 0)
    b.has_struck |= new_touch
    b.side_touch_latched |= s["foot_ball_touch"] & (s["side_alignment"] >= stage.get("side_threshold", 0.0))
    trap = b.side_touch_latched & s["in_trap_zone"] & (s["ball_vel_w"].norm(dim=-1) < 0.5)
    b.settle_time[:] = torch.where(trap, b.settle_time + dt, 0)
    advance_step_events(s, b)
    s.update(
        {
            "has_struck": b.has_struck,
            "strike_window": b.has_struck & (b.strike_age < robot_cfg.strike_window_s),
            "touch_count": b.touch_count,
            "side_touch_latched": b.side_touch_latched,
            "settle_time": b.settle_time,
            "settle_target": stage.get("settle_s", 1.0),
            "previous_ball_speed": b.previous_ball_speed,
            "blind_steps": b.blind_steps,
            "loft_penalty": loft_penalty,
        }
    )


def delayed_ball_observation(history, xyz, visible, latency, held, update_mask=None):
    """Delay position AND visibility together; invisible observations hold xyz.

    history is [N, max_delay+1, 4], newest last. Position and visibility use
    the same delayed packet. Between camera frames repeat the previous packet.
    A zeroed reset history prevents detections leaking across episodes.
    """
    packet = torch.cat((xyz, visible.float()[:, None]), dim=-1)
    if update_mask is not None:
        packet = torch.where(update_mask[:, None], packet, history[:, -1])
    history[:, :-1] = history[:, 1:].clone()
    history[:, -1] = packet
    sample = history[torch.arange(len(history), device=history.device), history.shape[1] - 1 - latency]
    held[:] = torch.where(sample[:, 3:4].bool(), sample[:, :3], held)
    return torch.cat((held.clone(), sample[:, 3:4]), dim=-1)


def ball_in_zone(env):
    """Joga 表 V：ball_in_zone."""
    s = env.soccer_state
    ball_xy = s["ball_pos_yaw"][:, :2]
    # ball_in_zone 计算球在机器人朝向系中和 [0.2, 0, 0] 的偏移，即足球是否在机器人控制范围之内
    return torch.exp(-(ball_xy - ball_xy.new_tensor([0.2, 0.0])).square().sum(-1))


def ball_velocity_match(env):
    """Joga 表 V：ball_velocity_match."""
    s = env.soccer_state
    velocity = s["ball_vel_w"]
    cmd = s["command"][:, :2]
    return torch.exp(-(velocity[:, :2] - cmd).square().sum(-1))  # 足球是否达到了 command 中要求足球具有的速度


def ball_velocity_along_command(env):
    """Joga 表 V：ball_velocity_along_command."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    ball_xy = s["ball_pos_yaw"][:, :2]
    velocity = s["ball_vel_w"]
    cmd = s["command"][:, :2]
    cmd_speed = norm(cmd, dim=-1)
    distance = norm(ball_xy, dim=-1)
    unit_command = cmd / cmd_speed[:, None].clamp_min(1e-06)  # 归一化命令速度向量
    near = (distance < 0.4 + 0.25 * cmd_speed) & (
        cmd_speed > 0.1
    )  # 只有球没有脱离对应速度下的控制范围且球具有有效球速命令时才有效
    return (
        near.float() * (velocity[:, :2] * unit_command).sum(-1).clamp(0, 2.5) / 2.5
    )  # 这里拿球的 xy 速度与归一化的命令速度向量作点积，鼓励沿目标方向推动球


def face_ball(env):
    """Joga 表 V：face_ball."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    ball_xy = s["ball_pos_yaw"][:, :2]
    distance = norm(ball_xy, dim=-1)
    unit_ball = ball_xy / distance[:, None].clamp_min(1e-06)  # 归一化足球在机器人朝向系中的位置向量，这样是一个方向向量
    faces = torch.exp(-2.0 * (1.0 - unit_ball[:, 0]))  # 通过 x 与 1.0 的差值来衡量机器人是否正对足球
    return faces


def ball_exit_velocity(env):
    """Joga 表 V：ball_exit_velocity."""
    s = env.soccer_state
    velocity = s["ball_vel_w"]
    cmd = s["command"][:, :2]
    return s["strike_window"].float() * torch.exp(
        -(velocity[:, :2] - cmd).square().sum(-1) - s["loft_penalty"] * velocity[:, 2].square()
    )


def ball_in_strike_zone(env):
    """Joga 表 V：ball_in_strike_zone."""
    s = env.soccer_state
    ball_xy = s["ball_pos_yaw"][:, :2]
    pre = (~s["has_struck"]).float()
    return pre * torch.exp(-6 * (ball_xy - ball_xy.new_tensor([0.1, 0.0])).square().sum(-1))


def face_ball_prestrike(env):
    """Joga 表 V：face_ball_prestrike."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    ball_xy = s["ball_pos_yaw"][:, :2]
    distance = norm(ball_xy, dim=-1)
    unit_ball = ball_xy / distance[:, None].clamp_min(1e-06)
    pre = (~s["has_struck"]).float()
    faces = torch.exp(-2.0 * (1.0 - unit_ball[:, 0]))
    return pre * faces


def stay_still_after_kick(env):
    """Joga 表 V：stay_still_after_kick."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    base_speed = norm(s["base_vel_b"][:, :2], dim=-1)
    pre = (~s["has_struck"]).float()
    return (1 - pre) * torch.exp(-2 * base_speed)


def ball_trapped(env):
    """Joga 表 V：ball_trapped."""
    s = env.soccer_state
    velocity = s["ball_vel_w"]
    return s["side_touch_latched"].float() * s["in_trap_zone"].float() * torch.exp(-4 * velocity.square().sum(-1))


def settle_progress(env):
    """Joga 表 V：settle_progress."""
    s = env.soccer_state
    return (s["settle_time"] / s["settle_target"]).clamp(max=1.0)


def side_foot_first_touch(env):
    """Joga 表 V：side_foot_first_touch."""
    s = env.soccer_state
    return s["first_ball_touch"].float() * s["side_alignment"]


def touch_velocity_kill(env):
    """Joga 表 V：touch_velocity_kill."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    velocity = s["ball_vel_w"]
    ball_speed = norm(velocity[:, :2], dim=-1)
    touch = s["foot_ball_touch"].float()
    touch_weight = 2.0 ** (1.0 - s["touch_count"].clamp_min(1).float())
    return touch * touch_weight * (s["previous_ball_speed"] - ball_speed).clamp_min(0)


def near_foot(env):
    """Joga 表 V：near_foot."""
    s = env.soccer_state
    ball_xy = s["ball_pos_yaw"][:, :2]
    touch = s["foot_ball_touch"].float()
    nearest_side = torch.where(s["nearest_foot_same_side"], 1.0, -1.0)
    return touch * nearest_side * (ball_xy[:, 1].abs() - 0.08).clamp_min(0)


def approach_loose_ball(env):
    """Joga 表 V：approach_loose_ball."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    ball_xy = s["ball_pos_yaw"][:, :2]
    velocity = s["ball_vel_w"]
    distance = norm(ball_xy, dim=-1)
    engaged = (ball_xy[:, 0] > 0) & (distance < 3.0)
    controlled = (s["nearest_foot_distance"] < 0.3) & (norm(velocity, dim=-1) < 0.5)
    return (engaged & ~controlled).float() * torch.exp(-2 * s["nearest_foot_distance"])


def stand_still(env):
    """Joga 表 V：stand_still."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    ball_xy = s["ball_pos_yaw"][:, :2]
    base_speed = norm(s["base_vel_b"][:, :2], dim=-1)
    distance = norm(ball_xy, dim=-1)
    blind = (s["blind_steps"] >= 2).float()
    engaged = (ball_xy[:, 0] > 0) & (distance < 3.0)
    return (~engaged).float() * torch.exp(-4 * base_speed.square()) + blind * torch.exp(
        -2 * base_speed - s["base_ang_vel_b"][:, 2].abs()
    )


def upright(env):
    """Joga 表 V：upright."""
    s = env.soccer_state
    return torch.exp(-s["torso_gravity"][:, :2].square().sum(-1) / 0.2)  # 身体竖直


def pose(env):
    """Joga 表 V：pose."""
    s = env.soccer_state
    cfg = env.cfg.robot
    norm = torch.linalg.vector_norm
    cmd = s["command"][:, :2]
    cmd_speed = norm(cmd, dim=-1)
    q_delta = s["joint_pos_delta"]
    pose_std = torch.where(
        cmd_speed > 0.05, cfg.pose_std_moving_rad, cfg.pose_std_standing_rad
    )  # 根据目标球速选择 std，运动时会选择较大的 std，容许更大的姿态变化
    pose = torch.exp(-(q_delta / pose_std[:, None]).square().mean(-1))
    return pose


def foot_clearance(env):
    """Joga 表 V：foot_clearance."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    cmd = s["command"][:, :2]
    cmd_speed = norm(cmd, dim=-1)
    active = (cmd_speed > 0.05).float()
    foot_speed = norm(s["foot_vel_w"][:, :, :2], dim=-1)
    return active * ((s["foot_height"] - 0.1).abs() * foot_speed).sum(-1)


def flat_orientation(env):
    """Joga 表 V：flat_orientation."""
    s = env.soccer_state
    return s["base_gravity"][:, :2].square().sum(-1)


def joint_position_limits(env):
    """Joga 表 V：joint_position_limits."""
    s = env.soccer_state
    return s["joint_limit_violation"].sum(-1)


def self_collisions(env):
    """Joga 表 V：self_collisions."""
    s = env.soccer_state
    return s["self_collision_count"]


def arm_ball_contact(env):
    """Joga 表 V：arm_ball_contact."""
    s = env.soccer_state
    return s["arm_ball_contact_count"]


def leg_ball_contact(env):
    """Joga 表 V：leg_ball_contact."""
    s = env.soccer_state
    return s["leg_ball_contact_count"]


def feet_too_close(env):
    """Joga 表 V：feet_too_close."""
    s = env.soccer_state
    return 1 - torch.exp(-200 * (0.1 - s["feet_distance_xy"]).clamp_min(0).square())


def foot_swing_height(env):
    """Joga 表 V：foot_swing_height."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    cmd = s["command"][:, :2]
    cmd_speed = norm(cmd, dim=-1)
    active = (cmd_speed > 0.05).float()
    first_ground = s["first_ground_contact"].float()
    return active * (first_ground * (s["swing_peak"] / 0.1 - 1).square()).sum(
        -1
    )  # swing_peak 近似记录本次摆腿期间达到的最大脚高
    # foot_swing_height 鼓励一次摆腿的最高高度接近 10cm


def time_to_kick(env):
    """Joga 表 V：time_to_kick."""
    s = env.soccer_state
    pre = (~s["has_struck"]).float()
    return pre


def foot_slip(env):
    """Joga 表 V：foot_slip."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    cmd = s["command"][:, :2]
    cmd_speed = norm(cmd, dim=-1)
    active = (cmd_speed > 0.05).float()
    foot_speed = norm(s["foot_vel_w"][:, :, :2], dim=-1)
    current_ground = s["ground_contact"].float()
    return active * (current_ground * foot_speed.square()).sum(-1)


def action_rate(env):
    """Joga 表 V：action_rate."""
    s = env.soccer_state
    return (s["action"] - s["previous_action"]).square().sum(-1)


def torso_angular_velocity(env):
    """Joga 表 V：torso_angular_velocity."""
    s = env.soccer_state
    return s["torso_ang_vel_b"][:, :2].square().sum(-1)


def angular_momentum(env):
    """Joga 表 V：angular_momentum."""
    s = env.soccer_state
    return s["angular_momentum"].square().sum(-1)  # 抑制机器人过大的绕质心的角动量


def soft_landing(env):
    """Joga 表 V：soft_landing."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    cmd = s["command"][:, :2]
    cmd_speed = norm(cmd, dim=-1)
    active = (cmd_speed > 0.05).float()
    first_ground = s["first_ground_contact"].float()
    return active * (first_ground * norm(s["ground_force"], dim=-1)).sum(-1)


def pelvis_height(env):
    """Joga 表 V：pelvis_height."""
    s = env.soccer_state
    return (0.75 - s["pelvis_height"]).clamp_min(0)


def foot_on_ball(env):
    """Joga 表 V：foot_on_ball."""
    s = env.soccer_state
    return s["foot_above_ball"].float().sum(-1)


def sole_contact(env):
    """Joga 表 V：sole_contact."""
    s = env.soccer_state
    touch = s["foot_ball_touch"].float()
    return touch * (
        2 * s["contact_foot_x_up"].clamp_min(0) + 4 * (s["ankle_pitch_delta"].abs() - 0.1).clamp_min(0).sum(-1)
    )


def arm_waist_deviation(env):
    """Joga 表 V：arm_waist_deviation."""
    s = env.soccer_state
    return s["arm_waist_delta"].abs().sum(-1)


def move_when_blind(env):
    """Joga 表 V：move_when_blind."""
    s = env.soccer_state
    norm = torch.linalg.vector_norm
    base_speed = norm(s["base_vel_b"][:, :2], dim=-1)
    blind = (s["blind_steps"] >= 2).float()
    q_delta = s["joint_pos_delta"]
    return blind * (base_speed.square() + 0.25 * s["base_ang_vel_b"][:, 2].square() + 0.5 * q_delta.square().sum(-1))


def neck_rate(env):
    """Joga 表 V：neck_rate."""
    s = env.soccer_state
    return s["neck_vel"].square().sum(-1) + 0.0005 * s["neck_acc"].square().sum(-1)
