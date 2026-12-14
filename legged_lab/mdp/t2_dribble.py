"""T2 dribble exploration rewards; engineering additions, not Joga Table V.

The helper advances once per policy step. RewardManager multiplies by step_dt,
so distance progress and discrete events are returned as rates.
"""

import math

import torch


@torch.no_grad()
def walk_symmetry(env, obs=None, actions=None, obs_type="policy"):
    """对三帧 Actor 观测和 31 关节动作做左右镜像。只用于 walk 的策略镜像损失。"""
    if obs_type != "policy":
        raise ValueError("Walk symmetry is only for policy mirror loss.")
    if not hasattr(env, "_walk_mirror"):
        names = env.cfg.robot.control_joint_names
        swapped = [
            n.replace("left_", "right_") if n.startswith("left_") else n.replace("right_", "left_") for n in names
        ]
        ids = torch.tensor([names.index(n) for n in swapped], device=env.device)
        signs = env.command.new_tensor([1 if "pitch" in n else -1 for n in names])
        env._walk_mirror = ids, signs
    ids, signs = env._walk_mirror
    if actions is not None:
        actions = torch.cat((actions, actions[:, ids] * signs))
    if obs is not None:
        # PPO 传入的是归一化观测，左右关节的统计不一定对称。还原后变换，避免二次更新统计。
        norm = env.walk_obs_normalizer
        frames = norm.inverse(obs).reshape(len(obs), env.cfg.robot.history_length, env.num_actor_obs_per_step)
        mirror = frames.clone()
        # X/Z 角速度、重力 Y 分量、世界系目标 Vy、目标 yaw rate 变号。球信息恒为零。
        mirror[..., [0, 2, 4, -7, -6]] *= -1
        mirror[..., -5] = env.mirror_yaw(frames[..., -5])
        joints = frames[..., 6:-8].reshape(len(obs), frames.shape[1], 3, len(ids))
        mirror[..., 6:-8] = (joints[..., ids] * signs).flatten(2)
        normalized = (mirror.flatten(1) - norm._mean) / (norm._std + norm.eps)
        obs = torch.cat((obs, normalized))
    return obs, actions


class WalkCommands:
    """复用 MultiUniform 的五组机体系指令分布，批量采样避免逐个读取 GPU 下标。"""

    def __init__(self, cfg, command):
        self.command = torch.zeros_like(command)
        self.probability = command.new_tensor(cfg.case_ratios)
        self.bounds = command.new_tensor([(c.lin_vel_x, c.lin_vel_y, c.ang_vel_z) for c in cfg.case_ranges])
        if self.bounds.shape != (cfg.num_cases, 3, 2) or self.probability.shape != (cfg.num_cases,):
            raise ValueError("Invalid walk command cases")

    def sample(self, ids):
        cases = torch.multinomial(self.probability, len(ids), replacement=True)
        low, high = self.bounds[cases].unbind(-1)
        self.command[ids] = torch.lerp(low, high, torch.rand_like(low))

    def to_world(self, yaw):
        x, y, rate = self.command.unbind(-1)
        c, s = yaw.cos(), yaw.sin()
        return torch.stack((c * x - s * y, s * x + c * y, rate), -1)

    def set_fixed_world(self, velocity, yaw):
        # 播放时沿用 --ball_velocity VX VY 的世界系语义，并取消随机转向。
        x, y = velocity
        c, s = yaw.cos(), yaw.sin()
        self.command[:, 0] = c * x + s * y
        self.command[:, 1] = -s * x + c * y
        self.command[:, 2] = 0


def walk_termination(env):
    """沿用旧步态的每秒权重，RewardManager 按 step_dt 积分，超时不罚。"""
    s = env.soccer_state
    return (s["fallen"] | s["task_failure"]) & (env.episode_length_buf < env.max_episode_length)


def advance_dribble_exploration(state, buffers, cfg, dt):
    b, s = buffers, state
    b.dribble_elapsed_s += dt
    safe = (
        (-s["torso_gravity"][:, 2] >= math.cos(math.radians(cfg.max_touch_tilt_deg)))
        & s["dribble_safe_height"]
        & ~s["dribble_failed"]
    )
    s["dribble_safe"] = safe
    if getattr(b, "_locomotion_only", False):
        return
    ground_ball = s["dribble_ground_ball"]
    # Budget is bounded by the initial distance. Retreating/reapproaching earns nothing.
    distance = s["nearest_foot_distance"]
    progress = (b.dribble_best_distance - distance).clamp_min(0)
    s["dribble_approach_progress"] = progress * safe * ~b.dribble_touch_confirmed * ~b.dribble_touch_pending
    b.dribble_best_distance[:] = torch.minimum(b.dribble_best_distance, distance)
    new_contact = s["foot_ball_touch"] & ~b.previous_ball_contact
    start = new_contact & safe & ground_ball & ~b.dribble_touch_confirmed & ~b.dribble_touch_pending
    b.dribble_touch_time_s[:] = torch.where(start, b.dribble_elapsed_s, b.dribble_touch_time_s)
    b.dribble_touch_pending[:] = (b.dribble_touch_pending | start) & safe & ground_ball
    b.dribble_touch_age_s[:] = torch.where(b.dribble_touch_pending & ~start, b.dribble_touch_age_s + dt, 0.0)
    confirmed = b.dribble_touch_pending & (b.dribble_touch_age_s >= cfg.touch_confirmation_s - 1e-6)
    s["dribble_first_valid_touch"] = confirmed & ~b.dribble_touch_confirmed
    b.dribble_touch_confirmed |= confirmed
    b.dribble_touch_pending &= ~confirmed


def approach_progress(env):
    """Reward only new best progress towards either foot, before the first touch."""
    return env.soccer_state["dribble_approach_progress"] / env.step_dt


def first_valid_touch(env):
    """One bonus per episode, after the post-contact stability confirmation."""
    return env.soccer_state["dribble_first_valid_touch"].float() / env.step_dt


def fall(env):
    """Per-terminal-event cost; matches the environment's fall definition."""
    return env.soccer_state["dribble_failed"].float() / env.step_dt


def sample_dribble_ball(stage, cfg, xy, velocity, draw, uniform):
    """同一次抽样划分互斥的滚动、近球、普通静止球。速度在初始朝向系，基础环境负责旋转和自转。"""
    rolling = draw < stage.rolling_probability
    near = (draw >= stage.rolling_probability) & (draw < stage.rolling_probability + stage.near_probability)
    if stage.rolling_distance_m is not None:
        xy[:, 0] = torch.where(rolling, uniform(stage.rolling_distance_m, len(draw)), xy[:, 0])
    if stage.near_probability:
        xy[:, 0] = torch.where(near, uniform(cfg.near_distance_m, len(draw)), xy[:, 0])
    velocity[:, 0] = rolling * uniform(stage.rolling_speed_m_s, len(draw))
    return xy, velocity


def motion_targets(s, cfg, locomotion_only=False):
    """世界系水平运动目标，仅用于仿真奖励和诊断，不给 Actor 增加真值。"""
    command = s["command"][:, :2]
    speed = command.norm(dim=-1)
    direction = command / speed[:, None].clamp_min(1e-6)
    s.update(command_speed=speed, direction=direction, moving=speed > 0.05)
    if locomotion_only:
        return
    delta = s["ball_pos_w"][:, :2] - s["base_pos_w"][:, :2]
    distance = delta.norm(dim=-1)
    to_ball = delta / distance[:, None].clamp_min(1e-6)
    ball = s["ball_vel_w"][:, :2]
    # 球已在脚边时不要求倒退。对横向或背后的球，也允许主动重新接近。
    closing = cfg.chase_gain * (distance - cfg.chase_target_m).clamp_min(0)
    if cfg.stage == "chase":
        # 球已向前滚动时，保留按球速跟随的目标。静止近球则鼓励继续迈步触球。
        minimum = (speed.clamp_max(cfg.chase_min_speed) - ball.norm(dim=-1)).clamp_min(0)
        closing = torch.maximum(closing, minimum)
    target = ball + closing[:, None] * to_ball
    target = target / (target.norm(dim=-1, keepdim=True) / cfg.chase_speed_limit).clamp_min(1)
    extra = cfg.control_speed_gain * (speed - 0.9).clamp_min(0)
    excess = (distance - cfg.control_radius_m - extra).clamp_min(0)
    gate = torch.exp(-(excess / cfg.control_decay_m).square())
    x, y = s["ball_pos_yaw"][:, :2].unbind(-1)
    dx = (cfg.control_x_m[0] - x).clamp_min(0) + (x - cfg.control_x_m[1] - extra).clamp_min(0)
    dy = (y.abs() - cfg.control_y_m).clamp_min(0)
    s.update(
        ball_distance=distance,
        to_ball=to_ball,
        chase_target=target,
        control_gate=gate,
        controlled=(dx == 0) & (dy == 0) & s["dribble_ground_ball"],
        control_zone=torch.exp(-(dx.square() + dy.square()) / cfg.control_decay_m**2),
        loose_ball=(distance - 1.0 - extra).clamp(0, 2),
    )


class DribbleMotion:
    """每个环境单独维护滤波、独立触球确认与整回合统计。每个策略步只更新一次。"""

    def __init__(self, zeros, cfg, dt, locomotion_only=False):
        self.cfg, self.dt = cfg, dt
        self.alpha = 1 - math.exp(-dt / cfg.velocity_smoothing_s)
        self.walk = cfg.stage == "walk"
        self.buffers = {}
        self.sums = {}
        self.zeros = zeros
        self.edges = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.5)
        if locomotion_only:
            return
        for key in (
            "robot_velocity",
            "ball_velocity",
            "last_robot",
            "last_ball",
            "candidate_robot",
            "candidate_ball",
            "first_robot",
        ):
            self.buffers[key] = zeros(2)
        for key in (
            "released",
            "count",
            "last_time",
            "candidate_time",
            "age",
            "pending",
            "interval",
            "recovery_age",
            "recoveries",
            "recovery_total",
            "post_distance",
        ):
            self.buffers[key] = zeros()

    def reset(self, ids):
        for buf in self.buffers.values():
            buf[ids] = 0
        for buf in self.sums.values():
            buf[ids] = 0

    def _add(self, name, x):
        if name not in self.sums:
            self.sums[name] = self.zeros()
        self.sums[name] += x

    def advance(self, s, env):
        cfg = self.cfg
        motion_targets(s, cfg, env._locomotion_only)
        robot = s["base_vel_w"][:, :2]
        direction = s["direction"]
        speed = s["command_speed"]
        active = s["moving"]
        safe = s["dribble_safe"]
        forward = (robot * direction).sum(-1)
        heading = torch.stack((s["yaw"].cos(), s["yaw"].sin()), -1)
        s["heading_alignment"] = (heading * direction).sum(-1).clamp_min(0) * active
        s["robot_velocity_tracking"] = torch.exp(-((robot - s["command"][:, :2]) / cfg.velocity_sigma).square().sum(-1))
        s["robot_forward"] = torch.minimum(forward.clamp_min(0), speed) / speed.clamp_min(0.3) * active
        robot_speed = robot.norm(dim=-1)
        s["standstill"] = active & (robot_speed < 0.08)
        step_dir = s["to_ball"] if cfg.stage == "chase" else direction
        env.gait.advance(s, step_dir, safe & active, cfg, self.dt)
        self._add("frames", 1)
        self._add("moving", active)
        self._add("standstill", s["standstill"])
        self._add("robot_speed", robot_speed)
        self._add("forward_speed", forward * active)
        self._add("tracking_error", (robot - s["command"][:, :2]).norm(dim=-1))
        if self.walk and "yaw_rate_w" in s:
            self._add("yaw_rate_error", (s["yaw_rate_w"] - s["command"][:, 2]).abs())
            self._add("walk_failure", s["task_failure"].float())
        self._add("steps", s["valid_step"])
        self._add("stride", s["step_travel"])
        self._add("double_support", s["ground_contact"].all(-1))
        self._add("flight", ~s["ground_contact"].any(-1))
        self._add("vertical_sq", s["base_vel_w"][:, 2].square())
        self._add("sync_landing", s["first_ground_contact"].all(-1))
        self._add("landings", s["first_ground_contact"].any(-1))
        self._add("slip", (s["ground_contact"] * s["foot_vel_w"][:, :, :2].norm(dim=-1)).sum(-1))
        if env._locomotion_only:
            return
        b = self.buffers
        ball = s["ball_vel_w"][:, :2]
        b["robot_velocity"].lerp_(robot, self.alpha)
        b["ball_velocity"].lerp_(ball, self.alpha)
        along = (b["robot_velocity"] * direction).sum(-1)
        ball_along = (b["ball_velocity"] * direction).sum(-1)
        s["chase_velocity"] = torch.exp(-((robot - s["chase_target"]) / cfg.velocity_sigma).square().sum(-1))
        s["controlled_velocity"] = s["control_gate"] * torch.exp(
            -((ball - s["command"][:, :2]) / cfg.ball_velocity_sigma).square().sum(-1)
        )
        shared = torch.minimum(along, ball_along).clamp_min(0) * active * safe * s["dribble_ground_ball"]
        s["joint_progress"] = s["control_gate"] * torch.minimum(shared, speed) / speed.clamp_min(0.3)
        if self.walk:
            s["repeat_touch"] = torch.zeros_like(active)
            return
        self._touches(s, env)
        self._follow(s, env, shared)

    def _touches(self, s, env):
        """记录接触开始时的位姿；接触结束后仍可完成稳定确认。"""
        b, cfg = self.buffers, self.cfg
        now = env.dribble_elapsed_s
        root, ball = s["base_pos_w"][:, :2], s["ball_pos_w"][:, :2]
        first = s["dribble_first_valid_touch"]
        stable = s["dribble_safe"] & s["dribble_ground_ball"]
        start_first = env.dribble_touch_pending & (env.dribble_touch_age_s == 0)
        b["first_robot"][:] = torch.where(start_first[:, None], root, b["first_robot"])
        direction = s["direction"]
        moved = ((root - b["last_robot"]) * direction).sum(-1) >= cfg.repeat_robot_m
        pushed = ((ball - b["last_ball"]) * direction).sum(-1) >= cfg.repeat_ball_m
        start = (
            (b["count"] > 0)
            & s["foot_ball_touch"]
            & ~env.previous_ball_contact
            & (b["released"] >= cfg.touch_release_s - 1e-6)
            & (now - b["last_time"] >= cfg.repeat_interval_s - 1e-6)
            & (b["pending"] == 0)
            & stable
            & moved
            & pushed
            & s["moving"]
            & (s["control_gate"] >= 0.5)
        )
        b["released"][:] = torch.where(s["foot_ball_touch"], 0.0, b["released"] + self.dt)
        pending = ((b["pending"] > 0) | start) & stable
        b["age"][:] = torch.where(pending & ~start, b["age"] + self.dt, 0.0)
        repeat = pending & (b["age"] >= cfg.touch_confirmation_s - 1e-6)
        b["pending"][:] = pending & ~repeat
        s["repeat_touch"] = repeat
        # 第一脚和后续脚均以接触起点为基准，防止确认窗口内的位移被漏计。
        for key, pos in (("robot", root), ("ball", ball)):
            candidate, last = b["candidate_" + key], b["last_" + key]
            candidate[:] = torch.where((start_first | start)[:, None], pos, candidate)
            last[:] = torch.where((first | repeat)[:, None], candidate, last)
        b["candidate_time"][:] = torch.where(start_first | start, now, b["candidate_time"])
        b["interval"] += repeat * (b["candidate_time"] - b["last_time"])
        b["last_time"][:] = torch.where(first | repeat, b["candidate_time"], b["last_time"])
        b["count"] += first | repeat

    def _follow(self, s, env, shared):
        b = self.buffers
        d = s["ball_distance"]
        radial = (s["base_vel_w"][:, :2] * s["to_ball"]).sum(-1)
        self._add("distance", d)
        self._add("controlled", s["controlled"])
        self._add("together_m", shared * s["controlled"] * self.dt)
        self._add("speed_error", (s["ball_vel_w"][:, :2] - s["command"][:, :2]).norm(dim=-1))
        self._add("chasing", d > 1)
        self._add("chase_speed", radial * (d > 1))
        # 超过 1m 后首次重新进入控球区才算一次恢复。
        recovering = (b["recovery_age"] > 0) | (d > 1)
        recovered = recovering & s["controlled"]
        b["recoveries"] += recovered
        b["recovery_total"] += recovered * b["recovery_age"]
        b["recovery_age"][:] = torch.where(recovering & ~recovered, b["recovery_age"] + self.dt, 0.0)
        after = env.dribble_elapsed_s - env.dribble_touch_time_s
        post = (env.dribble_touch_pending | env.dribble_touch_confirmed) & (after <= 1.0 + 1e-5)
        displacement = (s["base_pos_w"][:, :2] - b["first_robot"]).norm(dim=-1)
        b["post_distance"][:] = torch.where(post, displacement, b["post_distance"])
        start = env.dribble_touch_pending & (env.dribble_touch_age_s == 0)
        for key, value in (("post_frames", post.float()), ("post_speed", s["base_vel_w"][:, :2].norm(dim=-1) * post)):
            self._add(key, value)
            self.sums[key][:] = torch.where(start, value, self.sums[key])
        for i, (low, high) in enumerate(zip(self.edges, self.edges[1:])):
            mask = (d >= low) & (d < high)
            self._add(f"n{i}", mask)
            self._add(f"radial{i}", radial * mask)

    def log(self, log, ids, lost):
        a, b = self.sums, self.buffers
        n = a["frames"][ids].clamp_min(1)
        log.update(
            {
                "Locomotion/robot_speed": a["robot_speed"][ids] / n,
                "Locomotion/step_frequency": a["steps"][ids] / (n * self.dt),
                "Locomotion/double_support_rate": a["double_support"][ids] / n,
                "Locomotion/flight_rate": a["flight"][ids] / n,
                "Locomotion/vertical_velocity_rms": (a["vertical_sq"][ids] / n).sqrt(),
                "Locomotion/foot_slip": a["slip"][ids] / n,
            }
        )

        def conditional(key, num, den):
            # 没有对应事件的回合不参与均值，避免用 0 代替缺失值。
            x, count = num[ids], den[ids]
            values = (x / count.clamp_min(1))[count > 0]
            if values.numel():
                log[key] = values

        conditional("Locomotion/standstill_rate", a["standstill"], a["moving"])
        conditional("Locomotion/synchronous_landing_rate", a["sync_landing"], a["landings"])
        conditional("Locomotion/forward_speed", a["forward_speed"], a["moving"])
        conditional("Locomotion/stride_length", a["stride"], a["steps"])
        if self.walk:
            log["Locomotion/velocity_error"] = a["tracking_error"][ids] / n
            if "yaw_rate_error" in a:
                log["Locomotion/yaw_rate_error"] = a["yaw_rate_error"][ids] / n
                log["Locomotion/tracking_termination_rate"] = a["walk_failure"][ids]
            return
        count = b["count"][ids]
        log.update(
            {
                "Dribble/second_touch_rate": (count >= 2).float(),
                "Dribble/third_touch_rate": (count >= 3).float(),
                "Dribble/valid_touch_count": count,
                "Dribble/controlled_time_rate": a["controlled"][ids] / n,
                "Dribble/controlled_distance": a["together_m"][ids],
                "Dribble/ball_distance": a["distance"][ids] / n,
                "Dribble/velocity_error": a["speed_error"][ids] / n,
                "Dribble/lost_ball_rate": lost.float(),
            }
        )
        conditional("Dribble/time_between_touches", b["interval"], b["count"] - 1)
        conditional("Dribble/recovery_time", b["recovery_total"], b["recoveries"])
        conditional("Dribble/chase_speed", a["chase_speed"], a["chasing"])
        # 仅在第一脚确认后且完整观察到 1 s 时比较跟进，短回合另报覆盖率。
        complete = (a["post_frames"] >= round(1 / self.dt) + 1) & (b["count"] > 0)
        conditional("Dribble/post_touch_robot_speed", a["post_speed"], a["post_frames"] * complete)
        conditional("Dribble/post_touch_displacement", b["post_distance"], complete.float())
        log["Dribble/post_touch_window_rate"] = complete[ids].float()
        for i, (low, high) in enumerate(zip(self.edges, self.edges[1:])):
            conditional(f"Chase/radial_speed_{low:g}_{high:g}m", a[f"radial{i}"], a[f"n{i}"])


def robot_velocity_tracking(env):
    return env.soccer_state["robot_velocity_tracking"].float()


def robot_forward(env):
    return env.soccer_state["robot_forward"].float()


def heading_alignment(env):
    return env.soccer_state["heading_alignment"].float()


def standstill(env):
    return env.soccer_state["standstill"].float()


def valid_step(env):
    return env.soccer_state["valid_step"].float() / env.step_dt


def alternating_steps(env):
    return env.soccer_state["alternating_steps"].float() / env.step_dt


def chase_velocity(env):
    return env.soccer_state["chase_velocity"].float()


def control_zone(env):
    return env.soccer_state["control_zone"].float()


def controlled_velocity(env):
    return env.soccer_state["controlled_velocity"].float()


def joint_progress(env):
    return env.soccer_state["joint_progress"].float()


def repeat_touch(env):
    return env.soccer_state["repeat_touch"].float() / env.step_dt


def loose_ball(env):
    return env.soccer_state["loose_ball"].float()
