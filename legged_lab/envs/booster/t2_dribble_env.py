"""运球：按目标球速持续控制足球，并逐步提高转向命令的频率。"""

import math

import torch
from isaaclab.managers import EventManager
from isaaclab.utils.math import (
    euler_xyz_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_mul,
)

from legged_lab.envs.booster.soccer_base_env import SoccerBaseEnv
from legged_lab.mdp.soccer import SoccerStepTracker
from legged_lab.mdp.t2_dribble import (
    DribbleMotion,
    WalkCommands,
    advance_dribble_exploration,
    sample_dribble_ball,
)
from legged_lab.utils.curriculum import stage_value


class T2DribbleEnv(SoccerBaseEnv):
    # T2 启动之后只改变接触材质、位姿和速度，不再写入机器人质量或惯量。
    _fixed_inertia = True

    def _can_skip_ball_state(self):
        """只有纯步态奖励才跳过足球事件。添加未知奖励项时自动保留完整计算。"""
        if (
            self.cfg.curriculum.stage != "walk"
            or not self.cfg.mask_ball_observations
            or self.stage_cfg.lost_distance_m is not None
        ):
            return False
        motion_terms = {
            "robot_velocity_tracking",
            "robot_forward",
            "heading_alignment",
            "standstill",
            "valid_step",
            "alternating_steps",
            "fall",
            "upright",
            "pose",
            "joint_position_limits",
            "self_collisions",
            "feet_too_close",
            "foot_slip",
            "soft_landing",
            "action_rate",
            "torso_angular_velocity",
            "angular_momentum",
            "foot_clearance",
            "foot_swing_height",
        }
        if self.cfg.walk.commands is not None:
            # T2RewardCfg 是纯步态奖励集合。若额外挂入足球奖励，恢复完整事件计算。
            motion_terms.update(self.cfg.walk.reward_names)
        return all(
            name in motion_terms or getattr(term, "weight", None) == 0
            for name, term in vars(self.cfg.reward).items()
            if term is not None
        )

    @property
    def stage_cfg(self):
        return getattr(self.cfg.curriculum, self.cfg.curriculum.stage)

    def normalization_floor(self, reference):
        """给三帧命令、航向角和球观测设置尺度下限，防止无球训练后输入突变。"""
        floor = torch.zeros_like(reference)
        n = self.cfg.robot.history_length * self.num_actor_obs_per_step
        history = floor[..., :n].reshape(-1, self.num_actor_obs_per_step)
        history[:, -8:-5] = self.cfg.curriculum.command_std_floor
        history[:, -5] = 0.5
        history[:, -4:] = self.cfg.curriculum.ball_std_floor
        if floor.shape[-1] > n:
            floor[..., -6:] = self.cfg.curriculum.ball_std_floor
        return floor

    def _curriculum(self):
        stage = self.stage_cfg
        return {"resampling_s": stage.resampling_s or stage_value(self.cfg.curriculum.resampling_s, self.iteration)}

    def _sample_initial_ball_state(self, env_ids):
        xy, velocity = super()._sample_initial_ball_state(env_ids)
        stage = self.stage_cfg
        if not stage.rolling_probability and not stage.near_probability:
            return xy, velocity
        draw = torch.rand(len(env_ids), device=self.device)
        return sample_dribble_ball(stage, self.cfg.curriculum, xy, velocity, draw, self._uniform)

    def _ball_is_lost(self, state):
        limit = self.stage_cfg.lost_distance_m
        if limit is None:
            return self._zeros(dtype=torch.bool)
        return state["ball_distance"] > limit

    def _allocate_buffers(self):
        super()._allocate_buffers()
        self._locomotion_only = self._can_skip_ball_state()
        self._compute_momentum = getattr(getattr(self.cfg.reward, "angular_momentum", None), "weight", 0) != 0
        self.walk_experts = None
        if self.cfg.curriculum.stage == "walk":
            self.command_generator = WalkCommands(self.cfg.walk.commands, self.command)
            self.filtered_lin_vel = self._zeros(3)
            self.filtered_ang_vel = self._zeros(3)
            self.yaw_target = self._zeros()
            self.double_support_s = self._zeros()
            self.feet_body_ids = self.foot_ids  # 旧步态 feet_y_distance 使用左右脚的顺序
        self._masked_ball = self._zeros(3)
        self.dribble_best_distance = self._zeros()
        self.dribble_elapsed_s = self._zeros()
        self.dribble_touch_age_s = self._zeros()
        self.dribble_touch_time_s = self._zeros()
        self.dribble_touch_pending = self._zeros(dtype=torch.bool)
        self.dribble_touch_confirmed = self._zeros(dtype=torch.bool)
        self.dribble_failed = self._zeros(dtype=torch.bool)
        self.dribble_initial_in_fov = self._zeros(dtype=torch.bool)
        self.gait = SoccerStepTracker(self._zeros)
        self.motion = DribbleMotion(self._zeros, self.cfg.curriculum, self.step_dt, self._locomotion_only)

    def _startup_randomization(self):
        if self.cfg.curriculum.stage != "walk":
            return super()._startup_randomization()
        if self.cfg.domain_randomization:
            self.event_manager = EventManager(self.cfg.walk.events, self)
            self.event_manager.apply(mode="startup")
        self._walk_contact_ids = self.contact.find_bodies(list(self.cfg.robot.foot_body_names))[0]
        self._walk_body_ids = self._expert_joint_ids()

    def _reset_materials(self, env_ids):
        if self.cfg.curriculum.stage != "walk":
            super()._reset_materials(env_ids)

    def attach_walk_experts(self, experts):
        """与判别器共用同一批已验证的参考帧，首轮采集前也应用 RSI。"""
        self.walk_experts = experts
        ids = torch.arange(self.num_envs, device=self.device)
        self.reset(ids)
        self._update_observations(ids)

    def _prepare_robot_reset(self, env_ids, root, q, dq):
        if self.cfg.curriculum.stage != "walk":
            return
        cfg = self.cfg.walk
        self.filtered_lin_vel[env_ids] = 0
        self.filtered_ang_vel[env_ids] = 0
        self.double_support_s[env_ids] = 0
        if not self.cfg.domain_randomization:
            return
        # 仅修改本批 reset 张量。保留本地 XY 和初始 yaw，避免把专家世界轨迹搬进相邻环境。
        if self.walk_experts is not None:
            frames = self.walk_experts.sample_reset(len(env_ids))
            use = torch.rand(len(env_ids), device=self.device) < cfg.rsi_probability
            ref = frames[:, [6, 3, 4, 5]]
            ref = torch.nn.functional.normalize(ref, dim=-1)
            yaw = euler_xyz_from_quat(ref)[2]
            zero = torch.zeros_like(yaw)
            rotation = quat_mul(root[:, 3:7], quat_from_euler_xyz(zero, zero, -yaw))
            orientation = quat_mul(rotation, ref)
            height = self.scene.env_origins[env_ids, 2] + frames[:, 2] + cfg.rsi_lift_m
            pose = torch.cat(
                (
                    height[:, None],
                    orientation,
                    quat_apply(orientation, frames[:, 42:45]),
                    quat_apply(orientation, frames[:, 45:48]),
                ),
                dim=-1,
            )
            root[:, 2:] = torch.where(use[:, None], pose, root[:, 2:])
            for target, values in ((q, frames[:, 7:30]), (dq, frames[:, 48:71])):
                target[:, self._amp_joints] = torch.where(use[:, None], values, target[:, self._amp_joints])
        # 旧步态只对身体 23 个关节施加偏移。头、腕保持默认初始姿态。
        ids = self._walk_body_ids
        q[:, ids] += torch.empty_like(q[:, ids]).uniform_(*cfg.position_offset)
        dq[:, ids] += torch.empty_like(dq[:, ids]).uniform_(*cfg.velocity_offset)
        limits = self.robot.data.joint_pos_limits[env_ids]
        q.clamp_(min=limits[..., 0], max=limits[..., 1])
        root[:, 7:] += torch.stack([self._uniform(bounds, len(env_ids)) for bounds in cfg.root_velocity], dim=1)

    def _advance_walk(self, state):
        cfg = self.cfg.walk
        data = self.robot.data
        self.filtered_lin_vel.lerp_(data.root_lin_vel_b, cfg.velocity_alpha)
        self.filtered_ang_vel.lerp_(data.root_ang_vel_w, cfg.velocity_alpha)
        # 指令在机体系保持，映射到当前航向后供足球观测和诊断使用。
        self.command.copy_(self.command_generator.to_world(state["yaw"]))
        cmd = self.command_generator.command
        moving = cmd.norm(dim=-1) >= cfg.move_threshold
        contacts = self.contact.data.net_forces_w_history[:, :, self._walk_contact_ids]
        both = (contacts.norm(dim=-1).amax(dim=1) > 1.0).all(dim=1)
        self.double_support_s[:] = torch.where(both & moving, self.double_support_s + self.step_dt, 0.0)
        self.yaw_target += cmd[:, 2] * self.step_dt
        self.yaw_target[:] = torch.where(cmd.norm(dim=-1) < 0.01, state["yaw"], self.yaw_target)
        error = (self.yaw_target - state["yaw"] + math.pi) % (2 * math.pi) - math.pi
        state["task_failure"] = (self.double_support_s > cfg.double_support_limit_s) | (error.abs() > cfg.yaw_limit_rad)
        state["yaw_rate_w"] = data.root_ang_vel_w[:, 2]

    def set_walk_velocity(self, velocity):
        yaw = euler_xyz_from_quat(self.robot.data.root_quat_w)[2]
        self.command_generator.set_fixed_world(velocity, yaw)
        self.yaw_target[:] = yaw

    @staticmethod
    def mirror_yaw(yaw):
        # 与生成观测的 Isaac 函数共用角度区间，跨 0 / 2π 时也保持一致。
        zeros = torch.zeros_like(yaw).flatten()
        q = quat_from_euler_xyz(zeros, zeros, -yaw.flatten())
        return euler_xyz_from_quat(q)[2].reshape_as(yaw)

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return
        completed = env_ids[self.dribble_elapsed_s[env_ids] > 0]
        if len(completed):
            log = self.extras.setdefault("log", {})
            lost = self._ball_is_lost(self.soccer_state)[completed]
            self.motion.log(log, completed, lost)
            log["Locomotion/fall_rate"] = self.dribble_failed[completed].float()
        if len(completed) and not self.cfg.mask_ball_observations:
            confirmed = self.dribble_touch_confirmed[completed]
            self.extras.setdefault("log", {}).update(
                {
                    "Dribble/first_touch_rate": confirmed.float(),
                    "Dribble/raw_foot_touch_rate": self.has_struck[completed].float(),
                    "Dribble/time_to_touch_capped_s": torch.where(
                        confirmed, self.dribble_touch_time_s[completed], self.max_episode_length_s
                    ),
                    "Dribble/fall_before_touch_rate": (self.dribble_failed[completed] & ~confirmed).float(),
                    "Dribble/fall_rate": self.dribble_failed[completed].float(),
                    "Dribble/initial_ball_in_fov_rate": self.dribble_initial_in_fov[completed].float(),
                }
            )
            if confirmed.any():
                self.extras["log"]["Dribble/time_to_first_touch_success_s"] = self.dribble_touch_time_s[completed][
                    confirmed
                ].clone()
        super().reset(env_ids)
        self.gait.reset(env_ids)
        self.motion.reset(env_ids)
        for name in (
            "dribble_elapsed_s",
            "dribble_touch_age_s",
            "dribble_touch_time_s",
            "dribble_touch_pending",
            "dribble_touch_confirmed",
            "dribble_failed",
        ):
            getattr(self, name)[env_ids] = 0
        if not self._locomotion_only:
            # 仅为重置行计算脚链接原点到球心的距离，不重复归约全场接触历史。
            feet = self.robot.data.body_pos_w[env_ids[:, None], self.foot_ids]
            offset = self.ball.data.root_pos_w[env_ids, None] - feet
            self.dribble_best_distance[env_ids] = offset.norm(dim=-1).amin(dim=1)
            self.dribble_initial_in_fov[env_ids] = self._camera_ball()[1][env_ids]

    def _update_events(self, state):
        if self.cfg.curriculum.stage == "walk":
            self._advance_walk(state)
        super()._update_events(state)
        root_height = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        failed = state["fallen"]
        self.dribble_failed[:] = failed
        state["dribble_failed"] = failed
        state["dribble_safe_height"] = root_height > (
            self.cfg.robot.terminate_torso_height_m + self.cfg.curriculum.touch_root_height_margin_m
        )
        if not self._locomotion_only:
            state["dribble_ground_ball"] = self.ball.data.root_pos_w[:, 2] < (
                self.scene.env_origins[:, 2] + self.cfg.ball.radius_m + self.cfg.ball.ground_tolerance_m
            )
        advance_dribble_exploration(state, self, self.cfg.curriculum, self.step_dt)
        self.motion.advance(state, self)

    def _apply_task_curriculum(self):
        stages = ("walk", "chase", "carry", "turn", "full", "touch", "straight", "legacy_full")
        self.extras["log"]["Curriculum/dribble_stage"] = stages.index(self.cfg.curriculum.stage)
        if self.stage_cfg.command_schedule:
            speed, angle = stage_value(self.stage_cfg.command_schedule, self.iteration)
            self.extras["log"]["Curriculum/speed_limit"] = speed
            self.extras["log"]["Curriculum/heading_deg"] = angle

    def _sample_commands(self, env_ids):
        if len(env_ids) == 0:
            return
        if self.cfg.curriculum.stage == "walk":
            yaw = euler_xyz_from_quat(self.robot.data.root_quat_w)[2]
            self.command_generator.sample(env_ids)
            self.yaw_target[env_ids] = yaw[env_ids]
            self.command[env_ids] = self.command_generator.to_world(yaw)[env_ids]
            self.command_remaining[env_ids] = self._uniform(self.cfg.walk.commands.resampling_time_range, len(env_ids))
            return
        commands = self.cfg.commands
        speeds, headings = commands.speed_range_m_s, commands.heading_range_rad
        if self.stage_cfg.command_schedule:
            upper, angle = stage_value(self.stage_cfg.command_schedule, self.iteration)
            speeds = (speeds[0], upper)
            headings = (-math.radians(angle), math.radians(angle))
        speed = self._uniform(speeds, len(env_ids))
        standing = torch.rand(len(env_ids), device=self.device) < commands.standing_probability
        speed.masked_fill_(standing, 0)
        yaw = euler_xyz_from_quat(self.robot.data.root_quat_w[env_ids])[2]
        direction = yaw + self._uniform(headings, len(env_ids))
        self._set_velocity_commands(env_ids, speed, direction, self._curriculum()["resampling_s"])
