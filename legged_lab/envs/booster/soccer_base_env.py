"""统一足球基础环境：场景、全身控制、观测、接触与 reset/step 公共流程。

任务扩展点：_sample_commands、_sample_initial_ball_state、_curriculum、
_apply_task_curriculum、_ball_is_lost 和 _task_success。
T2 / G1 四种技能分别在各自 *_env.py 中继承此类，基础环境不分发 skill 字符串。
"""

import math
from abc import ABC, abstractmethod

import isaaclab.sim as sim_utils
import torch
from isaaclab.managers import RewardManager
from isaaclab.scene import InteractiveScene
from isaaclab.utils.math import (
    euler_xyz_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_from_euler_xyz,
    quat_mul,
)

from legged_lab.mdp.soccer import (
    advance_ground_air_time,
    advance_soccer_events,
    advance_step_events,
    delayed_ball_observation,
)
from legged_lab.mdp.soccer_perception import (
    add_t2_ball_angle_noise,
    ball_detection_probability,
    ball_in_camera_fov,
    joga_ball_in_image,
    sample_ball_delay_steps,
)
from legged_lab.perception.pam import FrozenPam, build_context
from legged_lab.utils.env_utils.soccer_scene import (
    SoccerSceneCfg,
    configure_soccer_contact_filters,
)
from rsl_rl.env import VecEnv


class SoccerBaseEnv(VecEnv, ABC):
    # 默认保留完整场景状态。任务可在初始化时根据实际启用的奖励跳过未使用的中间量。
    _locomotion_only = False
    _compute_momentum = True
    _fixed_inertia = False
    _amp_enabled = False

    def __init__(self, cfg, headless=True):
        if cfg.perception_mode not in ("dr", "ideal", "pam"):
            raise ValueError("Choose dr, ideal or pam perception.")
        self.pam = None
        if cfg.perception_mode == "pam":
            if not cfg.robot.pam_supported:
                raise ValueError(
                    f"{cfg.robot.model_name} has no compatible fitted PAM feature layout. "
                    "Use dr or ideal perception; T2 PAM checkpoints cannot be reused."
                )
            if not cfg.pam.checkpoint_path:
                raise ValueError("PAM requires a fitted checkpoint: set pam.checkpoint_path or --pam_checkpoint.")
            self.pam = FrozenPam(cfg.pam.checkpoint_path, cfg.device, cfg.pam.allow_synthetic_checkpoint)
            self.pam.calibration.check_environment(cfg.perception, cfg.ball.radius_m)
        if cfg.curriculum_steps_per_iteration != 24:
            raise ValueError("Keep curriculum and PPO rollout lengths aligned at 24 steps.")
        self.cfg, self.headless, self.device = cfg, headless, cfg.device
        self.num_envs = cfg.scene.num_envs
        self.physics_dt = cfg.sim.dt
        self.step_dt = cfg.sim.dt * cfg.sim.decimation
        if not 0 < cfg.perception.vision_fps <= 1.0 / self.step_dt + 1e-6:
            raise ValueError("Camera update rate must be positive and no faster than the policy observation rate.")
        if (
            min(
                cfg.domain_rand.ball_delay_mean_ms,
                cfg.domain_rand.ball_delay_std_ms,
                cfg.domain_rand.ball_delay_max_steps,
            )
            < 0
        ):
            raise ValueError("Visual delay mean, standard deviation and maximum steps must be nonnegative.")
        self.max_episode_length_s = cfg.scene.max_episode_length_s
        self.max_episode_length = math.ceil(self.max_episode_length_s / self.step_dt)
        torch.manual_seed(cfg.scene.seed)
        self.sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                device=self.device,
                dt=self.physics_dt,
                render_interval=cfg.sim.decimation,
                physx=sim_utils.PhysxCfg(
                    gpu_max_rigid_patch_count=cfg.sim.physx.gpu_max_rigid_patch_count,
                    enable_ccd=False,  # GPU PhysX in Isaac Sim 5.1 ignores scene CCD requests.
                ),
            )
        )
        self.scene = InteractiveScene(SoccerSceneCfg(cfg))
        configure_soccer_contact_filters(self.scene, cfg.robot)
        self.sim.reset()
        self.robot, self.ball = self.scene["robot"], self.scene["ball"]
        self.contact = self.scene.sensors["contact_sensor"]
        self.ball_contact = self.scene.sensors["ball_contact"]
        self.ground_sensors = [self.scene.sensors[f"{side}_ground_contact"] for side in ("left", "right")]
        if not cfg.robot.self_contact_sensors:
            raise ValueError("Table V self-collision penalty requires self_contact_sensors=True.")
        self.self_sensors = [
            self.scene.sensors[f"self_contact_{i}"] for i in range(len(cfg.robot.collision_body_names))
        ]
        self.control_ids, names = self.robot.find_joints(list(cfg.robot.control_joint_names), preserve_order=True)
        if names != list(cfg.robot.control_joint_names):
            raise RuntimeError("The robot joint order does not match the configured URDF action order.")
        self.num_actions = len(self.control_ids)
        self.foot_ids, _ = self.robot.find_bodies(list(cfg.robot.foot_body_names), preserve_order=True)
        self.camera_id = self.robot.find_bodies(cfg.perception.camera_body_name)[0][0]
        # torso 刚体
        self.torso_id = self.robot.find_bodies(cfg.robot.torso_body_name)[0][0]
        # pelvis 刚体
        self.pelvis_id = self.robot.find_bodies(cfg.robot.pelvis_body_name)[0][0]
        # A stock G1 has no actuated neck; keep actual Nx0 tensors, not fake neck joints.
        self.neck_ids = self._ordered_joint_ids(cfg.robot.neck_joint_names)
        self.waist_ids = self._ordered_joint_ids(cfg.robot.waist_joint_names)
        # 两个脚踝的 pitch 关节
        self.ankle_pitch_ids = self.robot.find_joints(list(cfg.robot.ankle_pitch_joint_names), preserve_order=True)[0]
        # 这里定义了一个 pose_penalty_ids 的关节簇，主要包括肩部、肘部、腕部和腰部除了 yaw 之外的关节
        self.pose_penalty_ids = self.robot.find_joints(list(cfg.robot.pose_penalty_joint_patterns))[0]
        self.ball_foot_ids = [cfg.robot.collision_body_names.index(name) for name in cfg.robot.foot_body_names]
        self.ball_arm_ids = [
            i
            for i, n in enumerate(cfg.robot.collision_body_names)
            if any(x in n for x in ("shoulder", "elbow", "wrist"))
        ]
        self.ball_leg_ids = [
            i for i, n in enumerate(cfg.robot.collision_body_names) if any(x in n for x in ("hip", "knee"))
        ]
        self.termination_ids = self.contact.find_bodies(list(cfg.robot.termination_body_names))[0]
        self.num_actor_obs_per_step = 14 + 3 * self.num_actions
        self.training_steps = 0  # Saved by the soccer runner; independent of reset/episode counters.
        self.extras = {"observations": {}}
        self._allocate_buffers()
        self.reward_manager = RewardManager(cfg.reward, self)
        self._startup_randomization()
        self._cache_index_tensors()
        # 启动随机化完成后再读取。仅在整个训练期间刚体质量、惯量不变时复用。
        self._mass_properties = self._read_mass_properties() if self._fixed_inertia and self._compute_momentum else None
        self.reset(torch.arange(self.num_envs, device=self.device))
        self._update_observations(torch.arange(self.num_envs, device=self.device))

    def _cache_index_tensors(self):
        """启动时已用列表完成碰撞体匹配，之后只需在仿真设备上按固定顺序索引。"""
        for name in (
            "control_ids",
            "foot_ids",
            "termination_ids",
            "neck_ids",
            "waist_ids",
            "ankle_pitch_ids",
            "pose_penalty_ids",
            "ball_foot_ids",
            "ball_arm_ids",
            "ball_leg_ids",
        ):
            setattr(self, name, torch.as_tensor(getattr(self, name), device=self.device, dtype=torch.long))

    def _ordered_joint_ids(self, names):
        if not names:
            return []
        ids, actual = self.robot.find_joints(list(names), preserve_order=True)
        if actual != list(names):
            raise RuntimeError(f"Robot joints do not match the configured order: {names}")
        return ids

    def _zeros(self, *shape, dtype=torch.float):
        return torch.zeros(self.num_envs, *shape, device=self.device, dtype=dtype)

    def _uniform(self, bounds, count=None):
        return torch.empty(self.num_envs if count is None else count, device=self.device).uniform_(*bounds)

    def _allocate_buffers(self):
        self.episode_length_buf = self._zeros(dtype=torch.long)
        self.action = self._zeros(self.num_actions)
        self.previous_action = self._zeros(self.num_actions)
        self.command = self._zeros(3)
        self.command_remaining = self._zeros()
        self.push_remaining = self._zeros()
        self.encoder_bias = self._zeros(self.num_actions)
        self.ball_delay_steps = self._zeros(dtype=torch.long)
        self._ball_delay_initialized = self._zeros(dtype=torch.bool)
        self.ball_history = self._zeros(self.cfg.domain_rand.ball_delay_max_steps + 1, 4)
        self.held_ball = self._zeros(3)
        self._vision_phase = self._zeros()
        self.actor_history = self._zeros(self.cfg.robot.history_length, self.num_actor_obs_per_step)
        self.critic_history = self._zeros(self.cfg.robot.history_length, self.num_actor_obs_per_step)
        self.has_struck = self._zeros(dtype=torch.bool)
        self.strike_age = self._zeros()
        self.touch_count = self._zeros(dtype=torch.long)
        self.previous_ball_contact = self._zeros(dtype=torch.bool)
        self.previous_ball_speed = self._zeros()
        self.side_touch_latched = self._zeros(dtype=torch.bool)
        self.settle_time = self._zeros()
        self.blind_steps = self._zeros(dtype=torch.long)
        self.previous_ground = self._zeros(2, dtype=torch.bool)
        self.foot_air_time = self._zeros(2)
        self.swing_peak = self._zeros(2)
        self.previous_neck_vel = self._zeros(len(self.neck_ids))
        self._camera_offset = torch.tensor(self.cfg.perception.camera_offset_m, device=self.device).expand(
            self.num_envs, -1
        )
        mount = torch.tensor(self.cfg.perception.camera_orientation_wxyz, dtype=torch.float, device=self.device)
        if mount.shape != (4,) or not torch.isfinite(mount).all() or mount.norm() <= 1e-6:
            raise ValueError("Camera orientation must be a finite, nonzero [qw, qx, qy, qz] quaternion.")
        self._camera_mount_quat = (mount / mount.norm()).expand(self.num_envs, -1)
        self._gravity = self._zeros(3)
        self._gravity[:, 2] = -1

    def _startup_randomization(self):
        ids = torch.arange(self.num_envs, device=self.device)
        inertia = self.ball.root_physx_view.get_inertias()
        inertia[:] = 0
        inertia[:, [0, 4, 8]] = self.cfg.ball.inertia_factor * self.cfg.ball.mass_kg * self.cfg.ball.radius_m**2
        self.ball.root_physx_view.set_inertias(inertia, ids.cpu())
        # Same shape-index resolution used by Isaac Lab's material randomizer.
        shape_start = 0
        self._foot_shape_ids = []
        for body_id, path in enumerate(self.robot.root_physx_view.link_paths[0]):
            count = self.robot._physics_sim_view.create_rigid_body_view(path).max_shapes
            if body_id in self.foot_ids:
                self._foot_shape_ids.extend(range(shape_start, shape_start + count))
            shape_start += count
        if shape_start != self.robot.root_physx_view.max_shapes or not self._foot_shape_ids:
            raise RuntimeError("Could not resolve robot foot collider shapes for material randomization.")
        if not self.cfg.domain_randomization:
            return
        self.encoder_bias.uniform_(*self.cfg.domain_rand.joint_encoder_bias_rad)
        coms = self.robot.root_physx_view.get_coms()
        for axis, bounds in enumerate(self.cfg.domain_rand.torso_com_offset_m):
            coms[:, self.torso_id, axis] += self._uniform(bounds).to(coms.device)
        self.robot.root_physx_view.set_coms(coms, ids.cpu())

    @property
    def iteration(self):
        return self.training_steps // self.cfg.curriculum_steps_per_iteration

    def set_training_iteration(self, iteration):
        self.training_steps = int(iteration) * self.cfg.curriculum_steps_per_iteration

    @property
    def ball_delay_ms(self):
        return self.ball_delay_steps.float() * self.step_dt * 1000.0

    @abstractmethod
    def _curriculum(self):
        """返回当前任务的课程值，任务参数位于对应 *_cfg.py。"""
        raise NotImplementedError

    @abstractmethod
    def _sample_commands(self, env_ids):
        """采样世界系目标球速。"""
        raise NotImplementedError

    def _sample_initial_ball_state(self, env_ids):
        """静止球默认初始化；接球任务覆盖此方法，生成运动中的来球。"""
        count = len(env_ids)
        xy = torch.stack(
            (
                self._uniform(self.cfg.ball.initial_distance_range_m, count),
                self._uniform(self.cfg.ball.initial_lateral_range_m, count),
            ),
            dim=-1,
        )
        return xy, torch.zeros(count, 3, device=self.device)

    def _set_velocity_commands(self, env_ids, speed, direction, duration):
        self.command[env_ids, 0] = speed * direction.cos()
        self.command[env_ids, 1] = speed * direction.sin()
        self.command[env_ids, 2] = 0
        self.command_remaining[env_ids] = self._uniform(duration, len(env_ids))

    def _apply_task_curriculum(self):
        """任务可在这里更新奖励权重；公共环境不规定课程内容。"""

    def _ball_is_lost(self, state):
        return state["ball_pos_yaw"][:, :2].norm(dim=-1) > self.cfg.robot.terminate_ball_distance_m

    def _task_success(self, state):
        return self._zeros(dtype=torch.bool)

    def _prepare_robot_reset(self, env_ids, root, q, dq):
        """任务可在写入仿真之前调整本批机器人的参考姿态与速度。"""

    def _reset_materials(self, env_ids):
        """足球回合随机材质。使用启动材质事件的任务可覆盖此方法。"""
        n = len(env_ids)
        if self.cfg.domain_randomization:
            buckets = self.cfg.domain_rand.material_buckets
            # 材质接口使用 CPU 下标，一次重置只传回一次。
            cpu_ids = env_ids.cpu()
            robot_material = self.robot.root_physx_view.get_material_properties()
            foot_buckets = torch.linspace(*self.cfg.domain_rand.foot_ground_friction, buckets)
            foot_mu = foot_buckets[torch.randint(buckets, (n,))]
            for component in (0, 1):
                robot_material[cpu_ids[:, None], self._foot_shape_ids, component] = foot_mu[:, None]
            self.robot.root_physx_view.set_material_properties(robot_material, cpu_ids)
            material = self.ball.root_physx_view.get_material_properties()
            mu_buckets = torch.linspace(*self.cfg.domain_rand.ball_ground_friction, buckets)
            mu = mu_buckets[torch.randint(buckets, (n,))]
            material[cpu_ids, :, 0] = mu[:, None]
            material[cpu_ids, :, 1] = mu[:, None]
            restitution_buckets = torch.linspace(*self.cfg.ball.restitution_range, buckets)
            material[cpu_ids, :, 2] = restitution_buckets[torch.randint(buckets, (n,))][:, None]
            self.ball.root_physx_view.set_material_properties(material, cpu_ids)

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        self.scene.reset(env_ids)
        q = self.robot.data.default_joint_pos[env_ids].clone()
        dq = self.robot.data.default_joint_vel[env_ids].clone()
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        yaw = self._uniform(self.cfg.domain_rand.reset_yaw_rad, n)
        if self.cfg.domain_randomization:
            root[:, :2] += torch.stack([self._uniform(self.cfg.domain_rand.reset_xy_m, n) for _ in range(2)], dim=-1)
        else:
            yaw[:] = 0
        zero = torch.zeros_like(yaw)
        root[:, 3:7] = quat_from_euler_xyz(zero, zero, yaw)
        root[:, 7:] = 0
        self._prepare_robot_reset(env_ids, root, q, dq)
        self.robot.write_joint_state_to_sim(q, dq, env_ids=env_ids)
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        ball = self.ball.data.default_root_state[env_ids].clone()
        xy, velocity = self._sample_initial_ball_state(env_ids)
        c, s = yaw.cos(), yaw.sin()
        ball[:, 0] = root[:, 0] + c * xy[:, 0] - s * xy[:, 1]
        ball[:, 1] = root[:, 1] + s * xy[:, 0] + c * xy[:, 1]
        ball[:, 2] = self.scene.env_origins[env_ids, 2] + self.cfg.ball.radius_m + self.cfg.ball.spawn_clearance_m
        ball[:, 3:7] = 0
        ball[:, 3] = 1
        ball[:, 7] = c * velocity[:, 0] - s * velocity[:, 1]
        ball[:, 8] = s * velocity[:, 0] + c * velocity[:, 1]
        ball[:, 9:] = 0
        # Start incoming ground passes with approximately pure rolling.
        ball[:, 10] = -ball[:, 8] / self.cfg.ball.radius_m
        ball[:, 11] = ball[:, 7] / self.cfg.ball.radius_m
        self.ball.write_root_pose_to_sim(ball[:, :7], env_ids=env_ids)
        self.ball.write_root_velocity_to_sim(ball[:, 7:], env_ids=env_ids)
        self._reset_materials(env_ids)
        for name in (
            "action",
            "previous_action",
            "ball_history",
            "held_ball",
            "actor_history",
            "critic_history",
            "has_struck",
            "strike_age",
            "touch_count",
            "previous_ball_contact",
            "previous_ball_speed",
            "side_touch_latched",
            "settle_time",
            "blind_steps",
            "previous_ground",
            "foot_air_time",
            "swing_peak",
            "previous_neck_vel",
            "episode_length_buf",
        ):
            getattr(self, name)[env_ids] = 0
        self._sample_visual_delay(env_ids)
        self._vision_phase[env_ids] = torch.rand(n, device=self.device)
        self.push_remaining[env_ids] = self._uniform(self.cfg.domain_rand.push_interval_s, n)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self._sample_commands(env_ids)
        self.extras.setdefault("log", {}).update(self.reward_manager.reset(env_ids))

    def _sample_visual_delay(self, env_ids):
        """T2 per-reset normal delay; Joga per-startup discrete-uniform delay."""
        if (self.cfg.domain_randomization and self.cfg.perception_mode == "dr") or (
            self.cfg.perception_mode == "pam" and self.cfg.pam.retain_latency
        ):
            dr = self.cfg.domain_rand
            if not dr.ball_delay_resample_on_reset:
                env_ids = env_ids[~self._ball_delay_initialized[env_ids]]
            n = len(env_ids)
            if n == 0:
                return
            if dr.ball_delay_distribution == "discrete_uniform":
                self.ball_delay_steps[env_ids] = torch.randint(0, dr.ball_delay_max_steps + 1, (n,), device=self.device)
            else:
                self.ball_delay_steps[env_ids] = sample_ball_delay_steps(
                    n,
                    self.step_dt,
                    dr.ball_delay_mean_ms,
                    dr.ball_delay_std_ms,
                    dr.ball_delay_max_steps,
                    self.device,
                )
            self._ball_delay_initialized[env_ids] = True
        else:
            self.ball_delay_steps[env_ids] = 0

    def _expert_joint_ids(self):
        """按名称映射专家关节，独立于 PhysX 的内部排列。"""
        names = [
            name
            for name in self.cfg.robot.control_joint_names
            if name not in self.cfg.robot.neck_joint_names and "wrist" not in name
        ]
        if len(names) != 23:
            raise ValueError("Expected 23 T2 expert joints after excluding head and wrists.")
        return torch.tensor(self._ordered_joint_ids(names), device=self.device)

    def enable_locomotion_amp(self, cfg):
        """供训练和冒烟检查使用。"""
        self._amp_joints = self._expert_joint_ids()
        elbows, actual = self.robot.find_bodies(list(cfg.elbow_names), preserve_order=True)
        if list(actual) != list(cfg.elbow_names):
            raise ValueError("T2 AMP elbow link names do not match the articulation.")
        self._amp_elbows = torch.tensor(elbows, device=self.device)
        self._amp_offsets = torch.tensor(cfg.hand_offsets, device=self.device).expand(self.num_envs, -1, -1)
        self._amp_enabled = True

    def _amp_frame(self, feet):
        """对应专家每行的 [7:71]，依次为关节角、脚和手、根速度、关节速度。"""
        data = self.robot.data
        offsets = quat_apply(data.body_quat_w[:, self._amp_elbows].reshape(-1, 4), self._amp_offsets.reshape(-1, 3))
        hands = data.body_pos_w[:, self._amp_elbows] + offsets.reshape(self.num_envs, 2, 3)
        delta = torch.cat((feet, hands), dim=1) - data.root_pos_w[:, None]
        root = data.root_quat_w[:, None].expand(-1, 4, -1)
        local = quat_apply_inverse(root.reshape(-1, 4), delta.reshape(-1, 3)).reshape(self.num_envs, 12)
        return torch.cat(
            (
                data.joint_pos[:, self._amp_joints],
                local,
                data.root_lin_vel_b,
                data.root_ang_vel_b,
                data.joint_vel[:, self._amp_joints],
            ),
            dim=-1,
        )

    def _ground_forces(self):
        return torch.stack([sensor.data.force_matrix_w[:, 0].sum(-2) for sensor in self.ground_sensors], 1)

    def _foot_state(self, feet, ground_force):
        """奖励与 Critic 共用的足部状态。重置后必须读取当前帧的接触力。"""
        ground_contact = (
            ground_force.norm(dim=-1) > self.cfg.robot.foot_contact_threshold_n
        )  # [N, 2] 左右脚是否有效接触地面，即超过设定的阈值
        ground_z = self.scene.env_origins[:, 2]  # [N] 场景地形块原点的世界高度
        # Ground height uses tile origin; +/-1 cm terrain error is documented.
        foot_height = (
            feet[:, :, 2] - ground_z[:, None] - self.cfg.robot.foot_surface_offset_m
        )  # [N, 2] 估算的左右脚足底距离地面的高度。foot_surface_offset 用于减去足部原点和足底的偏差
        return foot_height, ground_contact

    def _geometry(self, ground_force=None):
        data = self.robot.data  # data 储存机器人相关数据
        _, _, yaw = euler_xyz_from_quat(data.root_quat_w)  # [N] 只拿出机器人的 yaw 朝向
        feet = data.body_pos_w[:, self.foot_ids]  # [N, 2, 3] 机器人脚部世界坐标
        if ground_force is None:
            ground_force = self._ground_forces()  # [N, 2, 3] Terrain-filtered normal forces in world frame.
        foot_height, ground_contact = self._foot_state(feet, ground_force)
        lower, upper = (
            data.soft_joint_pos_limits[:, :, 0],
            data.soft_joint_pos_limits[:, :, 1],
        )  # [N, J] 各 joint 软限位的上下届
        q_delta = data.joint_pos - data.default_joint_pos  # [N, J] 当前关节角相对于默认关节角的偏移
        # 每个刚体独立取历史峰值，合并后一次完成全部刚体的阈值判断。
        contact_peaks = torch.stack(
            [sensor.data.force_matrix_w_history.norm(dim=-1).flatten(1).amax(-1) for sensor in self.self_sensors],
            dim=-1,
        )
        s = {
            "base_pos_w": data.root_pos_w,
            "base_vel_w": data.root_lin_vel_w,
            "foot_pos_w": feet,
            "torso_gravity": quat_apply_inverse(data.body_quat_w[:, self.torso_id], self._gravity),
            "torso_ang_vel_b": quat_apply_inverse(
                data.body_quat_w[:, self.torso_id], data.body_ang_vel_w[:, self.torso_id]
            ),
            "foot_height": foot_height,  # [N, 2] 左右脚估算足底离地面高度
            "foot_vel_w": data.body_link_lin_vel_w[:, self.foot_ids],  # [N, 2, 3] 左右脚足部速度在世界系中的描述
            "ground_force": ground_force,  # [N, 2, 3] 两只脚与地面接触力
            "ground_contact": ground_contact,  # [N, 2] 两只脚是否与地面形成接触
            "feet_distance_xy": (feet[:, 0, :2] - feet[:, 1, :2]).norm(dim=-1),  # [N] 两只脚的 xy 距离，即水平距离
            "joint_pos_delta": q_delta[
                :, self.control_ids
            ],  # [N, A] 相对默认关节角偏移量；T2 与带 JOGA 颈部的 G1 均为 31 个受控关节。
            "joint_limit_violation": (lower - data.joint_pos).clamp_min(0) + (data.joint_pos - upper).clamp_min(
                0
            ),  # [N, J] 评价关节是否超限位的一个量
            "self_collision_count": (contact_peaks > 10).float().sum(-1),  # 自碰撞力超过 10N 的被监测碰撞刚体数量
            "yaw": yaw,  # 机器人 yaw 朝向
        }
        if self._compute_momentum:
            s["angular_momentum"] = self._angular_momentum()  # 绕机器人质心的总角动量在世界系中的表达
        if self._locomotion_only:
            return s

        ground_z = self.scene.env_origins[:, 2]
        yaw_quat = quat_from_euler_xyz(
            torch.zeros_like(yaw), torch.zeros_like(yaw), yaw
        )  # [N, 4] 拿出机器人系的四元数，但是只保留 yaw 分量，roll 和 pitch 置零
        relative_ball = (
            self.ball.data.root_pos_w - data.root_pos_w
        )  # [N, 3] 足球相对于机器人原点的坐标。但是注意这里还是在世界坐标系
        ball_yaw = quat_apply_inverse(
            yaw_quat, relative_ball
        )  # [N, 3] 足球在只保留机器人朝向的坐标系中的坐标。因为这里使用的是 yaw_quat
        ball_b = quat_apply_inverse(data.root_quat_w, relative_ball)  # [N, 3] 足球在机器人坐标系中的坐标
        foot_quat = data.body_quat_w[:, self.foot_ids]  # [N, 2, 4] 机器人脚部世界姿态
        # [:, None] 等价于 .unsqueeze(1)，将足球位置从 (N, 3) 变成 (N, 1, 3)
        foot_ball = self.ball.data.root_pos_w[:, None] - feet  # [N, 2, 3] 得到足球相对于左脚和右脚的坐标
        local_ball = quat_apply_inverse(foot_quat.reshape(-1, 4), foot_ball.reshape(-1, 3)).reshape(
            self.num_envs, 2, 3
        )  # [N, 2, 3] 储存每个环境中足球在左脚和右脚坐标系中的坐标
        distances = foot_ball.norm(dim=-1)  # [N, 2] 足球相对于左脚和右脚的距离
        nearest = distances.argmin(-1)  # [N,] 每个环境中距离足球更近的那只脚的索引
        index = torch.arange(self.num_envs, device=self.device)  # [N,] 取出环境索引
        # [N,] 这一项计算距离足球更近的那一只脚与足球的对齐程度，返回的是每个环境中足球在距离足球更近的那只脚的坐标系的 y 分量。也就是说，足球越是垂直于脚内侧（外侧），值越高
        side_alignment = (local_ball / distances[:, :, None].clamp_min(1e-6))[
            index, nearest, 1
        ].abs()  # 或者说用于描述球是否位于最近脚的侧面
        foot_yaw = quat_apply_inverse(
            yaw_quat[:, None].expand(-1, 2, -1).reshape(-1, 4),
            (feet - data.root_pos_w[:, None]).reshape(-1, 3),
        ).reshape(
            self.num_envs, 2, 3
        )  # [N, 2, 3] 两只脚在对齐 yaw 的机器人坐标系中的坐标
        ball_forces = (
            self.ball_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=1).squeeze(1)
        )  # [N, B] 足球与每个被监测机器人刚体之间，窗口内接触力大小的最大值
        if ball_forces.shape[1] != len(self.cfg.robot.collision_body_names):
            raise RuntimeError("Ball contact filters do not resolve to one entry per configured collision body.")
        foot_contact = (ball_forces[:, self.ball_foot_ids] > self.cfg.robot.strike_contact_threshold_n).any(
            -1
        )  # [N] 左右脚是否至少有一只脚与足球形成有效接触
        x_axis = torch.zeros(self.num_envs, 2, 3, device=self.device)
        x_axis[:, :, 0] = 1
        foot_x_w = quat_apply(foot_quat.reshape(-1, 4), x_axis.reshape(-1, 3)).reshape(
            self.num_envs, 2, 3
        )  # [N, 2, 3] 两只脚 x 轴在世界坐标系中的朝向
        s.update(
            {
                "ball_pos_w": self.ball.data.root_pos_w,
                "ball_pos_yaw": ball_yaw,  # 球在保留机器人朝向坐标系中的坐标
                "ball_pos_b": ball_b,  # 球在机器人坐标系中的坐标
                "ball_vel_w": self.ball.data.root_lin_vel_w,  # 球的线速度在世界系中的描述
                "ball_vel_b": quat_apply_inverse(
                    data.root_quat_w, self.ball.data.root_lin_vel_w
                ),  # 球速在机器人坐标系下的描述
                "base_vel_b": data.root_lin_vel_b,  # root 速度在机器人坐标系下的描述
                "base_ang_vel_b": data.root_ang_vel_b,
                "base_gravity": data.projected_gravity_b,
                "foot_ball_touch": foot_contact,  # [N] 左右脚是否与足球接触
                "side_alignment": side_alignment,  # [N] 球位于最近脚侧面的程度
                "nearest_foot_distance": distances[index, nearest],  # [N] 足球离两只脚的最近距离
                "nearest_foot_same_side": (
                    foot_yaw[index, nearest, 1] * ball_yaw[:, 1] >= 0
                ),  # [N] 足球和最近脚是否在机器人身体同侧
                "contact_foot_x_up": foot_x_w[
                    index, nearest, 2
                ],  # [N] 距离球最近的脚的脚尖是不是朝上，返回最近脚的局部 x 轴在世界 z 方向上的分量
                "foot_above_ball": (local_ball[:, :, :2].norm(dim=-1) < self.cfg.ball.radius_m) & (
                    feet[:, :, 2] > self.ball.data.root_pos_w[:, None, 2]
                ),  # [N, 2] 某只脚是不是在足球上面，是一个近似的几何判断
                "ankle_pitch_delta": q_delta[
                    :, self.ankle_pitch_ids
                ],  # [N, 2] 脚踝 pitch 分量偏移默认关节角度的大小，用于衡量脚部是否上挑
                "arm_waist_delta": q_delta[:, self.pose_penalty_ids],  # [N, P] pose_penalty_ids 关节簇中的关节角度偏差
                "neck_vel": data.joint_vel[:, self.neck_ids],  # [N, K] 颈部速度；JOGA 的 K=2。
                "neck_acc": (
                    data.joint_vel[:, self.neck_ids] - self.previous_neck_vel
                ) / self.step_dt,  # [N, K] 颈部转动加速度。
                "pelvis_height": data.body_pos_w[:, self.pelvis_id, 2] - ground_z,  # [N] 骨盆高度
                "arm_ball_contact_count": (
                    (ball_forces[:, self.ball_arm_ids] > 5).float().sum(-1)
                ),  # [N] 与足球接触力超过 5N 的手臂碰撞刚体的数量
                "leg_ball_contact_count": (
                    (ball_forces[:, self.ball_leg_ids] > 5).float().sum(-1)
                ),  # [N] 与足球接触力超过 5N 的腿部碰撞刚体的数量
            }
        )
        in_zone = (ball_yaw[:, :2] - ball_yaw.new_tensor([0.2, 0])).norm(
            dim=-1
        ) < 0.2  # in_zone 衡量足球是否脱离机器人的控制范围，由足球是否超出机器人面前正前方 0.2m 位置过多来判断
        s["in_trap_zone"] = (
            in_zone
            & (ball_yaw[:, 0] > 0)
            & (self.ball.data.root_pos_w[:, 2] < ground_z + self.cfg.ball.radius_m + self.cfg.ball.ground_tolerance_m)
        )
        return s

    def _read_mass_properties(self):
        view = self.robot.root_physx_view
        masses = view.get_masses().to(self.device, copy=self._fixed_inertia)
        inertia = view.get_inertias().to(self.device, copy=self._fixed_inertia).reshape(self.num_envs, -1, 3, 3)
        return masses, inertia

    def _angular_momentum(self):
        # Sum orbital and rotational momentum around the whole-body COM.
        data = self.robot.data
        masses, inertia = self._mass_properties or self._read_mass_properties()
        pos = data.body_com_pos_w
        velocity = data.body_com_lin_vel_w
        center = (pos * masses[:, :, None]).sum(1) / masses.sum(1, keepdim=True)
        orbital = torch.cross(pos - center[:, None], masses[:, :, None] * velocity, dim=-1)
        omega_local = quat_apply_inverse(
            data.body_com_quat_w.reshape(-1, 4), data.body_ang_vel_w.reshape(-1, 3)
        ).reshape_as(velocity)
        spin_local = (inertia @ omega_local.unsqueeze(-1)).squeeze(-1)
        spin = quat_apply(data.body_com_quat_w.reshape(-1, 4), spin_local.reshape(-1, 3)).reshape_as(velocity)
        return (orbital + spin).sum(1)  # _angular_momentum 返回机器人绕整体质心的总角动量

    def _fallen(self):
        # 同一判据用于事件惩罚、回合统计和终止，接触不限于地面。
        height = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        contact = self.contact.data.net_forces_w_history[:, :, self.termination_ids].norm(dim=-1)
        return (height < self.cfg.robot.terminate_torso_height_m) | (contact.flatten(1).amax(-1) > 1)

    def _update_events(self, state):
        if self._locomotion_only:
            advance_step_events(state, self)
        else:
            advance_soccer_events(
                state, self, self.cfg.robot, self._curriculum(), self.step_dt, self.cfg.commands.loft_penalty
            )
        self.soccer_state = state  # state 和 soccer_state 就是 s

    def _camera_ball(self):
        """Configured geometric camera: T2 +Z/angular or Joga +X/pinhole."""
        data = self.robot.data
        head_quat = data.body_quat_w[:, self.camera_id]
        self.camera_pos_w = data.body_pos_w[:, self.camera_id] + quat_apply(head_quat, self._camera_offset)
        self.camera_quat_w = quat_mul(head_quat, self._camera_mount_quat)
        self.ball_to_camera = quat_apply_inverse(self.camera_quat_w, self.ball.data.root_pos_w - self.camera_pos_w)
        perception = self.cfg.perception
        if perception.camera_model == "joga_pinhole":
            in_fov = joga_ball_in_image(self.ball_to_camera, self.cfg.ball.radius_m, perception)
        else:
            in_fov = ball_in_camera_fov(
                self.ball_to_camera, perception.camera_horizontal_fov_deg, perception.camera_vertical_fov_deg
            )
        return self.ball_to_camera, in_fov

    def _observe_ball(self, xyz, in_fov):
        """Shared vision clock/delay/hold, with DR or frozen PAM observation generation."""
        data = self.robot.data
        cfg = self.cfg.perception
        yaw = euler_xyz_from_quat(data.root_quat_w)[2]
        zero = torch.zeros_like(yaw)
        yaw_quat = quat_from_euler_xyz(zero, zero, yaw)
        relative_ball_yaw = quat_apply_inverse(yaw_quat, self.ball.data.root_pos_w - data.root_pos_w)
        if cfg.camera_model == "joga_pinhole":
            # Pure simulation stage: geometric observations, no invented fitted PAM,
            # and no T2 body-occlusion / distance-dropout / planar-angle noise.
            occluded = torch.zeros_like(in_fov)
            probability = in_fov.float()
        else:
            probability, occluded = ball_detection_probability(relative_ball_yaw, in_fov, cfg)
        self.ball_in_view = in_fov & ~occluded
        observed = xyz
        detected = self.ball_in_view
        pam_diagnostics = {}
        if self.pam is not None:
            context = build_context(
                xyz,
                data.root_ang_vel_b,
                data.joint_vel[:, self.neck_ids],
                data.joint_vel[:, self.waist_ids],
                data.projected_gravity_b,
                quat_apply_inverse(data.root_quat_w, self.ball.data.root_pos_w - data.root_pos_w),
            )
            observed, detected, pam_diagnostics = self.pam.sample(context, in_fov)
            probability = pam_diagnostics["detection_probability"]
            # The learned detection probability replaces DR body-occlusion/dropout heuristics.
            self.ball_in_view = in_fov
        elif self.cfg.perception_mode == "dr" and self.cfg.observation_noise and cfg.camera_model == "t2_angular":
            detected = torch.rand(self.num_envs, device=self.device) < probability
            height = (self.camera_pos_w[:, 2] - self.ball.data.root_pos_w[:, 2]).clamp_min(0.1)
            noisy_yaw = relative_ball_yaw.clone()
            noisy_yaw[:, :2] = add_t2_ball_angle_noise(relative_ball_yaw[:, :2], height, cfg.ball_angle_noise_scale)
            # kick 输出的是带噪的朝向系 xy。保留其噪声公式，再转回 Joga 所需的三维相机系。
            noisy_world = data.root_pos_w + quat_apply(yaw_quat, noisy_yaw)
            observed = quat_apply_inverse(self.camera_quat_w, noisy_world - self.camera_pos_w)
        self._vision_phase += cfg.vision_fps * self.step_dt
        update_mask = self._vision_phase >= 1.0
        self._vision_phase[:] = torch.where(update_mask, self._vision_phase - 1.0, self._vision_phase)
        ball_obs = delayed_ball_observation(
            self.ball_history, observed, detected, self.ball_delay_steps, self.held_ball, update_mask
        )
        self.extras["perception"] = {
            "ball_camera_position": xyz,
            "in_fov": in_fov,
            "body_occluded": occluded,
            "detection_probability": probability,
            "detection_flag": detected,
            "vision_update": update_mask,
            "ball_delay_steps": self.ball_delay_steps,
            "ball_delay_ms": self.ball_delay_ms,
            **pam_diagnostics,
        }
        return ball_obs, self.ball_in_view

    def _critic_privileged(self, reset_ids, state):
        """无重置时复用奖励帧。重置会执行 sim.forward，之后只重读 Critic 需要的字段。"""
        data = self.robot.data
        reuse = state is not None and len(reset_ids) == 0
        if reuse:
            height, contact, force = state["foot_height"], state["ground_contact"], state["ground_force"]
        else:
            force = self._ground_forces()
            height, contact = self._foot_state(data.body_pos_w[:, self.foot_ids], force)
        if getattr(self.cfg, "mask_ball_observations", False):
            ball_pos = ball_vel = self._masked_ball
        elif reuse:
            ball_pos, ball_vel = state["ball_pos_b"], state["ball_vel_b"]
        else:
            ball_pos = quat_apply_inverse(data.root_quat_w, self.ball.data.root_pos_w - data.root_pos_w)
            ball_vel = quat_apply_inverse(data.root_quat_w, self.ball.data.root_lin_vel_w)
        # critic 的额外特权信息
        return torch.cat(
            (
                data.root_lin_vel_b,  # 机体系线速度
                height,  # 足部高度
                contact.float(),  # 脚与地面是否接触
                self.foot_air_time,  # 腾空时间
                force.flatten(1),  # 接触力
                ball_pos,  # 机体系真值球位置
                ball_vel,  # 机体系真值球速度
            ),
            -1,
        )

    def _update_observations(self, reset_ids, state=None):
        data = self.robot.data
        xyz, in_fov = self._camera_ball()
        ball_obs, visible = self._observe_ball(xyz, in_fov)
        self.blind_steps[:] = torch.where(ball_obs[:, 3].bool(), 0, self.blind_steps + 1)
        yaw = euler_xyz_from_quat(data.root_quat_w)[2][:, None]
        # 观测配置在这里
        clean = torch.cat(
            (
                data.root_ang_vel_b,  # 机体系角速度
                data.projected_gravity_b,  # 重力投影
                data.joint_pos[:, self.control_ids]
                - data.default_joint_pos[:, self.control_ids],  # 关节位置相对默认姿态
                data.joint_vel[:, self.control_ids] - data.default_joint_vel[:, self.control_ids],  # 关节速度相对默认值
                self.action,  # 上一步动作
                self.command,  # 世界系目标球速度；walk 预训练用世界系机器人 XY 速度和转向角速度
                yaw,  # 机器人航向角
                torch.cat((xyz, visible.float()[:, None]), -1),  # 相机系中的球位置以及可见标志 visible
            ),
            -1,
        )
        actor = clean.clone()
        actor[:, 6 : 6 + self.num_actions] += self.encoder_bias
        actor[:, -4:] = ball_obs
        if getattr(self.cfg, "mask_ball_observations", False):
            clean[:, -4:] = 0
            actor[:, -4:] = 0
        if self.cfg.observation_noise:
            a = self.cfg.noise
            for start, end, scale in (
                (0, 3, a.ang_vel_noise_rad_s),
                (3, 6, a.gravity_noise),
                (6, 6 + self.num_actions, a.joint_pos_noise_rad),
                (6 + self.num_actions, 6 + 2 * self.num_actions, a.joint_vel_noise_rad_s),
            ):
                actor[:, start:end] += (2 * torch.rand_like(actor[:, start:end]) - 1) * scale
        for history, frame in ((self.actor_history, actor), (self.critic_history, clean)):
            history[:, :-1] = history[:, 1:].clone()
            history[:, -1] = frame
            history[reset_ids] = frame[reset_ids, None].expand(-1, self.cfg.robot.history_length, -1)
        privileged = self._critic_privileged(reset_ids, state)
        self.actor_obs = self.actor_history.flatten(1).clamp(
            -self.cfg.robot.observation_clip, self.cfg.robot.observation_clip
        )
        self.critic_obs = torch.cat((self.critic_history.flatten(1), privileged), -1).clamp(
            -self.cfg.robot.observation_clip, self.cfg.robot.observation_clip
        )
        self.extras["observations"] = {"critic": self.critic_obs}

    def get_observations(self):
        return self.actor_obs, self.extras

    def step(self, actions, render=True):
        self.extras = {"log": {}}
        self.previous_action[:] = self.action
        self.action[:] = actions.to(self.device).clamp(-self.cfg.robot.action_clip, self.cfg.robot.action_clip)
        self.command_remaining -= self.step_dt
        if not getattr(self.cfg, "resample_after_reward", False):
            self._sample_commands((self.command_remaining <= 0).nonzero().flatten())
        if self.cfg.domain_randomization:
            self.push_remaining -= self.step_dt
            ids = (self.push_remaining <= 0).nonzero().flatten()
            if len(ids):
                ranges = self.cfg.domain_rand.push_linear_velocity + self.cfg.domain_rand.push_angular_velocity
                velocity = torch.stack([self._uniform(bounds, len(ids)) for bounds in ranges], -1)
                self.robot.write_root_velocity_to_sim(velocity, env_ids=ids)
                self.push_remaining[ids] = self._uniform(self.cfg.domain_rand.push_interval_s, len(ids))
        targets = self.robot.data.default_joint_pos.clone()
        targets[:, self.control_ids] += self.cfg.robot.action_scale * self.action
        limits = self.robot.data.joint_pos_limits
        targets = torch.maximum(torch.minimum(targets, limits[:, :, 1]), limits[:, :, 0])
        for _ in range(self.cfg.sim.decimation):
            self.robot.set_joint_position_target(targets)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)
            ground_force = self._ground_forces()
            advance_ground_air_time(
                self.foot_air_time,
                ground_force,
                self.physics_dt,
                self.cfg.robot.foot_contact_threshold_n,
            )
        self.episode_length_buf += 1
        s = self._geometry(ground_force)
        s["fallen"] = self._fallen()
        self._update_events(s)
        # Blind penalties reflect the observation available when selecting this action.
        self._apply_task_curriculum()
        reward = self.reward_manager.compute(self.step_dt)
        if self._amp_enabled:
            # 必须在自动 reset 之前取得终止帧。walk 不需要为 AMP 打开球几何计算。
            self.extras["locomotion_amp"] = (
                self._amp_frame(s["foot_pos_w"]),
                s.get("ball_distance"),
                s.get("foot_ball_touch"),
            )
        if not self._locomotion_only:
            self.previous_ball_speed[:] = self.ball.data.root_lin_vel_w[:, :2].norm(dim=-1)
            self.previous_ball_contact[:] = s["foot_ball_touch"]
            self.previous_neck_vel[:] = s["neck_vel"]
        self.previous_ground[:] = s["ground_contact"]
        self.swing_peak.masked_fill_(s["ground_contact"], 0)
        time_out = self.episode_length_buf >= self.max_episode_length
        fallen = s["fallen"]
        lost = self._ball_is_lost(s)
        success = self._task_success(s)
        done = fallen | lost | time_out | success
        if "task_failure" in s:
            done |= s["task_failure"]
        # 先用策略选动作时看到的命令计分，然后为下帧观测采样。终止环境由 reset 采样。
        if getattr(self.cfg, "resample_after_reward", False):
            self._sample_commands(((self.command_remaining <= 0) & ~done).nonzero().flatten())
        ids = done.nonzero().flatten()
        self.extras["time_outs"] = time_out
        self.extras["log"]["Curriculum/iteration"] = float(self.iteration)
        if len(ids):
            self.extras["log"]["Episode/fall_rate"] = fallen[ids].float().mean()
            self.extras["log"]["Episode/receive_success"] = success[ids].float().mean()
        self.reset(ids)
        self._update_observations(ids, s)
        self.training_steps += 1
        if not self.headless and render:
            self.sim.render()
        return self.actor_obs, reward, done, self.extras
