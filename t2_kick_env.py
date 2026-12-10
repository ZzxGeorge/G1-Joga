import isaaclab.sim as sim_utils
import isaacsim.core.utils.torch as torch_utils  # type: ignore
import numpy as np
import torch
from isaaclab.assets.articulation import Articulation
from isaaclab.assets.rigid_object import RigidObject
from isaaclab.managers import EventManager, RewardManager
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.sensors.camera import TiledCamera
from isaaclab.sim import PhysxCfg, SimulationContext
from isaaclab.utils.buffers import CircularBuffer, DelayBuffer
from isaaclab.utils.math import (
    euler_xyz_from_quat,
    quat_apply,
    quat_apply_yaw,
    quat_conjugate,
    quat_mul,
    sample_uniform,
)

from legged_lab.envs.booster.t2_env import T2Env
from legged_lab.envs.booster.t2_kick_cfg import T2KickEnvCfg
from legged_lab.mdp.motion_loader import MotionCommand
from legged_lab.utils.env_utils.scene import (
    BallTerrainScene,
    BallTerrainSceneCfg,
    SceneCfg,
)
from legged_lab.utils.perception_logger import PerceptionLogger
from rsl_rl.utils import AMPLoader


class T2KickEnv(T2Env):
    def __init__(self, cfg: T2KickEnvCfg, headless):
        self.cfg = cfg
        self.headless = headless
        self.device = self.cfg.device
        self.physics_dt = self.cfg.sim.dt
        self.step_dt = self.cfg.sim.decimation * self.cfg.sim.dt
        self.num_envs = self.cfg.scene.num_envs
        self.seed(cfg.scene.seed)

        sim_cfg = sim_utils.SimulationCfg(
            device=cfg.device,
            dt=cfg.sim.dt,
            render_interval=cfg.sim.decimation,
            physx=PhysxCfg(gpu_max_rigid_patch_count=cfg.sim.physx.gpu_max_rigid_patch_count),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
        )
        self.sim = SimulationContext(sim_cfg)

        if cfg.scene.use_flat_ball_terrain:
            scene_cfg = BallTerrainSceneCfg(config=cfg.scene, physics_dt=self.physics_dt, step_dt=self.step_dt)
            self.scene = BallTerrainScene(scene_cfg, ball_terrain_height=cfg.scene.ball_terrain_height)
        else:
            scene_cfg = SceneCfg(config=cfg.scene, physics_dt=self.physics_dt, step_dt=self.step_dt)
            self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()

        self.robot: Articulation = self.scene["robot"]
        self.ball: RigidObject = self.scene["ball"]
        self.contact_sensor: ContactSensor = self.scene.sensors["contact_sensor"]
        self.ball_contact_sensor: ContactSensor = self.scene.sensors["ball_contact_sensor"]

        if self.cfg.scene.height_scanner.enable_height_scan:
            self.height_scanner: RayCaster = self.scene.sensors["height_scanner"]
        if self.cfg.scene.lidar.enable_lidar:
            self.lidar: RayCaster = self.scene.sensors["lidar"]
        if self.cfg.scene.depth_camera.enable_depth_camera:
            self.depth_camera: TiledCamera = self.scene.sensors["depth_camera"]

        self.motion_command = MotionCommand(cfg=self.cfg.motion_tracking, env=self)
        self.command_generator = self.motion_command
        self.basic_reward_manager = RewardManager(self.cfg.reward.basic_reward, self)
        self.task_reward_manager = RewardManager(self.cfg.reward.task_reward, self)
        self.reward_manager = self.task_reward_manager

        self.init_buffers()

        perception_logging_cfg = getattr(self.cfg, "perception_logging", None)
        self.perception_logger = PerceptionLogger(
            enable=perception_logging_cfg.enable if perception_logging_cfg is not None else False,
            output_dir=perception_logging_cfg.output_dir if perception_logging_cfg is not None else "",
            env_ids=(
                list(perception_logging_cfg.env_ids)
                if perception_logging_cfg is not None and perception_logging_cfg.env_ids
                else None
            ),
            num_envs_to_log=perception_logging_cfg.num_envs_to_log if perception_logging_cfg is not None else 1,
            flush_interval_steps=(
                perception_logging_cfg.flush_interval_steps if perception_logging_cfg is not None else 1
            ),
            max_rows_per_file=(
                perception_logging_cfg.max_rows_per_file if perception_logging_cfg is not None else 1
            ),
            device=self.device,
        )

        self.amp_loader = AMPLoader(
            motion_files=self.cfg.amp_motion_files,
            device=self.device,
            time_between_frames=self.step_dt,
            num_preload_transitions=50000,
            preload_transition_steps=2,
        )
        self.motion_len = self.amp_loader.trajectory_num_frames[0]

        env_ids = torch.arange(self.num_envs, device=self.device)
        self.event_manager = EventManager(self.cfg.domain_rand.events, self)
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")
        self.reset(env_ids)

    def init_buffers(self):
        ball_delay_params = self.cfg.domain_rand.ball_delay.params
        camera_local_vec = ball_delay_params.get(
            "camera_local_vec",
            (0.08622, 0.0, 0.08288, 0.46229037, 0.0, 0.88672860, 0.0),
        )
        if len(camera_local_vec) != 7:
            raise ValueError(f"camera_local_vec should contain [x, y, z, qw, qx, qy, qz], got {camera_local_vec}.")
        self.camera_local_vec = torch.tensor(camera_local_vec, dtype=torch.float, device=self.device).repeat(
            (self.num_envs, 1)
        )
        self.camera_hfov = float(ball_delay_params.get("camera_hfov_deg", 105.0)) / 180.0 * torch.pi
        self.camera_vfov = float(ball_delay_params.get("camera_vfov_deg", 94.0)) / 180.0 * torch.pi
        self.camera_body_occlusion_x = float(ball_delay_params.get("camera_body_occlusion_x", 0.0))
        self.camera_body_occlusion_detect_prob = float(ball_delay_params.get("camera_body_occlusion_detect_prob", 0.1))
        self.camera_pos_w = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.camera_quat_w = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device)
        self.ball_to_camera = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        self.ball_in_view = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ball_buffer = DelayBuffer(20, self.num_envs, device=self.device)
        self.ball_buffer.compute(torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device))
        self.vision_fps = float(ball_delay_params.get("vision_fps", 25.0))
        self.ball_angle_noise_scale = float(ball_delay_params.get("ball_angle_noise_scale", 0.05))
        self._vision_phase = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ball_contact_buffer = CircularBuffer(50, self.num_envs, device=self.device)
        self.ball_contact_buffer.append(torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device))
        self.ball_too_far_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.kick_count_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.last_ball_dist = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ball_dist = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ball_friction_forces = sample_uniform(0.1, 0.3, self.num_envs, self.device)

        self.perception_episode_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.perception_episode_id = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self.perception_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.extras = {}

        self.max_episode_length_s = self.cfg.scene.max_episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.step_dt)
        self.num_dofs = self.robot.data.default_joint_pos.shape[1]
        self.control_head_joints = bool(getattr(self.cfg.robot, "control_head_joints", False))
        self.num_actions = 25 if self.control_head_joints else 23
        self.clip_actions = self.cfg.normalization.clip_actions
        self.clip_obs = self.cfg.normalization.clip_observations

        self.action_scale = self.cfg.robot.action_scale
        self.action_buffer = DelayBuffer(
            self.cfg.domain_rand.action_delay.params["max_delay"], self.num_envs, device=self.device
        )
        self.action_buffer.compute(
            torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        )
        if self.cfg.domain_rand.action_delay.enable:
            time_lags = torch.randint(
                low=self.cfg.domain_rand.action_delay.params["min_delay"],
                high=self.cfg.domain_rand.action_delay.params["max_delay"] + 1,
                size=(self.num_envs,),
                dtype=torch.int,
                device=self.device,
            )
            self.action_buffer.set_time_lag(time_lags, torch.arange(self.num_envs, device=self.device))
        self.delay_substeps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.robot_cfg = SceneEntityCfg(name="robot")
        self.robot_cfg.resolve(self.scene)
        self.termination_contact_cfg = SceneEntityCfg(
            name="contact_sensor", body_names=self.cfg.robot.terminate_contacts_body_names
        )
        self.termination_contact_cfg.resolve(self.scene)
        self.feet_cfg = SceneEntityCfg(name="contact_sensor", body_names=self.cfg.robot.feet_body_names)
        self.feet_cfg.resolve(self.scene)

        self.feet_body_ids, _ = self.robot.find_bodies(
            name_keys=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )
        self.head_body_ids, _ = self.robot.find_bodies(name_keys=["head_pitch_link"], preserve_order=True)
        self.elbow_body_ids, _ = self.robot.find_bodies(
            name_keys=["left_elbow_yaw_link", "right_elbow_yaw_link"], preserve_order=True
        )
        self.left_leg_ids, _ = self.robot.find_joints(
            name_keys=[
                "left_hip_pitch_joint",
                "left_hip_roll_joint",
                "left_hip_yaw_joint",
                "left_knee_pitch_joint",
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint",
            ],
            preserve_order=True,
        )
        self.left_leg_without_feet_ids, _ = self.robot.find_joints(
            name_keys=[
                "left_hip_pitch_joint",
                "left_hip_roll_joint",
                "left_hip_yaw_joint",
                "left_knee_pitch_joint",
            ],
            preserve_order=True,
        )
        self.right_leg_ids, _ = self.robot.find_joints(
            name_keys=[
                "right_hip_pitch_joint",
                "right_hip_roll_joint",
                "right_hip_yaw_joint",
                "right_knee_pitch_joint",
                "right_ankle_pitch_joint",
                "right_ankle_roll_joint",
            ],
            preserve_order=True,
        )
        self.right_leg_without_feet_ids, _ = self.robot.find_joints(
            name_keys=[
                "right_hip_pitch_joint",
                "right_hip_roll_joint",
                "right_hip_yaw_joint",
                "right_knee_pitch_joint",
            ],
            preserve_order=True,
        )
        self.waist_ids, _ = self.robot.find_joints(
            name_keys=["waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint"], preserve_order=True
        )
        self.head_ids, _ = self.robot.find_joints(
            name_keys=["aa_head_yaw_joint", "head_pitch_joint"], preserve_order=True
        )
        self.left_arm_ids, _ = self.robot.find_joints(
            name_keys=[
                "left_shoulder_pitch_joint",
                "left_shoulder_roll_joint",
                "left_elbow_pitch_joint",
                "left_elbow_yaw_joint",
            ],
            preserve_order=True,
        )
        self.right_arm_ids, _ = self.robot.find_joints(
            name_keys=[
                "right_shoulder_pitch_joint",
                "right_shoulder_roll_joint",
                "right_elbow_pitch_joint",
                "right_elbow_yaw_joint",
            ],
            preserve_order=True,
        )
        self.ankle_joint_ids, _ = self.robot.find_joints(
            name_keys=[
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint",
                "right_ankle_pitch_joint",
                "right_ankle_roll_joint",
            ],
            preserve_order=True,
        )
        self.joint_names = self.robot.data.joint_names
        print(f"Joint names: {self.joint_names}")
        passive_joint_names = [
            "left_wrist_pitch_joint",
            "left_wrist_yaw_joint",
            "left_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
            "right_wrist_roll_joint",
        ]
        if not self.control_head_joints:
            passive_joint_names = ["aa_head_yaw_joint", "head_pitch_joint"] + passive_joint_names
        self.passive_joint_ids, _ = self.robot.find_joints(name_keys=passive_joint_names, preserve_order=True)
        self.amp_control_joint_ids = (
            self.left_arm_ids + self.right_arm_ids + self.waist_ids + self.left_leg_ids + self.right_leg_ids
        )
        self.urdf_control_joint_ids = (
            self.head_ids + self.amp_control_joint_ids if self.control_head_joints else self.amp_control_joint_ids
        )
        if len(self.urdf_control_joint_ids) != self.num_actions:
            raise RuntimeError(
                f"Expected {self.num_actions} URDF-order controlled joints for T2, got "
                f"{len(self.urdf_control_joint_ids)}"
            )
        if len(self.amp_control_joint_ids) != 23:
            raise RuntimeError(f"Expected 23 AMP controlled joints for T2, got {len(self.amp_control_joint_ids)}")
        self.control_joint_ids = self.urdf_control_joint_ids
        self.control_joint_names = [self.joint_names[i] for i in self.control_joint_ids]
        self.obs_scales = self.cfg.normalization.obs_scales
        self.add_noise = self.cfg.noise.add_noise

        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.sim_step_counter = 0
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.left_arm_local_vec = torch.tensor([0.0, 0.26, 0.0], device=self.device).repeat((self.num_envs, 1))
        self.right_arm_local_vec = torch.tensor([0.0, -0.26, 0.0], device=self.device).repeat((self.num_envs, 1))

        self.filtered_lin_vel = torch.zeros(
            self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.filtered_ang_vel = torch.zeros(
            self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.walk_flag = torch.zeros(self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False)
        self.feet_contact_time = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

        self.action = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.dof_targets = torch.zeros(
            self.num_envs, self.num_dofs, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_dof_targets = torch.zeros(
            self.num_envs, self.num_dofs, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_force_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_speed_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.init_obs_buffer()
        self.use_multi_critic = self.cfg.use_multi_critic

    def _add_noise_to_ball_obs(self, ball_local_pos, camera_to_ball_height):
        angle_noise = torch.empty(len(ball_local_pos), 2, device=self.device).uniform_(
            -self.ball_angle_noise_scale, self.ball_angle_noise_scale
        )
        ball_dist = ball_local_pos.norm(p=2, dim=-1)
        ball_yaw = torch.atan2(ball_local_pos[:, 1], ball_local_pos[:, 0])
        ball_pitch = torch.atan(ball_dist / camera_to_ball_height)
        ball_yaw += angle_noise[:, 0] / torch.sin(ball_pitch).clamp(min=0.1)
        ball_pitch += angle_noise[:, 1]
        ball_pitch.clamp_(min=0.0, max=torch.pi / 2 - 0.1).unsqueeze_(-1)
        return torch.stack([torch.cos(ball_yaw), torch.sin(ball_yaw)], dim=-1) * (
            camera_to_ball_height.unsqueeze(-1) * torch.tan(ball_pitch)
        )

    def compute_current_observations(self):
        robot = self.robot
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        ang_vel = robot.data.root_ang_vel_b
        projected_gravity = robot.data.projected_gravity_b
        command = self.command_generator.command
        joint_pos = (
            robot.data.joint_pos[:, self.control_joint_ids] - robot.data.default_joint_pos[:, self.control_joint_ids]
        )
        joint_vel = (
            robot.data.joint_vel[:, self.control_joint_ids] - robot.data.default_joint_vel[:, self.control_joint_ids]
        )
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]
        root_lin_vel = robot.data.root_lin_vel_b
        feet_contact = torch.max(torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1), dim=1)[0] > 0.5

        self.last_ball_dist = self.ball_dist
        self.ball_dist = torch.norm(robot.data.root_pos_w[:, :2] - self.ball.data.root_pos_w[:, :2], dim=-1)
        relative_ball_pos = quat_apply_yaw(
            quat_conjugate(robot.data.root_quat_w), self.ball.data.root_pos_w - robot.data.root_pos_w
        )
        relative_ball_vel = quat_apply_yaw(quat_conjugate(robot.data.root_quat_w), self.ball.data.root_lin_vel_w)

        head_state = robot.data.body_state_w[:, self.head_body_ids[0], :]
        self.camera_pos_w = head_state[:, 0:3] + quat_apply(head_state[:, 3:7], self.camera_local_vec[:, 0:3])
        self.camera_quat_w = quat_mul(head_state[:, 3:7], self.camera_local_vec[:, 3:7])
        self.ball_to_camera = quat_apply(
            quat_conjugate(self.camera_quat_w), self.ball.data.root_pos_w - self.camera_pos_w
        )
        camera_to_ball_height = (self.camera_pos_w[:, 2] - self.ball.data.root_pos_w[:, 2]).clamp(min=0.1)
        camera_horizontal_bearing = torch.atan2(self.ball_to_camera[:, 0], self.ball_to_camera[:, 2])
        camera_vertical_bearing = torch.atan2(self.ball_to_camera[:, 1], self.ball_to_camera[:, 2])
        ball_in_camera_fov = (
            (self.ball_to_camera[:, 2] > 0.0)
            & (torch.abs(camera_horizontal_bearing) < 0.5 * self.camera_hfov)
            & (torch.abs(camera_vertical_bearing) < 0.5 * self.camera_vfov)
        )
        ball_body_occluded = relative_ball_pos[:, 0] < self.camera_body_occlusion_x
        self.ball_in_view = (ball_in_camera_fov & ~ball_body_occluded).float()
        occluded_fov_prob = (
            ball_in_camera_fov.float() * ball_body_occluded.float() * self.camera_body_occlusion_detect_prob
        )
        detection_prob = (
            self.ball_in_view
            * (0.9 - 0.225 * (torch.norm(relative_ball_pos[:, 0:2], dim=-1) - 7).clip(min=0.0, max=1.0))
            + occluded_fov_prob
        )
        detection_flag = (torch.rand(self.num_envs, dtype=torch.float, device=self.device) < detection_prob).float()
        self._vision_phase += self.vision_fps * self.step_dt
        vision_update_mask = self._vision_phase >= 1.0
        self._vision_phase[vision_update_mask] -= 1.0
        ball_obs = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device)
        noisy_ball_pos = self._add_noise_to_ball_obs(
            relative_ball_pos[vision_update_mask, 0:2], camera_to_ball_height[vision_update_mask]
        )
        ball_obs[vision_update_mask, 0:2] = detection_flag[vision_update_mask].unsqueeze(-1) * noisy_ball_pos
        ball_obs[vision_update_mask, 2] = detection_flag[vision_update_mask]
        ball_obs[~vision_update_mask, :] = self.ball_buffer._circular_buffer.buffer[~vision_update_mask, -1, :]
        delayed_ball_obs = self.ball_buffer.compute(ball_obs)

        self.perception_logger.record(
            {
                "episode_id": self.perception_episode_id,
                "step": self.perception_step,
                "ball_camera_position": self.ball_to_camera,
                "ball_relative_position": relative_ball_pos,
                "ball_distance": self.ball_dist,
                "ball_bearing": torch.atan2(relative_ball_pos[:, 1], relative_ball_pos[:, 0]),
                "camera_hfov_margin": 0.5 * self.camera_hfov - torch.abs(camera_horizontal_bearing),
                "camera_vfov_margin": 0.5 * self.camera_vfov - torch.abs(camera_vertical_bearing),
                "head_yaw": robot.data.joint_pos[:, self.head_ids[0]],
                "head_pitch": robot.data.joint_pos[:, self.head_ids[1]],
                "head_yaw_velocity": robot.data.joint_vel[:, self.head_ids[0]],
                "head_pitch_velocity": robot.data.joint_vel[:, self.head_ids[1]],
                "robot_linear_velocity": root_lin_vel,
                "robot_angular_velocity": ang_vel,
                "ball_delay_steps": self.ball_buffer.time_lags,
                "ball_delay_ms": self.ball_buffer.time_lags.float() * (self.step_dt * 1000.0),
                "in_fov": ball_in_camera_fov,
                "body_occluded": ball_body_occluded,
                "detection_flag": detection_flag,
                "observed_ball_x": delayed_ball_obs[:, 0],
                "observed_ball_y": delayed_ball_obs[:, 1],
            }
        )
        self.perception_step += 1

        yaw = euler_xyz_from_quat(robot.data.root_quat_w)[2]
        command_speed = self.motion_command.kicking_speed_command.unsqueeze(-1)
        command_cos = command_speed * torch.cos(command - yaw).unsqueeze(-1) * self.obs_scales.commands
        command_sin = command_speed * torch.sin(command - yaw).unsqueeze(-1) * self.obs_scales.commands

        current_actor_obs = torch.cat(
            [
                ang_vel * self.obs_scales.ang_vel,
                projected_gravity * self.obs_scales.projected_gravity,
                delayed_ball_obs,
                command_cos,
                command_sin,
                self.motion_command.preferred_foot_one_hot,
                joint_pos * self.obs_scales.joint_pos,
                joint_vel * self.obs_scales.joint_vel,
                action * self.obs_scales.actions,
            ],
            dim=-1,
        )
        current_critic_obs = torch.cat(
            [
                root_lin_vel * self.obs_scales.lin_vel,
                ang_vel * self.obs_scales.ang_vel,
                projected_gravity * self.obs_scales.projected_gravity,
                relative_ball_pos[:, 0:2],
                detection_flag.unsqueeze(-1),
                command_cos,
                command_sin,
                self.motion_command.preferred_foot_one_hot,
                joint_pos * self.obs_scales.joint_pos,
                joint_vel * self.obs_scales.joint_vel,
                action * self.obs_scales.actions,
                feet_contact,
                relative_ball_vel[:, 0:2],
                (self.kick_count_buf.float() / 3.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        current_ball_obs = torch.cat([delayed_ball_obs], dim=-1)
        return current_actor_obs, current_critic_obs, current_ball_obs

    def compute_observations(self):
        current_actor_obs, current_critic_obs, current_ball_obs = self.compute_current_observations()
        if self.add_noise:
            current_actor_obs += (2 * torch.rand_like(current_actor_obs) - 1) * self.noise_scale_vec

        self.actor_obs_buffer.append(current_actor_obs)
        self.critic_obs_buffer.append(current_critic_obs)
        self.rma_obs_buffer.append(current_ball_obs)

        actor_obs = self.actor_obs_buffer.buffer.reshape(self.num_envs, -1)
        critic_obs = self.critic_obs_buffer.buffer.reshape(self.num_envs, -1)
        rma_obs = self.rma_obs_buffer.buffer.reshape(self.num_envs, -1)
        if self.cfg.scene.height_scanner.enable_height_scan:
            height_scan = (
                self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                - self.height_scanner.data.ray_hits_w[..., 2]
                - self.cfg.normalization.height_scan_offset
            ) * self.obs_scales.height_scan
            critic_obs = torch.cat([critic_obs, height_scan], dim=-1)
            if self.add_noise:
                height_scan += (2 * torch.rand_like(height_scan) - 1) * self.height_scan_noise_vec
            actor_obs = torch.cat([actor_obs, height_scan], dim=-1)

        if self.cfg.scene.depth_camera.enable_depth_camera:
            depth_image = self.depth_camera.data.output["distance_to_image_plane"]
            flattened_depth = depth_image.view(self.num_envs, -1)
            actor_obs = torch.cat([actor_obs, flattened_depth], dim=-1)
            critic_obs = torch.cat([critic_obs, flattened_depth], dim=-1)

        actor_obs = torch.clip(actor_obs, -self.clip_obs, self.clip_obs)
        critic_obs = torch.clip(critic_obs, -self.clip_obs, self.clip_obs)
        rma_obs = torch.clip(rma_obs, -self.clip_obs, self.clip_obs)
        return actor_obs, critic_obs, rma_obs

    def init_obs_buffer(self):
        if self.add_noise:
            actor_obs, _, _ = self.compute_current_observations()
            noise_vec = torch.zeros_like(actor_obs[0])
            noise_scales = self.cfg.noise.noise_scales
            noise_vec[0:3] = noise_scales.ang_vel * self.obs_scales.ang_vel
            noise_vec[3:6] = noise_scales.projected_gravity * self.obs_scales.projected_gravity
            noise_vec[6:13] = 0.0
            noise_vec[13 : 13 + self.num_actions] = noise_scales.joint_pos * self.obs_scales.joint_pos
            noise_vec[13 + self.num_actions : 13 + self.num_actions * 2] = (
                noise_scales.joint_vel * self.obs_scales.joint_vel
            )
            noise_vec[13 + self.num_actions * 2 : 13 + self.num_actions * 3] = 0.0
            self.noise_scale_vec = noise_vec

            if self.cfg.scene.height_scanner.enable_height_scan:
                height_scan = (
                    self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                    - self.height_scanner.data.ray_hits_w[..., 2]
                    - self.cfg.normalization.height_scan_offset
                )
                height_scan_noise_vec = torch.zeros_like(height_scan[0])
                height_scan_noise_vec[:] = noise_scales.height_scan * self.obs_scales.height_scan
                self.height_scan_noise_vec = height_scan_noise_vec

        self.actor_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.actor_obs_history_length, batch_size=self.num_envs, device=self.device
        )
        self.critic_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.critic_obs_history_length, batch_size=self.num_envs, device=self.device
        )
        self.rma_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.rma_obs_history_length, batch_size=self.num_envs, device=self.device
        )

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return

        self.perception_episode_count[env_ids] += 1
        self.perception_episode_id[env_ids] = (
            self.perception_episode_count[env_ids] * self.num_envs + env_ids
        )
        self.perception_step[env_ids] = 0

        self.avg_feet_force_per_step[env_ids] = 0.0
        self.avg_feet_speed_per_step[env_ids] = 0.0
        self.filtered_lin_vel[env_ids] = 0.0
        self.filtered_ang_vel[env_ids] = 0.0
        self.delay_substeps[env_ids] = torch.randint(0, self.cfg.sim.decimation, (len(env_ids),), device=self.device)

        self.extras["log"] = dict()
        if self.cfg.scene.terrain_generator is not None:
            if self.cfg.scene.terrain_generator.curriculum:
                terrain_levels = self.update_terrain_levels(env_ids)
                self.extras["log"].update(terrain_levels)

        self.scene.reset(env_ids)
        if "reset" in self.event_manager.available_modes:
            self.event_manager.apply(
                mode="reset",
                env_ids=env_ids,
                dt=self.step_dt,
                global_env_step_count=self.sim_step_counter // self.cfg.sim.decimation,
            )
        frames = self.amp_loader.get_full_frame_batch(len(env_ids))
        num_rsi = int(0.8 * len(env_ids))
        shuffled_env_ids = env_ids[torch.randperm(len(env_ids), device=env_ids.device)]
        rsi_env_ids = shuffled_env_ids[:num_rsi]
        self._reset_dofs_amp(rsi_env_ids, frames[:num_rsi])
        self._reset_root_states_amp(rsi_env_ids, frames[:num_rsi])
        self._reset_passive_joints(env_ids)
        self._randomize_reset_joint_states(env_ids)
        self._randomize_reset_root_velocities(env_ids)

        reward_extras = self.task_reward_manager.reset(env_ids)
        self.extras["log"].update(reward_extras)
        reward_extras = self.basic_reward_manager.reset(env_ids)
        self.extras["log"].update(reward_extras)
        self.extras["time_outs"] = self.time_out_buf

        self.command_generator.reset(env_ids)
        self.actor_obs_buffer.reset(env_ids)
        self.critic_obs_buffer.reset(env_ids)
        self.action_buffer.reset(env_ids)
        self.rma_obs_buffer.reset(env_ids)
        self.last_dof_targets[env_ids] = self.robot.data.default_joint_pos[env_ids]
        self.episode_length_buf[env_ids] = 0
        self.feet_contact_time[env_ids] = 0.0

        self.scene.write_data_to_sim()
        self.sim.forward()

        self.reset_ball(env_ids)
        self.kick_count_buf[env_ids] = 0
        self.ball_friction_forces[env_ids] = sample_uniform(0.1, 0.3, len(env_ids), self.device)

    def reset_ball(self, env_ids):
        if len(env_ids) == 0:
            return
        num_resets = len(env_ids)
        ball_pos = self.ball.data.root_pos_w
        ball_orn = self.ball.data.root_quat_w
        ball_lin_vel = self.ball.data.root_lin_vel_w
        ball_ang_vel = self.ball.data.root_ang_vel_w
        ball_pos[env_ids] = self._place_ball_around_robot(env_ids, (0.5, 4.0))
        ball_orn[env_ids] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        ball_lin_vel[env_ids] = 0.0
        ball_lin_vel[env_ids, :2] = torch.empty(num_resets, 2, device=self.device).uniform_(-1.0, 1.0)
        ball_ang_vel[env_ids] = 0.0
        self.ball.write_root_pose_to_sim(torch.cat([ball_pos[env_ids], ball_orn[env_ids]], dim=-1), env_ids=env_ids)
        self.ball.write_root_velocity_to_sim(
            torch.cat([ball_lin_vel[env_ids], ball_ang_vel[env_ids]], dim=-1), env_ids=env_ids
        )
        self.ball_buffer.reset(env_ids)
        if self.cfg.domain_rand.ball_delay.enable:
            self.ball_buffer.set_time_lag(self._sample_ball_delay_steps(num_resets), env_ids)
        self.ball_contact_buffer.reset(env_ids)
        self._vision_phase[env_ids] = torch.rand(num_resets, dtype=torch.float, device=self.device)
        self.rma_obs_buffer.reset(env_ids)
        current_ball_dist = torch.norm(self.robot.data.root_pos_w[env_ids, :2] - ball_pos[env_ids, :2], dim=-1)
        self.last_ball_dist[env_ids] = current_ball_dist
        self.ball_dist[env_ids] = current_ball_dist
        self.ball_too_far_buf[env_ids] = False
        if hasattr(self, "motion_command"):
            self.motion_command.reset_ball_task(env_ids)

    def _place_ball_around_robot(self, env_ids, distance_range):
        num_envs = len(env_ids)
        angle = torch.empty(num_envs, device=self.device).uniform_(-torch.pi, torch.pi)
        dist = torch.empty(num_envs, device=self.device).uniform_(*distance_range)
        ball_pos = self.robot.data.root_pos_w[env_ids].clone()
        ball_pos[:, 0] += torch.cos(angle) * dist
        ball_pos[:, 1] += torch.sin(angle) * dist
        ball_pos[:, 2] = self.scene.env_origins[env_ids, 2] + 0.1
        return ball_pos

    def _sample_ball_delay_steps(self, num_envs):
        params = self.cfg.domain_rand.ball_delay.params
        mean_steps = params.get("mean_delay_ms", 100.0) / 1000.0 / self.step_dt
        std_steps = params.get("std_delay_ms", 20.0) / 1000.0 / self.step_dt
        delays = torch.normal(mean_steps, std_steps, size=(num_envs,), device=self.device)
        return torch.clamp(delays.round(), 0, 19).to(dtype=torch.int)

    def randomize_ball_before_touch(self):
        params = self.cfg.domain_rand.pre_touch_ball_relocation
        if params.prob <= 0.0:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        pre_touch_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        if hasattr(self, "motion_command") and self.motion_command is not None:
            pre_touch_mask &= self.motion_command.touch_event_time == -1
        pre_touch_mask &= self.episode_length_buf >= params.min_steps
        relocate_mask = pre_touch_mask & (torch.rand(self.num_envs, device=self.device) < params.prob)
        env_ids = torch.nonzero(relocate_mask, as_tuple=False).flatten()
        if len(env_ids) == 0:
            return env_ids

        ball_pos = self.ball.data.root_pos_w
        ball_orn = self.ball.data.root_quat_w
        ball_lin_vel = self.ball.data.root_lin_vel_w
        ball_ang_vel = self.ball.data.root_ang_vel_w

        ball_pos[env_ids] = self._place_ball_around_robot(env_ids, params.distance_range)
        ball_orn[env_ids] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        ball_lin_vel[env_ids] = 0.0
        ball_lin_vel[env_ids, :2] = torch.empty(len(env_ids), 2, device=self.device).uniform_(
            *params.reset_velocity_range
        )
        ball_ang_vel[env_ids] = 0.0

        self.ball.write_root_pose_to_sim(torch.cat([ball_pos[env_ids], ball_orn[env_ids]], dim=-1), env_ids=env_ids)
        self.ball.write_root_velocity_to_sim(
            torch.cat([ball_lin_vel[env_ids], ball_ang_vel[env_ids]], dim=-1), env_ids=env_ids
        )
        self.ball_contact_buffer.reset(env_ids)
        current_ball_dist = torch.norm(self.robot.data.root_pos_w[env_ids, :2] - ball_pos[env_ids, :2], dim=-1)
        self.last_ball_dist[env_ids] = current_ball_dist
        self.ball_dist[env_ids] = current_ball_dist
        self.ball_too_far_buf[env_ids] = False
        if hasattr(self, "motion_command") and self.motion_command is not None:
            self.motion_command.clear_ball_reset(env_ids)
        return env_ids

    def step(self, actions: torch.Tensor):
        delayed_actions = self.action_buffer.compute(actions)
        self.action = torch.clip(delayed_actions, -self.clip_actions, self.clip_actions).to(self.device)

        self.dof_targets[:] = self.robot.data.default_joint_pos
        self.dof_targets[:, self.control_joint_ids] = (
            self.action * self.action_scale + self.robot.data.default_joint_pos[:, self.control_joint_ids]
        )

        self.avg_feet_force_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_speed_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        for i in range(self.cfg.sim.decimation):
            self.sim_step_counter += 1
            self.last_dof_targets = self.dof_targets
            self.robot.set_joint_position_target(self.last_dof_targets)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt)

            self.avg_feet_force_per_step += torch.norm(
                self.contact_sensor.data.net_forces_w[:, self.feet_cfg.body_ids, :3], dim=-1
            )
            self.avg_feet_speed_per_step += torch.norm(self.robot.data.body_lin_vel_w[:, self.feet_body_ids, :], dim=-1)

        self.avg_feet_force_per_step /= self.cfg.sim.decimation
        self.avg_feet_speed_per_step /= self.cfg.sim.decimation
        self.filtered_lin_vel = 0.9 * self.filtered_lin_vel + 0.1 * self.robot.data.root_lin_vel_b
        self.filtered_ang_vel = 0.9 * self.filtered_ang_vel + 0.1 * self.robot.data.root_ang_vel_w
        self._update_feet_contact_time()

        if not self.headless:
            self.sim.render()

        self.episode_length_buf += 1

        self.motion_command.compute(self.step_dt)
        self.kick_count_buf += self.motion_command.touch_event.long()
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        forces = torch.zeros(self.num_envs, 1, 3, device=self.device)
        forces[:, 0, 0:2] = (
            -self.ball_friction_forces.unsqueeze(-1)
            * self.ball.data.root_lin_vel_b[:, 0:2]
            / torch.norm(self.ball.data.root_lin_vel_b[:, 0:2], dim=-1, keepdim=True).clip(min=0.01)
        )
        self.ball.set_external_force_and_torque(forces, torch.zeros(self.num_envs, 1, 3, device=self.device))
        is_contact = (
            torch.max(torch.norm(self.ball_contact_sensor.data.force_matrix_w_history[:, :, 0, :, :], dim=-1), dim=1)[0]
            > 1.0
        )
        self.ball_contact_buffer.append(is_contact)
        pre_touch_ball_relocate_env_ids = self.randomize_ball_before_touch()

        self.reset_buf, self.time_out_buf, reset_extras = self.check_reset()
        self.extras["log"].update(reset_extras)
        self.extras["log"]["Train/pre_touch_ball_relocation_frac"] = (
            torch.tensor(float(len(pre_touch_ball_relocate_env_ids)), device=self.device) / self.num_envs
        )
        ball_reset_buf = self.check_ball_reset()
        basic_reward_buf = self.basic_reward_manager.compute(self.step_dt)
        task_reward_buf = self.task_reward_manager.compute(self.step_dt)
        self.reset_env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.extras["terminal_amp_states"] = self.get_amp_obs_for_expert_trans()[self.reset_env_ids]
        self.reset(self.reset_env_ids)
        ball_reset_env_ids = ball_reset_buf.nonzero(as_tuple=False).flatten()
        if len(self.reset_env_ids) > 0 and len(ball_reset_env_ids) > 0:
            keep_mask = ~torch.isin(ball_reset_env_ids, self.reset_env_ids)
            ball_reset_env_ids = ball_reset_env_ids[keep_mask]
        self.reset_ball(ball_reset_env_ids)

        if self.use_multi_critic:
            reward_buf = torch.stack([basic_reward_buf, task_reward_buf], dim=-1)
            reset_buf = torch.stack([self.reset_buf, self.reset_buf | ball_reset_buf], dim=-1)
        else:
            reward_buf = basic_reward_buf + task_reward_buf
            reset_buf = self.reset_buf

        actor_obs, critic_obs, rma_obs = self.compute_observations()
        self.extras["observations"] = {"critic": critic_obs, "rma_obs": rma_obs}

        return actor_obs, reward_buf, reset_buf, self.extras

    def check_reset(self):
        net_contact_forces = self.contact_sensor.data.net_forces_w_history
        reset_buf = torch.any(
            torch.max(
                torch.norm(net_contact_forces[:, :, self.termination_contact_cfg.body_ids], dim=-1),
                dim=1,
            )[0]
            > 1.0,
            dim=1,
        )
        root_height = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        reset_buf |= root_height < self.cfg.robot.terminate_height
        reset_buf |= self.feet_contact_time > 0.5
        reset_kick_count = (self.kick_count_buf >= 3) & self.motion_command.reset_ball
        reset_buf |= reset_kick_count
        reset_wrong_kick_foot = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if getattr(self.cfg, "terminate_on_wrong_kick_foot", False):
            reset_wrong_kick_foot = self.motion_command.touch_event & (
                self.motion_command.touch_foot_ids.long() != self.motion_command.preferred_foot_ids.long()
            )
            reset_buf |= reset_wrong_kick_foot
        time_out_buf = (self.episode_length_buf >= self.max_episode_length) | reset_kick_count

        extras = {}
        reset_bad_torso_height = root_height < self.cfg.robot.terminate_height
        reset_foot_contact_time = self.feet_contact_time > 0.5
        reset_time_out = time_out_buf
        reset = reset_bad_torso_height | reset_foot_contact_time | reset_time_out | reset_wrong_kick_foot
        num_resets = reset.sum()
        if num_resets > 0:
            extras["ResetFrac/bad_torso_height"] = reset_bad_torso_height.sum().float() / num_resets.float()
            extras["ResetFrac/foot_contact_time"] = reset_foot_contact_time.sum().float() / num_resets.float()
            extras["ResetFrac/time_out"] = reset_time_out.sum().float() / num_resets.float()
            extras["ResetFrac/wrong_kick_foot"] = reset_wrong_kick_foot.sum().float() / num_resets.float()
        else:
            extras["ResetFrac/bad_torso_height"] = torch.tensor(0.0, device=reset.device)
            extras["ResetFrac/foot_contact_time"] = torch.tensor(0.0, device=reset.device)
            extras["ResetFrac/time_out"] = torch.tensor(0.0, device=reset.device)
            extras["ResetFrac/wrong_kick_foot"] = torch.tensor(0.0, device=reset.device)

        reset_buf |= time_out_buf
        return reset_buf, time_out_buf, extras

    def _update_feet_contact_time(self):
        net_contact_forces = self.contact_sensor.data.net_forces_w_history
        feet_contact = torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1) > 1.0
        both_feet_contact = torch.all(torch.max(feet_contact, dim=1)[0], dim=1)
        self.feet_contact_time[both_feet_contact] += self.step_dt
        self.feet_contact_time[~both_feet_contact] = 0.0

    def check_ball_reset(self):
        self.ball_too_far_buf = (
            torch.norm(
                quat_apply_yaw(
                    quat_conjugate(self.robot.data.root_quat_w),
                    self.ball.data.root_pos_w - self.robot.data.root_pos_w,
                )[:, 0:2],
                dim=-1,
            )
            > self.cfg.robot.terminate_distance
        )
        return self.ball_too_far_buf | self.motion_command.reset_ball

    def update_terrain_levels(self, env_ids):
        return {}

    def get_observations(self):
        actor_obs, critic_obs, rma_obs = self.compute_observations()
        self.extras["observations"] = {"critic": critic_obs, "rma_obs": rma_obs}
        return actor_obs, self.extras

    @staticmethod
    def seed(seed: int = -1) -> int:
        try:
            import omni.replicator.core as rep  # type: ignore

            rep.set_global_seed(seed)
        except ModuleNotFoundError:
            pass
        return torch_utils.set_seed(seed)
