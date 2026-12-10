# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
"""
T2 环境
"""

import isaaclab.sim as sim_utils
import isaacsim.core.utils.torch as torch_utils  # type: ignore
import numpy as np
import torch
from isaaclab.assets.articulation import Articulation
from legged_lab.mdp.velocity_command import MultiUniformVelocityCommand
from legged_lab.mdp.commands_cfg import MultiUniformVelocityCommandCfg
from isaaclab.managers import EventManager, RewardManager
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.sensors.camera import TiledCamera
from isaaclab.sim import PhysxCfg, SimulationContext
from isaaclab.utils.buffers import CircularBuffer, DelayBuffer
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_conjugate, wrap_to_pi

from legged_lab.envs.booster.t2_walk_cfg import T2WalkFlatEnvCfg
from legged_lab.utils.env_utils.scene import SceneCfg
from rsl_rl.env import VecEnv
from rsl_rl.utils import AMPLoader


class T2Env(VecEnv):
    def __init__(self, cfg: T2WalkFlatEnvCfg, headless):
        self.cfg: T2WalkFlatEnvCfg

        self.cfg = cfg
        self.headless = headless
        self.device = self.cfg.device
        self.physics_dt = self.cfg.sim.dt # 物理时间步长
        self.step_dt = self.cfg.sim.decimation * self.cfg.sim.dt # 环境步长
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

        scene_cfg = SceneCfg(config=cfg.scene, physics_dt=self.physics_dt, step_dt=self.step_dt)
        self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()

        self.robot: Articulation = self.scene["robot"]
        self.contact_sensor: ContactSensor = self.scene.sensors["contact_sensor"]

        if self.cfg.scene.height_scanner.enable_height_scan:
            self.height_scanner: RayCaster = self.scene.sensors["height_scanner"]

        # Instantiate LiDAR and Depth Camera Sensors if enabled
        if self.cfg.scene.lidar.enable_lidar:
            self.lidar: RayCaster = self.scene.sensors["lidar"]
        if self.cfg.scene.depth_camera.enable_depth_camera:
            self.depth_camera: TiledCamera = self.scene.sensors["depth_camera"]

        command_cfg = MultiUniformVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=self.cfg.commands.resampling_time_range,
            debug_vis=self.cfg.commands.debug_vis,
            num_cases=self.cfg.commands.num_cases,
            case_ratios=self.cfg.commands.case_ratios,
            case_ranges=self.cfg.commands.case_ranges,
        )
        self.command_generator = MultiUniformVelocityCommand(cfg=command_cfg, env=self)
        self.reward_manager = RewardManager(self.cfg.reward, self)

        self.init_buffers()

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
        self.extras = {}

        self.max_episode_length_s = self.cfg.scene.max_episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.step_dt)
        self.num_dofs = self.robot.data.default_joint_pos.shape[1] # 自由度数量
        self.num_actions = 23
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
        self.passive_joint_ids, _ = self.robot.find_joints(
            name_keys=[
                "aa_head_yaw_joint",
                "head_pitch_joint",
                "left_wrist_pitch_joint",
                "left_wrist_yaw_joint",
                "left_wrist_roll_joint",
                "right_wrist_pitch_joint",
                "right_wrist_yaw_joint",
                "right_wrist_roll_joint",
            ],
            preserve_order=True,
        )
        self.urdf_control_joint_ids = (
            self.left_arm_ids + self.right_arm_ids + self.waist_ids + self.left_leg_ids + self.right_leg_ids
        )
        if len(self.urdf_control_joint_ids) != self.num_actions:
            raise RuntimeError(f"Expected 23 URDF-order controlled joints for T2, got {len(self.urdf_control_joint_ids)}")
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
        self.walk_flag = torch.zeros(
            self.num_envs, 1, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.root_yaw = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.yaw_target = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_cmd = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        self.feet_contact_time = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )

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

    def compute_current_observations(self):
        robot = self.robot
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        ang_vel = robot.data.root_ang_vel_b
        projected_gravity = robot.data.projected_gravity_b
        command = self.command_generator.command
        joint_pos = robot.data.joint_pos[:, self.control_joint_ids] - robot.data.default_joint_pos[:, self.control_joint_ids]
        joint_vel = robot.data.joint_vel[:, self.control_joint_ids] - robot.data.default_joint_vel[:, self.control_joint_ids]
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]
        root_lin_vel = robot.data.root_lin_vel_b
        command_mag = torch.norm(command, dim=1, keepdim=True)
        self.walk_flag = (command_mag >= 0.1).float() * 10.0
        root_yaw_error = wrap_to_pi(self.yaw_target - self.root_yaw).unsqueeze(-1).clip(
            -self.cfg.robot.terminate_yaw_error, self.cfg.robot.terminate_yaw_error
        )
        feet_contact = torch.max(torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1), dim=1)[0] > 0.5

        current_actor_obs = torch.cat(
            [
                ang_vel * self.obs_scales.ang_vel,  # 3
                projected_gravity * self.obs_scales.projected_gravity,  # 3
                command * self.obs_scales.commands,  # 3
                joint_pos * self.obs_scales.joint_pos,  # 23
                joint_vel * self.obs_scales.joint_vel,  # 23
                action * self.obs_scales.actions,  # 23
                root_yaw_error * self.obs_scales.yaw_error,  # 1
                self.walk_flag,  # 1, 0 means stand-still regime, 10 means move-required regime
            ],
            dim=-1,
        )
        current_critic_obs = torch.cat(
            [root_lin_vel * self.obs_scales.lin_vel, current_actor_obs, feet_contact], dim=-1
        )

        return current_actor_obs, current_critic_obs

    def compute_observations(self):
        current_actor_obs, current_critic_obs = self.compute_current_observations()
        if self.add_noise:
            current_actor_obs += (2 * torch.rand_like(current_actor_obs) - 1) * self.noise_scale_vec

        self.actor_obs_buffer.append(current_actor_obs)
        self.critic_obs_buffer.append(current_critic_obs)

        actor_obs = self.actor_obs_buffer.buffer.reshape(self.num_envs, -1)
        critic_obs = self.critic_obs_buffer.buffer.reshape(self.num_envs, -1)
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

            # (num_envs, height, width, 1) --> (num_envs, height * width)
            flattened_depth = depth_image.view(self.num_envs, -1)

            # Append the flattened depth data to the end of the actor and critic observation vectors.
            actor_obs = torch.cat([actor_obs, flattened_depth], dim=-1)
            critic_obs = torch.cat([critic_obs, flattened_depth], dim=-1)

        actor_obs = torch.clip(actor_obs, -self.clip_obs, self.clip_obs)
        critic_obs = torch.clip(critic_obs, -self.clip_obs, self.clip_obs)

        return actor_obs, critic_obs

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return

        # Reset buffer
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
        # select 80% of the envs to start from reference motions else start from default pose
        num_rsi = int(0.8 * len(env_ids))
        if num_rsi > 0:
            rsi_env_ids = env_ids[torch.randperm(len(env_ids))[:num_rsi]]
        else:
            rsi_env_ids = torch.tensor([], dtype=torch.long, device=self.device)
        self._reset_dofs_amp(rsi_env_ids, frames[:num_rsi])
        self._reset_root_states_amp(rsi_env_ids, frames[:num_rsi])
        self._reset_passive_joints(env_ids)
        self._randomize_reset_joint_states(env_ids)
        self._randomize_reset_root_velocities(env_ids)

        reward_extras = self.reward_manager.reset(env_ids)
        self.extras["log"].update(reward_extras)
        self.extras["time_outs"] = self.time_out_buf

        self.command_generator.reset(env_ids)
        _, _, self.root_yaw[env_ids] = euler_xyz_from_quat(self.robot.data.root_quat_w[env_ids])
        self.yaw_target[env_ids] = self.root_yaw[env_ids]
        self.last_cmd[env_ids] = self.command_generator.command[env_ids]
        self.actor_obs_buffer.reset(env_ids)
        self.critic_obs_buffer.reset(env_ids)
        self.action_buffer.reset(env_ids)
        self.last_dof_targets[env_ids] = self.robot.data.default_joint_pos[env_ids]
        self.episode_length_buf[env_ids] = 0
        self.feet_contact_time[env_ids] = 0.0

        self.scene.write_data_to_sim()
        self.sim.forward()

    def _reset_dofs_amp(self, env_ids, frames):
        if len(env_ids) == 0:
            return
        joint_pos = self.robot.data.joint_pos
        joint_vel = self.robot.data.joint_vel
        joint_pos[env_ids[:, None], self.urdf_control_joint_ids] = AMPLoader.get_joint_pose_batch(frames)
        joint_vel[env_ids[:, None], self.urdf_control_joint_ids] = AMPLoader.get_joint_vel_batch(frames)
        self.robot.write_joint_position_to_sim(joint_pos)
        self.robot.write_joint_velocity_to_sim(joint_vel)

    def _reset_passive_joints(self, env_ids):
        if len(env_ids) == 0:
            return
        joint_pos = self.robot.data.joint_pos
        joint_vel = self.robot.data.joint_vel
        joint_pos[env_ids[:, None], self.passive_joint_ids] = self.robot.data.default_joint_pos[
            env_ids[:, None], self.passive_joint_ids
        ]
        joint_vel[env_ids[:, None], self.passive_joint_ids] = 0.0
        self.robot.write_joint_position_to_sim(joint_pos)
        self.robot.write_joint_velocity_to_sim(joint_vel)

    def _randomize_reset_joint_states(self, env_ids):
        if len(env_ids) == 0:
            return
        pos_low, pos_high = self.cfg.reset_joint_position_offset_range
        vel_low, vel_high = self.cfg.reset_joint_velocity_range

        joint_pos = self.robot.data.joint_pos
        joint_vel = self.robot.data.joint_vel
        joint_pos_offsets = torch.empty(
            len(env_ids), len(self.control_joint_ids), dtype=joint_pos.dtype, device=self.device
        ).uniform_(pos_low, pos_high)
        joint_vel_offsets = torch.empty(
            len(env_ids), len(self.control_joint_ids), dtype=joint_vel.dtype, device=self.device
        ).uniform_(vel_low, vel_high)
        joint_pos[env_ids[:, None], self.control_joint_ids] += joint_pos_offsets
        joint_vel[env_ids[:, None], self.control_joint_ids] += joint_vel_offsets
        self.robot.write_joint_position_to_sim(joint_pos)
        self.robot.write_joint_velocity_to_sim(joint_vel)

    def _randomize_reset_root_velocities(self, env_ids):
        if len(env_ids) == 0:
            return
        velocity_range = self.cfg.reset_root_velocity_range

        root_lin_vel = self.robot.data.root_lin_vel_w
        root_ang_vel = self.robot.data.root_ang_vel_w
        lin_vel_noise = torch.empty(len(env_ids), 3, dtype=root_lin_vel.dtype, device=self.device)
        ang_vel_noise = torch.empty(len(env_ids), 3, dtype=root_ang_vel.dtype, device=self.device)
        lin_vel_noise[:, 0].uniform_(*velocity_range["x"])
        lin_vel_noise[:, 1].uniform_(*velocity_range["y"])
        lin_vel_noise[:, 2].uniform_(*velocity_range["z"])
        ang_vel_noise[:, 0].uniform_(*velocity_range["roll"])
        ang_vel_noise[:, 1].uniform_(*velocity_range["pitch"])
        ang_vel_noise[:, 2].uniform_(*velocity_range["yaw"])

        root_lin_vel[env_ids] += lin_vel_noise
        root_ang_vel[env_ids] += ang_vel_noise
        self.robot.write_root_velocity_to_sim(torch.cat([root_lin_vel, root_ang_vel], dim=-1))

    def _reset_root_states_amp(self, env_ids, frames):
        if len(env_ids) == 0:
            return
        # base position
        root_pos = self.robot.data.root_pos_w
        root_orn = self.robot.data.root_quat_w
        root_lin_vel = self.robot.data.root_lin_vel_w
        root_ang_vel = self.robot.data.root_ang_vel_w
        # set root states
        amp_root_pos = AMPLoader.get_root_pos_batch(frames)
        root_pos[env_ids] = self.scene.env_origins[env_ids] + amp_root_pos
        root_pos[env_ids, 2] += 0.05  # slight offset to avoid initial ground penetration
        amp_root_orn = AMPLoader.get_root_rot_batch(frames)[:, [3, 0, 1, 2]]  # convert from (x, y, z, w) to (w, x, y, z)
        root_orn[env_ids] = amp_root_orn
        # set root velocities
        root_lin_vel[env_ids] = quat_apply(amp_root_orn, AMPLoader.get_linear_vel_batch(frames))
        root_ang_vel[env_ids] = quat_apply(amp_root_orn, AMPLoader.get_angular_vel_batch(frames))

        self.robot.write_root_pose_to_sim(torch.cat([root_pos, root_orn], dim=-1))
        self.robot.write_root_velocity_to_sim(torch.cat([root_lin_vel, root_ang_vel], dim=-1))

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
            # self.last_dof_targets[self.delay_substeps == i] = self.dof_targets[self.delay_substeps == i]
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
        _, _, self.root_yaw[:] = euler_xyz_from_quat(self.robot.data.root_quat_w)
        self._set_yaw_target()

        self.command_generator.compute(self.step_dt)
        cmd_changed = torch.abs(self.command_generator.command[:, 2] - self.last_cmd[:, 2]) > 0.01
        self.yaw_target[cmd_changed] = self.root_yaw[cmd_changed]
        self.last_cmd[:] = self.command_generator.command[:]
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.reset_buf, self.time_out_buf = self.check_reset()
        reward_buf = self.reward_manager.compute(self.step_dt)
        self.reset_env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.extras["terminal_amp_states"] = self.get_amp_obs_for_expert_trans()[self.reset_env_ids]
        self.reset(self.reset_env_ids)

        actor_obs, critic_obs = self.compute_observations()
        self.extras["observations"] = {"critic": critic_obs}

        return actor_obs, reward_buf, self.reset_buf, self.extras

    def _update_feet_contact_time(self):
        net_contact_forces = self.contact_sensor.data.net_forces_w_history
        feet_contact = torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1) > 1.0
        both_feet_contact = torch.all(torch.max(feet_contact, dim=1)[0], dim=1)

        should_accumulate = (self.walk_flag.squeeze(-1) > 5.0) & both_feet_contact
        self.feet_contact_time[should_accumulate] += self.step_dt
        self.feet_contact_time[~both_feet_contact | (self.walk_flag.squeeze(-1) <= 5.0)] = 0.0

    def check_reset(self):
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        reset_buf = torch.any(
            torch.max(
                torch.norm(
                    net_contact_forces[:, :, self.termination_contact_cfg.body_ids],
                    dim=-1,
                ),
                dim=1,
            )[0]
            > 1.0,
            dim=1,
        )
        root_height = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        reset_buf |= root_height < self.cfg.robot.terminate_height
        reset_buf |= self.feet_contact_time > 0.5
        reset_buf |= torch.abs(wrap_to_pi(self.yaw_target - self.root_yaw)) > self.cfg.robot.terminate_yaw_error
        time_out_buf = self.episode_length_buf >= self.max_episode_length
        reset_buf |= time_out_buf
        return reset_buf, time_out_buf

    def _set_yaw_target(self):
        self.yaw_target[:] += self.step_dt * self.command_generator.command[:, 2]
        stand_mask = torch.norm(self.command_generator.command, dim=1) < 0.01
        self.yaw_target[stand_mask] = self.root_yaw[stand_mask]

    def init_obs_buffer(self):
        if self.add_noise:
            actor_obs, _ = self.compute_current_observations()
            noise_vec = torch.zeros_like(actor_obs[0])
            noise_scales = self.cfg.noise.noise_scales
            noise_vec[0:3] = noise_scales.ang_vel * self.obs_scales.ang_vel
            noise_vec[3:6] = noise_scales.projected_gravity * self.obs_scales.projected_gravity
            noise_vec[6:9] = 0
            noise_vec[9 : 9 + self.num_actions] = noise_scales.joint_pos * self.obs_scales.joint_pos
            noise_vec[9 + self.num_actions : 9 + self.num_actions * 2] = (
                noise_scales.joint_vel * self.obs_scales.joint_vel
            )
            noise_vec[9 + self.num_actions * 2 : 9 + self.num_actions * 3] = 0.0
            noise_vec[9 + self.num_actions * 3] = noise_scales.yaw_error * self.obs_scales.yaw_error
            noise_vec[9 + self.num_actions * 3 + 1 :] = 0.0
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

    def update_terrain_levels(self, env_ids):
        distance = torch.norm(self.robot.data.root_pos_w[env_ids, :2] - self.scene.env_origins[env_ids, :2], dim=1)
        move_up = distance > self.scene.terrain.cfg.terrain_generator.size[0] / 2
        move_down = (
            distance < torch.norm(self.command_generator.command[env_ids, :2], dim=1) * self.max_episode_length_s * 0.5
        )
        move_down *= ~move_up
        self.scene.terrain.update_env_origins(env_ids, move_up, move_down)
        extras = {}
        extras["Curriculum/terrain_levels"] = torch.mean(self.scene.terrain.terrain_levels.float())
        return extras

    def get_observations(self):
        actor_obs, critic_obs = self.compute_observations()
        self.extras["observations"] = {"critic": critic_obs}
        return actor_obs, self.extras

    def get_amp_obs_for_expert_trans(self):
        """Gets amp obs from policy"""
        left_hand_pos = (
            self.robot.data.body_state_w[:, self.elbow_body_ids[0], :3]
            - self.robot.data.root_state_w[:, 0:3]
            + quat_apply(self.robot.data.body_state_w[:, self.elbow_body_ids[0], 3:7], self.left_arm_local_vec)
        )
        right_hand_pos = (
            self.robot.data.body_state_w[:, self.elbow_body_ids[1], :3]
            - self.robot.data.root_state_w[:, 0:3]
            + quat_apply(self.robot.data.body_state_w[:, self.elbow_body_ids[1], 3:7], self.right_arm_local_vec)
        )
        left_hand_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), left_hand_pos)
        right_hand_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), right_hand_pos)
        left_foot_pos = (
            self.robot.data.body_state_w[:, self.feet_body_ids[0], :3] - self.robot.data.root_state_w[:, 0:3]
        )
        right_foot_pos = (
            self.robot.data.body_state_w[:, self.feet_body_ids[1], :3] - self.robot.data.root_state_w[:, 0:3]
        )
        left_foot_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), left_foot_pos)
        right_foot_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), right_foot_pos)
        joint_pos = self.robot.data.joint_pos[:, self.urdf_control_joint_ids]
        joint_vel = self.robot.data.joint_vel[:, self.urdf_control_joint_ids]
        lin_vel = self.robot.data.root_lin_vel_b
        ang_vel = self.robot.data.root_ang_vel_b
        return torch.cat(
            (
                joint_pos,
                left_foot_pos,
                right_foot_pos,
                left_hand_pos,
                right_hand_pos,
                lin_vel,
                ang_vel,
                joint_vel,
            ),
            dim=-1,
        )

    @staticmethod
    def seed(seed: int = -1) -> int:
        try:
            import omni.replicator.core as rep  # type: ignore

            rep.set_global_seed(seed)
        except ModuleNotFoundError:
            pass
        return torch_utils.set_seed(seed)
