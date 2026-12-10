# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from legged_lab.envs.base.base_env import BaseEnv
    from legged_lab.envs.booster.t1_env import T1Env


def survival(env: BaseEnv | T1Env) -> torch.Tensor:
    return torch.ones_like(env.reset_buf, dtype=torch.float32)


def track_lin_vel_xy_yaw_frame_exp(
    env: BaseEnv | T1Env, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.sum(torch.square(env.command_generator.command[:, :2] - vel_yaw[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / std**2)


def track_lin_vel_x_yaw_frame_exp(
    env: BaseEnv | T1Env, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.square(env.command_generator.command[:, 0] - vel_yaw[:, 0])
    tracking_sigma = 0.8 * torch.clip(env.command_generator.command.square().sum(dim=-1), max=1.0) * std**2 + 0.2 * std**2
    return torch.exp(-lin_vel_error / tracking_sigma)


def track_filtered_lin_vel_x_yaw_frame_exp(
        env: BaseEnv | T1Env, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    lin_vel_error = torch.square(env.command_generator.command[:, 0] - env.filtered_lin_vel[:, 0])
    tracking_sigma = std ** 2
    return torch.exp(-lin_vel_error / tracking_sigma)


def track_lin_vel_y_yaw_frame_exp(
    env: BaseEnv | T1Env, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.square(env.command_generator.command[:, 1] - vel_yaw[:, 1])
    tracking_sigma = 0.8 * torch.clip(env.command_generator.command.square().sum(dim=-1), max=1.0) * std**2 + 0.2 * std**2
    return torch.exp(-lin_vel_error / tracking_sigma)


def track_filtered_lin_vel_y_yaw_frame_exp(
        env: BaseEnv | T1Env, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    lin_vel_error = torch.square(env.command_generator.command[:, 1] - env.filtered_lin_vel[:, 1])
    tracking_sigma = std ** 2
    return torch.exp(-lin_vel_error / tracking_sigma)


def track_ang_vel_z_world_exp(
    env: BaseEnv | T1Env, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_generator.command[:, 2] - asset.data.root_ang_vel_w[:, 2])
    tracking_sigma = 0.8 * torch.clip(env.command_generator.command.square().sum(dim=-1), max=1.0) * std**2 + 0.2 * std**2
    return torch.exp(-ang_vel_error / tracking_sigma)


def track_filtered_ang_vel_z_world_exp(
        env: BaseEnv | T1Env, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    ang_vel_error = torch.square(env.command_generator.command[:, 2] - env.filtered_ang_vel[:, 2])
    tracking_sigma = std ** 2
    return torch.exp(-ang_vel_error / tracking_sigma)


def tracking_lin_vel_x_yaw_frame_l2(
    env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.square(env.command_generator.command[:, 0] - vel_yaw[:, 0])
    return lin_vel_error


def tracking_lin_vel_y_yaw_frame_l2(
    env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.square(env.command_generator.command[:, 1] - vel_yaw[:, 1])
    return lin_vel_error


def tracking_ang_vel_z_world_l2(
    env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_generator.command[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return ang_vel_error


def lin_vel_z_l2(env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 2])


def ang_vel_xy_l2(env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)


def energy(env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.norm(torch.abs(asset.data.applied_torque * asset.data.joint_vel), dim=-1)
    return reward


def joint_vel_l2(env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


def joint_acc_l2(env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def action_rate_l2(env: BaseEnv | T1Env) -> torch.Tensor:
    return torch.sum(
        torch.square(
            env.action_buffer._circular_buffer.buffer[:, -1, :] - env.action_buffer._circular_buffer.buffer[:, -2, :]
        ),
        dim=1,
    )


def undesired_contacts(env: BaseEnv | T1Env, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=1)


def fly(env: BaseEnv | T1Env, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=-1) < 0.5


def flat_orientation_l2(
    env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)


def is_terminated(env: BaseEnv | T1Env) -> torch.Tensor:
    """Penalize terminated episodes that don't correspond to episodic timeouts."""
    return env.reset_buf * ~env.time_out_buf


def feet_air_time_positive_biped(
    env: BaseEnv | T1Env, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) > 0.1
    return reward


def feet_slide(
    env: BaseEnv | T1Env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset: Articulation = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def body_force(
    env: BaseEnv | T1Env, sensor_cfg: SceneEntityCfg, threshold: float = 500, max_reward: float = 400
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    reward = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].norm(dim=-1)
    reward[reward < threshold] = 0
    reward[reward > threshold] -= threshold
    reward = reward.clamp(min=0, max=max_reward)
    return reward


def joint_deviation_l1(env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    zero_flag = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) < 0.1
    return torch.sum(torch.abs(angle), dim=1) * zero_flag


def body_orientation_l2(
    env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_orientation = math_utils.quat_apply_inverse(
        asset.data.body_quat_w[:, asset_cfg.body_ids[0], :], asset.data.GRAVITY_VEC_W
    )
    return torch.sum(torch.square(body_orientation[:, :2]), dim=1)


def feet_stumble(env: BaseEnv | T1Env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return torch.any(
        torch.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
        > 5 * torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]),
        dim=1,
    )


def feet_too_near_humanoid(
    env: BaseEnv | T1Env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), threshold: float = 0.2
) -> torch.Tensor:
    assert len(asset_cfg.body_ids) == 2
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


# Regularization Reward
def ankle_torque(env: T1Env) -> torch.Tensor:
    """Penalize large torques on the ankle joints."""
    return torch.sum(torch.square(env.robot.data.applied_torque[:, env.ankle_joint_ids]), dim=1)


def ankle_action(env: T1Env) -> torch.Tensor:
    """Penalize ankle joint actions."""
    return torch.sum(torch.abs(env.action[:, env.ankle_joint_ids]), dim=1)


def hip_roll_action(env: T1Env) -> torch.Tensor:
    """Penalize hip roll joint actions."""
    return torch.sum(torch.abs(env.action[:, [env.left_leg_ids[1], env.right_leg_ids[1]]]), dim=1)


def hip_roll_torque(env: T1Env) -> torch.Tensor:
    """Penalize large torques on the hip roll joints."""
    hip_roll_ids = [env.left_leg_ids[1], env.right_leg_ids[1]]
    return torch.sum(torch.square(env.robot.data.applied_torque[:, hip_roll_ids]), dim=1)


def hip_yaw_action(env: T1Env) -> torch.Tensor:
    """Penalize hip yaw joint actions."""
    return torch.sum(torch.abs(env.action[:, [env.left_leg_ids[2], env.right_leg_ids[2]]]), dim=1)


def waist_pitch_roll_deviation_l2(env: T1Env) -> torch.Tensor:
    """Penalize waist pitch/roll deviation while leaving waist yaw free."""
    waist_pitch_roll_ids = env.waist_ids[:2]
    joint_dev = env.robot.data.joint_pos[:, waist_pitch_roll_ids] - env.robot.data.default_joint_pos[
        :, waist_pitch_roll_ids
    ]
    return torch.sum(torch.square(joint_dev), dim=1)


def feet_y_distance(env: T1Env) -> torch.Tensor:
    """Penalize foot y-distance when the commanded y-velocity is low, to maintain a reasonable spacing."""
    leftfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[0], :] - env.robot.data.root_link_pos_w[:, :]
    rightfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[1], :] - env.robot.data.root_link_pos_w[:, :]
    leftfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(env.robot.data.root_link_quat_w[:, :]), leftfoot)
    rightfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(env.robot.data.root_link_quat_w[:, :]), rightfoot)
    y_distance_b = torch.abs(leftfoot_b[:, 1] - rightfoot_b[:, 1] - 0.2)
    y_vel_flag = torch.abs(env.command_generator.command[:, 1]) < 0.1
    return y_distance_b * y_vel_flag


def reward_stand_when_no_move_command(
    env: BaseEnv | T1Env,
    command_threshold: float = 0.1,
    joint_pos_std: float = 0.2,
) -> torch.Tensor:
    """When command magnitude is small, reward keeping joints near default pose.

    Command gate follows the same convention as observation:
    - command norm < threshold -> stand-still regime (flag=0)
    - otherwise -> move-required regime (flag=10)
    """
    cmd_mag = torch.norm(env.command_generator.command, dim=1)
    stand_regime = cmd_mag < command_threshold
    joint_dev = torch.mean(torch.abs(env.robot.data.joint_pos - env.robot.data.default_joint_pos), dim=1)
    stand_reward = torch.exp(-joint_dev / joint_pos_std)
    return stand_reward * stand_regime.float()


def penalty_joint_vel_when_no_move_command(
    env: BaseEnv | T1Env,
    command_threshold: float = 0.1,
    max_penalty: float = 0.5,
) -> torch.Tensor:
    """Penalize all joint motion while the command is in the stand-still regime."""
    stand_regime = torch.norm(env.command_generator.command, dim=1) < command_threshold
    penalty = torch.sum(torch.square(env.robot.data.joint_vel), dim=1)
    return torch.clamp(penalty, min=0.0, max=max_penalty) * stand_regime.float()


def penalty_waist_yaw_when_no_move_command(
    env: BaseEnv | T1Env,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize waist-yaw deviation from its default pose while standing."""
    stand_regime = torch.norm(env.command_generator.command, dim=1) < command_threshold
    waist_yaw_id = env.waist_ids[2]
    waist_yaw_error = torch.abs(
        env.robot.data.joint_pos[:, waist_yaw_id] - env.robot.data.default_joint_pos[:, waist_yaw_id]
    )
    return waist_yaw_error * stand_regime.float()


def penalty_still_when_move_command(
    env: BaseEnv | T1Env,
    command_threshold: float = 0.1,
    min_move_speed: float = 0.08,
    lin_tracking_weight: float = 1.0,
    ang_tracking_weight: float = 0.5,
    still_penalty_weight: float = 0.5,
) -> torch.Tensor:
    """When command magnitude is large, penalize poor linear/angular tracking and stillness.

    Returns a non-negative penalty term; use a negative weight in cfg.
    """
    cmd_mag = torch.norm(env.command_generator.command, dim=1)
    move_regime = cmd_mag >= command_threshold
    cmd = env.command_generator.command

    lin_track_err = torch.norm(cmd[:, :2] - env.filtered_lin_vel[:, :2], dim=1)
    ang_track_err = torch.abs(cmd[:, 2] - env.filtered_ang_vel[:, 2])

    body_speed = torch.norm(env.filtered_lin_vel[:, :2], dim=1)
    still_penalty = (body_speed < min_move_speed).float()
    total_penalty = (
        lin_tracking_weight * lin_track_err
        + ang_tracking_weight * ang_track_err
        + still_penalty_weight * still_penalty
    )
    return total_penalty * move_regime.float()
