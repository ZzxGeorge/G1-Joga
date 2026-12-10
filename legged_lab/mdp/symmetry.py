"""Functions to specify the symmetry in the observation and action space."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from legged_lab.envs.base.base_env import BaseEnv
    from legged_lab.envs.booster.t1_env import T1Env
    from legged_lab.envs.booster.t2_env import T2Env

@torch.no_grad()
def compute_symmetric_states(
    env: BaseEnv | T1Env | T2Env,
    obs: torch.Tensor | None = None,
    actions: torch.Tensor | None = None,
    obs_type: str = "",
):
    """Augments the given observations and actions by applying symmetry transformations.

    This function creates augmented versions of the provided observations and actions by applying
    two symmetrical transformations: original, left-right. The symmetry
    transformations are beneficial for reinforcement learning tasks by providing additional
    diverse data without requiring additional data collection.

    Args:
        env: The environment instance.
        obs: The original observation tensor dictionary. Defaults to None.
        actions: The original actions tensor. Defaults to None.

    Returns:
        Augmented observations and actions tensors, or None if the respective input was None.
    """
    # observations
    if obs is not None:
        batch_size = obs.shape[0]
        obs_aug = torch.zeros(batch_size * 2, *obs.shape[1:], device=obs.device)
        # policy observation group
        # -- original
        obs_aug[:batch_size] = obs
        # -- left-right
        obs_aug[batch_size : 2 * batch_size] = _transform_policy_obs_left_right(env, obs, obs_type)
    else:
        obs_aug = None

    # actions
    if actions is not None:
        batch_size = actions.shape[0]
        actions_aug = torch.zeros(batch_size * 2, *actions.shape[1:], device=actions.device)
        # -- original
        actions_aug[:batch_size] = actions
        # -- left-right
        actions_aug[batch_size : 2 * batch_size] = _transform_actions_left_right(env, actions)
    else:
        actions_aug = None

    return obs_aug, actions_aug


"""
Symmetry functions for observations.
"""


def _transform_policy_obs_left_right(env: BaseEnv | T1Env | T2Env, obs: torch.Tensor, obs_type: str = "") -> torch.Tensor:
    """Apply a left-right symmetry transformation to the observation tensor.

    This function modifies the given observation tensor by applying transformations
    that represent a symmetry with respect to the left-right axis. This includes
    negating certain components of the linear and angular velocities, projected gravity,
    velocity commands, and flipping the joint positions, joint velocities, and last actions.

    Args:
        obs: The observation tensor to be transformed.

    Returns:
        The transformed observation tensor with left-right symmetry applied.
    """
    # copy observation tensor
    if env.num_actions == 23:
        if obs_type == "critic":
            return _transform_t2_critic_obs_left_right(obs)
        return _transform_t2_policy_obs_left_right(obs)

    original_shape = obs.shape
    obs = obs.clone().reshape(-1, 73)
    obs[..., [0, 2, 4, 7, 8]] *= -1
    # joint pos
    obs[..., 9:30] = _switch_joints_left_right(obs[..., 9:30])
    # joint vel
    obs[..., 30:51] = _switch_joints_left_right(obs[..., 30:51])
    # last actions
    obs[..., 51:72] = _switch_joints_left_right(obs[..., 51:72])
    return obs.reshape(original_shape)


"""
Symmetry functions for actions.
"""


def _transform_actions_left_right(env: BaseEnv | T1Env | T2Env, actions: torch.Tensor) -> torch.Tensor:
    """Applies a left-right symmetry transformation to the actions tensor.

    This function modifies the given actions tensor by applying transformations
    that represent a symmetry with respect to the left-right axis. This includes
    flipping the joint positions, joint velocities, and last actions.

    Args:
        actions: The actions tensor to be transformed.

    Returns:
        The transformed actions tensor with left-right symmetry applied.
    """
    actions = actions.clone()
    if env.num_actions == 23:
        actions[:] = _switch_t2_joints_left_right(actions)
    else:
        actions[:] = _switch_joints_left_right(actions)
    return actions


"""
Helper functions for symmetry.

For T1, the Isaac Sim joint ordering is as follows:
[
    'Left_Shoulder_Pitch', 'Right_Shoulder_Pitch',
    'Waist',
    'Left_Shoulder_Roll', 'Right_Shoulder_Roll',
    'Left_Hip_Pitch', 'Right_Hip_Pitch',
    'Left_Elbow_Pitch', 'Right_Elbow_Pitch',
    'Left_Hip_Roll', 'Right_Hip_Roll',
    'Left_Elbow_Yaw', 'Right_Elbow_Yaw',
    'Left_Hip_Yaw', 'Right_Hip_Yaw',
    'Left_Knee_Pitch', 'Right_Knee_Pitch',
    'Left_Ankle_Pitch', 'Right_Ankle_Pitch',
    'Left_Ankle_Roll', 'Right_Ankle_Roll'
]

For T2, the policy controls 23 joints and excludes the two head joints. The policy observation/action order
is the control_joint_ids order assembled in T2Env:
[
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
    'left_elbow_pitch_joint', 'left_elbow_yaw_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint',
    'right_elbow_pitch_joint', 'right_elbow_yaw_joint',
    'waist_pitch_joint', 'waist_roll_joint', 'waist_yaw_joint',
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
    'left_knee_pitch_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint',
    'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
    'right_knee_pitch_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint'
]
"""

def _switch_joints_left_right(joint_data: torch.Tensor) -> torch.Tensor:
    """Applies a left-right symmetry transformation to the joint data tensor."""
    joint_data_switched = joint_data.clone()
    # left <-- right
    joint_data_switched[..., [0, 3, 5, 7, 9, 11, 13, 15, 17, 19]] = joint_data[..., [1, 4, 6, 8, 10, 12, 14, 16, 18, 20]]
    # right <-- left
    joint_data_switched[..., [1, 4, 6, 8, 10, 12, 14, 16, 18, 20]] = joint_data[..., [0, 3, 5, 7, 9, 11, 13, 15, 17, 19]]
    # Flip the sign of joints: Left_Shoulder_Roll, Left_Elbow_Yaw, Right_Shoulder_Roll, Right_Elbow_Yaw, Waist, Left_Hip_Roll, Left_Hip_Yaw, Left_Ankle_Roll, Right_Hip_Roll, Right_Hip_Yaw, Right_Ankle_Roll
    joint_data_switched[..., [3, 4, 9, 10, 11, 12, 13, 14, 19, 20]] *= -1.0
    return joint_data_switched


def _transform_t2_policy_obs_left_right(obs: torch.Tensor) -> torch.Tensor:
    """Apply left-right symmetry for T2 policy observations.

    Per-step layout:
    [ang_vel(3), projected_gravity(3), command(3), joint_pos(23), joint_vel(23), action(23), root_yaw_error(1), walk_flag(1)]
    Joint/action order follows the environment observation order.
    """
    original_shape = obs.shape
    obs = obs.clone().reshape(-1, 80)
    obs[..., [0, 2, 4, 7, 8]] *= -1
    obs[..., 9:32] = _switch_t2_joints_left_right(obs[..., 9:32])
    obs[..., 32:55] = _switch_t2_joints_left_right(obs[..., 32:55])
    obs[..., 55:78] = _switch_t2_joints_left_right(obs[..., 55:78])
    obs[..., 78] *= -1
    return obs.reshape(original_shape)


def _transform_t2_critic_obs_left_right(obs: torch.Tensor) -> torch.Tensor:
    """Apply left-right symmetry for T2 critic observations.

    Per-step layout:
    [root_lin_vel(3), actor_obs(80), feet_contact(2)]
    """
    original_shape = obs.shape
    obs = obs.clone().reshape(-1, 85)
    obs[..., 1] *= -1
    obs[..., 3:83] = _transform_t2_policy_obs_left_right(obs[..., 3:83])
    obs[..., 83:85] = obs[..., [84, 83]]
    return obs.reshape(original_shape)


def _switch_t2_joints_left_right(joint_data: torch.Tensor) -> torch.Tensor:
    """Mirror T2 23-D joint/action data in T2Env control_joint_ids order."""
    joint_data_switched = joint_data.clone()
    joint_data_switched[:] = joint_data[
        ...,
        [
            4,
            5,
            6,
            7,
            0,
            1,
            2,
            3,
            8,
            9,
            10,
            17,
            18,
            19,
            20,
            21,
            22,
            11,
            12,
            13,
            14,
            15,
            16,
        ],
    ]
    joint_data_switched[..., [1, 3, 5, 7, 9, 10, 12, 13, 16, 18, 19, 22]] *= -1.0
    return joint_data_switched
