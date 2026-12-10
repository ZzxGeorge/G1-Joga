# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


import glob

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

import legged_lab.mdp as mdp
from legged_lab.assets.booster_t2 import T2_CFG
from legged_lab.envs.base.base_config import (
    ActionDelayCfg,
    BaseSceneCfg,
    DomainRandCfg,
    EventCfg,
    HeightScannerCfg,
    NoiseCfg,
    NoiseScalesCfg,
    NormalizationCfg,
    ObsScalesCfg,
    PhysxCfg,
    RobotCfg,
    SimCfg,
)
from legged_lab.terrains import GRAVEL_TERRAINS_CFG, ROUGH_TERRAINS_CFG  # noqa:F401
from legged_lab.mdp.commands_cfg import MultiUniformVelocityCommandCfg
from legged_lab.mdp.symmetry import compute_symmetric_states


@configclass
class T2RewardCfg:
    track_lin_vel_x_exp = RewTerm(func=mdp.track_filtered_lin_vel_x_yaw_frame_exp, weight=3.0, params={"std": 0.5})
    track_lin_vel_y_exp = RewTerm(func=mdp.track_filtered_lin_vel_y_yaw_frame_exp, weight=3.0, params={"std": 0.5})
    track_ang_vel_z_exp = RewTerm(func=mdp.track_filtered_ang_vel_z_world_exp, weight=3.0, params={"std": 0.5})
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    energy = RewTerm(func=mdp.energy, weight=-1e-8)
    torque = RewTerm(func=mdp.joint_torques_l2, weight=-1e-6)
    dof_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-1e-5)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_sensor",
                body_names=[
                    "trunk",
                    "head_.*",
                    ".*_shoulder_.*",
                    ".*_elbow_.*",
                    ".*_wrist_.*",
                    "waist_.*",
                    ".*_hip_.*",
                    ".*_knee_.*",
                ],
            ),
            "threshold": 1.0,
        },
    )
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_l2, params={"asset_cfg": SceneEntityCfg("robot", body_names="trunk")}, weight=-3.0
    )
    waist_pitch_roll_deviation = RewTerm(func=mdp.waist_pitch_roll_deviation_l2, weight=-5.0)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-1000.0)
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    feet_too_near = RewTerm(
        func=mdp.feet_too_near_humanoid,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*_ankle_roll_link"]), "threshold": 0.2},
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=[".*_ankle_roll_link"])},
    )
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-20.0)
    feet_y_distance = RewTerm(func=mdp.feet_y_distance, weight=-8.0)
    joint_vel_when_no_move_command = RewTerm(
        func=mdp.penalty_joint_vel_when_no_move_command,
        weight=-0.1,
        params={"command_threshold": 0.1, "max_penalty": 0.5},
    )
    still_when_move_command = RewTerm(
        func=mdp.penalty_still_when_move_command,
        weight=-2.0,
        params={
            "command_threshold": 0.1,
            "min_move_speed": 0.08,
            "lin_tracking_weight": 1.0,
            "ang_tracking_weight": 0.5,
            "still_penalty_weight": 0.5,
        },
    )


# T2WalkFlatEnvCfg 不继承任何环境，使用 @configclass 包装器进行包装
@configclass
class T2WalkFlatEnvCfg:
    # amp 运动数据文件目录
    amp_motion_files = glob.glob("legged_lab/envs/booster/datasets/motion_amp_expert_t2/*")
    # 域随机化参数
    reset_joint_position_offset_range: tuple = (-0.15, 0.15)
    reset_joint_velocity_range: tuple = (0.0, 0.0)
    reset_root_velocity_range: dict = {
        "x": (-0.75, 0.75),
        "y": (-0.75, 0.75),
        "z": (-0.3, 0.3),
        "roll": (-0.78, 0.78),
        "pitch": (-0.78, 0.78),
        "yaw": (-1.17, 1.17),
    }
    device: str = "cuda:0"
    scene: BaseSceneCfg = BaseSceneCfg(
        max_episode_length_s=20.0,
        num_envs=4096,
        env_spacing=2.5,
        robot=T2_CFG,
        terrain_type="generator",
        terrain_generator=GRAVEL_TERRAINS_CFG,
        # terrain_type="plane",
        # terrain_generator= None,
        max_init_terrain_level=5,
        height_scanner=HeightScannerCfg(
            enable_height_scan=False,
            prim_body_name="trunk",
            resolution=0.1,
            size=(1.6, 1.0),
            debug_vis=False,
            drift_range=(0.0, 0.0),
        ),
    )
    robot: RobotCfg = RobotCfg(
        actor_obs_history_length=10,
        critic_obs_history_length=10,
        action_scale=0.25,
        terminate_contacts_body_names=["trunk"],
        feet_body_names=[".*_ankle_roll_link"],
        terminate_height=0.5,
        terminate_yaw_error=0.5,
    )
    reward = T2RewardCfg()
    normalization: NormalizationCfg = NormalizationCfg(
        obs_scales=ObsScalesCfg(
            lin_vel=1.0,
            ang_vel=1.0,
            projected_gravity=1.0,
            commands=1.0,
            joint_pos=1.0,
            joint_vel=1.0,
            actions=1.0,
            yaw_error=1.0,
            height_scan=1.0,
        ),
        clip_observations=100.0,
        clip_actions=100.0,
        height_scan_offset=0.5,
    )
    commands: MultiUniformVelocityCommandCfg = MultiUniformVelocityCommandCfg(
        resampling_time_range=(8.0, 12.0),
        num_cases=5,
        case_ratios=[0.2, 0.2, 0.2, 0.15, 0.25],
        case_ranges=[
            MultiUniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.0, 0.0), lin_vel_y=(-0.0, 0.0), ang_vel_z=(-0.0, 0.0)
            ),
            MultiUniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.5, 0.5)
            ),
            MultiUniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.1, 0.1), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-0.1, 0.1)
            ),
            MultiUniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-2.0, 2.0)
            ),
            MultiUniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 3.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-2.0, 2.0)
            ),
        ],
        debug_vis=True,
    )
    noise: NoiseCfg = NoiseCfg(
        add_noise=True,
        noise_scales=NoiseScalesCfg(
            lin_vel=0.2,
            ang_vel=0.2,
            yaw_error=0.2,
            projected_gravity=0.05,
            joint_pos=0.01,
            joint_vel=0.5,
            height_scan=0.1,
        ),
    )
    domain_rand: DomainRandCfg = DomainRandCfg(
        events=EventCfg(
            physics_material=EventTerm(
                func=mdp.randomize_rigid_body_material,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                    "static_friction_range": (0.3, 1.6),
                    "dynamic_friction_range": (0.3, 1.2),
                    "restitution_range": (0.0, 0.5),
                    "num_buckets": 64,
                },
            ),
            randomize_joint_gains=EventTerm(
                func=mdp.randomize_actuator_gains,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "stiffness_distribution_params": (0.95, 1.05),
                    "damping_distribution_params": (0.95, 1.05),
                    "operation": "scale",
                },
            ),
            add_base_mass=EventTerm(
                func=mdp.randomize_rigid_body_mass,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names="trunk"),
                    "mass_distribution_params": (-5.0, 5.0),
                    "operation": "add",
                },
            ),
            reset_base=EventTerm(
                func=mdp.reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
                    "velocity_range": {
                        "x": (0.0, 0.0),
                        "y": (0.0, 0.0),
                        "z": (0.0, 0.0),
                        "roll": (0.0, 0.0),
                        "pitch": (0.0, 0.0),
                        "yaw": (0.0, 0.0),
                    },
                },
            ),
            reset_robot_joints=EventTerm(
                func=mdp.reset_joints_by_offset,
                mode="reset",
                params={
                    "position_range": (0.0, 0.0),
                    "velocity_range": (0.0, 0.0),
                },
            ),
            push_robot=EventTerm(
                func=mdp.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(1.0, 3.0),
                params={
                    "velocity_range": {
                        "x": (-0.5, 0.5),
                        "y": (-0.5, 0.5),
                        "z": (-0.2, 0.2),
                        "roll": (-0.52, 0.52),
                        "pitch": (-0.52, 0.52),
                        "yaw": (-0.78, 0.78),
                    }
                },
            ),
        ),
        action_delay=ActionDelayCfg(enable=False, params={"max_delay": 5, "min_delay": 0}),
    )
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))


@configclass
class T2WalkAgentCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 50000
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic",
        init_noise_std=1.0,
        noise_std_type="scalar",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="AMPPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=False,
            use_mirror_loss=True,
            data_augmentation_func=compute_symmetric_states,
            mirror_loss_coeff=1.0,
        ),
        rnd_cfg=None,  # RslRlRndCfg()
    )
    clip_actions = None
    save_interval = 100
    runner_class_name = "AmpOnPolicyRunner"
    experiment_name = "t2_walk"
    run_name = ""
    logger = "tensorboard"
    neptune_project = "t2_walk"
    wandb_project = "t2_walk"
    swanlab_project = "t2_walk"
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"

    # amp parameter
    amp_reward_coef = 0.4
    amp_motion_files = glob.glob("legged_lab/envs/booster/datasets/motion_amp_expert_t2/*")
    amp_num_preload_transitions = 200000
    amp_transition_steps = 2
    amp_task_reward_lerp = 0.7
    amp_discr_hidden_dims = [1024, 512, 256]
    min_normalized_std = [0.05] * 23

    # online odometry
    enable_online_odom = True
    online_odom_start_iter = 1000
    online_odom_lr = 3.0e-4
    online_odom_grad_steps = 20
    online_odom_min_valid_samples = 32
    online_odom_save_interval = 2000
    online_odom_joint_names = [
        "waist_yaw_joint",
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_pitch_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_pitch_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ]
