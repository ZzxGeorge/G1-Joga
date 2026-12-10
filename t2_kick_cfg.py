import glob
import math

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
from legged_lab.assets.ball import BALL_CFG
from legged_lab.assets.booster_t2 import T2_CFG, T2_COUPLED_JOINT_WORKSPACES
from legged_lab.envs.base.base_config import (
    ActionDelayCfg,
    BallDelayCfg,
    BaseSceneCfg,
    DomainRandCfg,
    EventCfg,
    HeightScannerCfg,
    NoiseCfg,
    NoiseScalesCfg,
    NormalizationCfg,
    ObsScalesCfg,
    PhysxCfg,
    PreTouchBallRelocationCfg,
    RobotCfg,
    SimCfg,
)
from legged_lab.mdp.motion_loader import MotionCommandCfg
from legged_lab.mdp.symmetry import compute_symmetric_states
from legged_lab.terrains import GRAVEL_TERRAINS_CFG


@configclass
class PerceptionLoggingCfg:
    """Optional day-one logging for aligning simulated and real perception."""

    enable: bool = False
    output_dir: str = "legged_lab/envs/booster/datasets/perception_alignment_t2"
    env_ids: tuple | None = None
    num_envs_to_log: int = 32
    flush_interval_steps: int = 256
    max_rows_per_file: int = 100_000




@configclass
class T2KickBasicRewardCfg:
    survival = RewTerm(func=mdp.survival, weight=8.0)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-1000.0)
    energy = RewTerm(func=mdp.energy, weight=-1e-8)
    torque = RewTerm(func=mdp.joint_torques_l2, weight=-1e-6)
    dof_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-1e-5)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    action_rate_head_l2 = RewTerm(
        func=mdp.joint_action_rate_l2,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["aa_head_yaw_joint", "head_pitch_joint"])},
    )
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
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    foot_impact = RewTerm(
        func=mdp.foot_impact,
        weight=-0.01,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"), "threshold": 300.0},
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
    coupled_joint_pos_limits = RewTerm(
        func=mdp.joint_workspace_limits,
        weight=-20.0,
        params={"workspace_cfgs": T2_COUPLED_JOINT_WORKSPACES},
    )
    feet_y_distance = RewTerm(func=mdp.feet_y_distance, weight=-8.0)


@configclass
class T2KickBasicRewardWithRefStage2Cfg(T2KickBasicRewardCfg):
    survival = RewTerm(func=mdp.survival, weight=4.0)
    waist_pitch_roll_deviation = RewTerm(func=mdp.waist_pitch_roll_deviation_l2, weight=0.0)

@configclass
class T2KickTaskRewardWithoutRefCfg:
    # Termination
    termination_task = RewTerm(func=mdp.is_terminated, weight=-500.0)

    # Head / vision control
    head_face_ball = RewTerm(func=mdp.face_ball, weight=-2.0)
    ball_in_view = RewTerm(func=mdp.ball_in_view, weight=0.2)
    head_pitch_too_low_searching = RewTerm(
        func=mdp.head_pitch_too_low_searching,
        weight=-20.0,
        params={"max_pitch": 0.6, "min_ball_dist": 1.5},
    )
    ball_too_far_penalty = RewTerm(func=mdp.ball_too_far, weight=-200.0)

    hesitate_to_approach = RewTerm(
        func=mdp.approaching_ball_too_slow_l1,
        weight=-1.5,
        params={"dist_to_ball_min": 1.0, "desired_speed": 1.0},
    )
    hesitate_to_kick = RewTerm(
        func=mdp.hesitate_to_kick_timed,
        weight=-1.2,
        params={
            "dist_to_ball_min": 0.25,
            "dist_to_ball_max": 1.2,
            "speed_threshold": 0.5,
            "grace_time_s": 0.25,
            "ramp_time_s": 1.0,
            "max_penalty": 1.0,
            "boundary_weight": 0.15,
        },
    )
    chasing_orientation_l2 = RewTerm(func=mdp.orientation_l2_chasing, weight=-20.0, params={"dist_to_ball_min": 0.0})
    chasing_ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2_chasing, weight=-1.0, params={"dist_to_ball_min": 0.0})
    chasing_lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2_chasing, weight=-2.0, params={"dist_to_ball_min": 0.0})
    chasing_facing_ball = RewTerm(func=mdp.facing_ball_yaw_l1_chasing, weight=-1.0, params={"dist_to_ball_min": 0.5})
    chasing_aligning_kicking_dir = RewTerm(
        func=mdp.aligning_kicking_yaw_l1_chasing,
        weight=-1.0,
        params={
            "dist_to_ball_max": 1.0,
            "max_penalty": 0.5,
        },
    )
    chasing_approaching_ball = RewTerm(
        func=mdp.approaching_ball_with_inner_weight,
        weight=120.0,
        params={
            "dist_to_ball_min": 0.2,
            "fade_start_dist": 1.5,
            "inner_weight": 0.2,
            "front_side_offset": 0.5,
            "front_back_offset": 0.0,
            "front_side_hysteresis": 0.15,
        },
    )
    kicking_ball_kicked = RewTerm(func=mdp.ball_kicked, weight=250.0)
    wrong_foot_kick_penalty = RewTerm(func=mdp.wrong_foot_kick_penalty, weight=-200.0)
    kicking_foot_height = RewTerm(func=mdp.kicking_height, weight=-200.0, params={"max_safe_height": -0.04})
    kicking_vel = RewTerm(func=mdp.ball_vel, weight=300.0, params={"desired_speed": 2.0, "window": 5})
    kicking_vel_dir = RewTerm(func=mdp.ball_vel_dir_exp, weight=300.0, params={"std": 0.25, "window": 5})
    kicking_vel_normal = RewTerm(
        func=mdp.ball_velocity_normal,
        weight=-200.0,
        params={"desired_speed": 2.0, "window": 5},
    )


@configclass
class T2KickTaskRewardWithRefCfg:
    # Termination
    termination_task = RewTerm(func=mdp.is_terminated, weight=-500.0)

    # Head / vision control
    head_face_ball = RewTerm(func=mdp.face_ball, weight=-2.0)
    ball_in_view = RewTerm(func=mdp.ball_in_view, weight=0.2)
    ball_too_far_penalty = RewTerm(func=mdp.ball_too_far, weight=-200.0)

    # Hesitation Penalties
    hesitate_to_approach = RewTerm(
        func=mdp.approaching_ball_too_slow_l1,
        weight=-20.0,
        params={"dist_to_ball_min": 1.0, "desired_speed": 3.0},
    )
    hesitate_to_kick = RewTerm(
        func=mdp.hesitate_to_kick_timed,
        weight=-10.0,
        params={
            "dist_to_ball_min": 0.25,
            "dist_to_ball_max": 1.2,
            "speed_threshold": 1.0,
            "grace_time_s": 0.25,
            "ramp_time_s": 1.0,
            "max_penalty": 1.0,
            "boundary_weight": 0.15,
        },
    )
    # Chasing Rewards
    chasing_orientation_l2 = RewTerm(func=mdp.orientation_l2_chasing, weight=-25.0, params={"dist_to_ball_min": 0.0})
    chasing_ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2_chasing, weight=-1.0, params={"dist_to_ball_min": 0.0})
    chasing_lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2_chasing, weight=-2.0, params={"dist_to_ball_min": 0.0})
    chasing_facing_ball = RewTerm(func=mdp.facing_ball_yaw_l1_chasing, weight=-1.0, params={"dist_to_ball_min": 0.5})
    chasing_aligning_kicking_dir = RewTerm(
        func=mdp.aligning_kicking_yaw_l1_chasing,
        weight=-1.0,
        params={
            "dist_to_ball_max": 1.0,
            "max_penalty": 0.5,
        },
    )
    chasing_approaching_ball = RewTerm(
        func=mdp.approaching_ball_with_inner_weight,
        weight=200.0,
        params={
            "dist_to_ball_min": 0.2,
            "fade_start_dist": 1.5,
            "inner_weight": 0.2,
            "front_side_offset": 0.5,
            "front_back_offset": 0.0,
            "front_side_hysteresis": 0.15,
        },
    )

    # Kicking Rewards
    kicking_ball_kicked = RewTerm(func=mdp.ball_kicked, weight=2000.0)
    wrong_foot_kick_penalty = RewTerm(func=mdp.wrong_foot_kick_penalty, weight=-1000.0)
    kicking_foot_height = RewTerm(func=mdp.kicking_height, weight=-500.0, params={"max_safe_height": -0.04})
    kicking_side_foot_angle = RewTerm(func=mdp.side_kick_foot_angle_l1, weight=-500.0, params={"max_angle": 0.35})
    kicking_vel = RewTerm(func=mdp.ball_vel, weight=-200.0, params={"window": 5})
    kicking_vel_dir = RewTerm(func=mdp.ball_vel_dir_l1, weight=-500.0, params={"window": 5})
    kicking_vel_dir_cliff = RewTerm(
            func=mdp.ball_vel_dir_cliff_penalty,
            weight=-200.0,
            params={
                "allow_angle": 0.17,
                "cliff_angle": 0.52,
                "sharpness": 3.0,
                "max_penalty": 5.0,
                "n": 6,
            },
        )

    # Reference Motion Tracking Reward
    expert_kick_tracking = RewTerm(
        func=mdp.expert_kick_tracking_exp,
        weight=20.0,
        params={
            "window_size": 30,
            "anchor_pos_std": 0.3,
            "anchor_rot_std": 0.4,
            "body_pos_std": 0.3,
            "body_rot_std": 0.4,
            "body_lin_vel_std": 1.0,
            "body_ang_vel_std": 3.14,
            "anchor_pos_weight": 5.0,
            "anchor_rot_weight": 5.0,
            "body_pos_weight": 10.0,
            "body_rot_weight": 20.0,
            "body_lin_vel_weight": 10.0,
            "body_ang_vel_weight": 10.0,
            "time_weight_power": 1.0,
            "history_weight": 1.0,
            "current_weight": 0.05,
            "use_relative_body_pos": True,
        },
    )


@configclass
class T2KickTaskRewardWithRefStage2Cfg(T2KickTaskRewardWithRefCfg):
    kick_zone_small_steps = RewTerm(
        func=mdp.kick_zone_small_steps,
        weight=-125.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "dist_to_ball_max": 0.8,
            "grace_time_s": 0.4,
            "max_air_time_s": 0.18,
        },
    )
    chasing_aligning_kicking_dir = RewTerm(
        func=mdp.aligning_kicking_yaw_l1_chasing,
        weight=-1.0,
        params={
            "dist_to_ball_max": 2.0,
            "max_penalty": 1.0,
        },
    )
    kicking_vel_normal = RewTerm(func=mdp.ball_velocity_normal, weight=-200.0, params={"window": 5})


@configclass
class T2KickWithoutRefRewardConfig:
    basic_reward: T2KickBasicRewardCfg = T2KickBasicRewardCfg()
    task_reward: T2KickTaskRewardWithoutRefCfg = T2KickTaskRewardWithoutRefCfg()


@configclass
class T2KickWithRefRewardConfig:
    basic_reward: T2KickBasicRewardCfg = T2KickBasicRewardCfg()
    task_reward: T2KickTaskRewardWithRefCfg = T2KickTaskRewardWithRefCfg()


@configclass
class T2KickWithRefStage2RewardConfig:
    basic_reward: T2KickBasicRewardWithRefStage2Cfg = T2KickBasicRewardWithRefStage2Cfg()
    task_reward: T2KickTaskRewardWithRefStage2Cfg = T2KickTaskRewardWithRefStage2Cfg()


@configclass
class T2KickEnvCfg:
    use_multi_critic: bool = False
    terminate_on_wrong_kick_foot: bool = True
    perception_logging: PerceptionLoggingCfg = PerceptionLoggingCfg()
    amp_motion_files = glob.glob("legged_lab/envs/booster/datasets/motion_amp_expert_t2/txt/*.txt")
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
    motion_tracking: MotionCommandCfg | None = MotionCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        motion_file=sorted(glob.glob("legged_lab/envs/booster/datasets/motion_amp_expert_t2/npz/*.npz")),
        motion_file_pattern="legged_lab/envs/booster/datasets/motion_amp_expert_t2/npz/*.npz",
        body_names=[
            "trunk",
            "left_hip_roll_link",
            "left_knee_pitch_link",
            "left_ankle_roll_link",
            "right_hip_roll_link",
            "right_knee_pitch_link",
            "right_ankle_roll_link",
            "left_elbow_pitch_link",
            "left_elbow_yaw_link",
            "left_wrist_roll_link",
            "right_elbow_pitch_link",
            "right_elbow_yaw_link",
            "right_wrist_roll_link",
        ],
        foot_body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
        ball_contact_sensor_name="ball_contact_sensor",
        history_length=30,
        tracking_after_touch_frames=20,
        reset_after_touch_s=0.5,
        freeze_history_after_touch=True,
        default_touch_indices=[18, 18],
        default_touch_foot_ids=[0, 1],
        default_ball_roll_yaws=[1.57, -1.57],
        default_ball_pos_w=[
            [-0.3, 0.7, 0.11],
            [-0.3, -0.7, 0.11],
        ],
        virtual_goal_distance=1.0,
        virtual_goal_width=0.4,
        kicking_speed_range=(1.0, 9.0),
        debug_vis=True,
    )
    device: str = "cuda:0"
    scene: BaseSceneCfg = BaseSceneCfg(
        max_episode_length_s=20.0,
        num_envs=4096,
        env_spacing=2.5,
        robot=T2_CFG,
        ball=BALL_CFG,
        terrain_type="generator",
        terrain_generator=GRAVEL_TERRAINS_CFG,
        max_init_terrain_level=5,
        use_flat_ball_terrain=True,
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
        rma_obs_history_length=50,
        control_head_joints=True,
        action_scale=0.25,
        terminate_contacts_body_names=["trunk"],
        feet_body_names=[".*_ankle_roll_link"],
        terminate_height=0.5,
        terminate_distance=10.0,
    )
    reward = T2KickWithoutRefRewardConfig()
    normalization: NormalizationCfg = NormalizationCfg(
        obs_scales=ObsScalesCfg(
            lin_vel=1.0,
            ang_vel=1.0,
            projected_gravity=1.0,
            commands=1.0,
            joint_pos=1.0,
            joint_vel=1.0,
            actions=1.0,
            height_scan=1.0,
        ),
        clip_observations=100.0,
        clip_actions=10.0,
        height_scan_offset=0.5,
    )
    noise: NoiseCfg = NoiseCfg(
        add_noise=True,
        noise_scales=NoiseScalesCfg(
            lin_vel=0.2,
            ang_vel=0.2,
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
            ball_physics_material=EventTerm(
                func=mdp.randomize_rigid_body_material,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("ball"),
                    "static_friction_range": (0.5, 1.2),
                    "dynamic_friction_range": (0.4, 1.0),
                    "restitution_range": (0.05, 0.35),
                    "num_buckets": 64,
                    "make_consistent": True,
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
            reset_ball=None,
            reset_robot_joints=EventTerm(
                func=mdp.reset_joints_by_offset,
                mode="reset",
                params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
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
        ball_delay=BallDelayCfg(
            enable=True,
            params={
                "mean_delay_ms": 60.0,
                "std_delay_ms": 20.0,
                "vision_fps": 50.0,
                "ball_angle_noise_scale": 0.05,
                "camera_local_vec": (0.08622, 0.0, 0.08288, 0.46229037, 0.0, 0.88672860, 0.0),
                "camera_hfov_deg": 105.0,
                "camera_vfov_deg": 94.0,
                "camera_body_occlusion_x": 0.0,
                "camera_body_occlusion_detect_prob": 0.1,
            },
        ),
        pre_touch_ball_relocation=PreTouchBallRelocationCfg(
            prob=1.0e-3,
            min_steps=25,
            distance_range=(0.8, 4.0),
            reset_velocity_range=(-1.0, 1.0),
        ),
    )
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))


@configclass
class T2KickWithRefEnvCfg(T2KickEnvCfg):
    reward = T2KickWithRefRewardConfig()


@configclass
class T2KickWithRefStage2EnvCfg(T2KickWithRefEnvCfg):
    reward = T2KickWithRefStage2RewardConfig()


@configclass
class RslRlPpoActorCriticRMAConfig(RslRlPpoActorCriticCfg):
    latent_dim: int = 64
    adapt_hidden_dims: list = [1024, 256]


@configclass
class T2KickAgentCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 100000
    empirical_normalization = False
    policy = RslRlPpoActorCriticRMAConfig(
        class_name="ActorCritic",
        init_noise_std=1.0,
        noise_std_type="scalar",
        latent_dim=64,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        adapt_hidden_dims=[1024, 256],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="AMPPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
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
            mirror_loss_coeff=2.0,
        ),
        rnd_cfg=None,
    )
    clip_actions = None
    save_interval = 100
    runner_class_name = "AmpOnPolicyRunner"
    experiment_name = "t2_shoot"
    run_name = ""
    logger = "tensorboard"
    neptune_project = "t2_shoot"
    wandb_project = "t2_shoot"
    swanlab_project = "t2_shoot"
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"

    # amp parameter
    amp_reward_coef = 0.8
    amp_motion_files = glob.glob("legged_lab/envs/booster/datasets/motion_amp_expert_t2/txt/*.txt")
    amp_num_preload_transitions = 200000
    amp_transition_steps = 2
    amp_task_reward_lerp = 0.7
    amp_discr_hidden_dims = [1024, 512, 256]
    min_normalized_std = [0.05] * 25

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

    num_critic: int | None = None

    def __post_init__(self):
        if self.num_critic is not None:
            self.algorithm.class_name = "MultiCriticAMPPPO"
            self.algorithm.num_critic = self.num_critic
            self.algorithm.gamma = [0.99, 0.99]
            self.algorithm.adv_weight = [0.5, 0.9]
            self.policy.class_name = "ActorMultiCritic"
            self.policy.num_critic = self.num_critic


class T2KickWithRefAgentCfg(T2KickAgentCfg):
    def __post_init__(self):
        super().__post_init__()
