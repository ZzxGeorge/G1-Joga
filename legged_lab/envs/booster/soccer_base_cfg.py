"""足球基础配置：四个任务共用的机器人、球、感知、随机化与 PPO 设置。

任务的奖励、命令范围和训练课程分别写在 t2_{dribble,pass,shoot,receive}_cfg.py。
本文件中未由 Joga 给出的 T2 适配值均标有说明，详见 JOGA_PROGRESS.md。
"""

from dataclasses import MISSING

from isaaclab.assets import ArticulationCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from legged_lab.assets.booster_t2 import T2_CFG
from legged_lab.assets.booster_t2.soccer_actuator import SoccerPDActuator
from legged_lab.envs.base.base_config import PhysxCfg, SimCfg
from legged_lab.terrains import SOCCER_TERRAINS_CFG


@configclass
class SoccerSceneSettings:
    seed: int = 42  # T2 适配值。
    num_envs: int = 16384  # Joga 表 IV。
    env_spacing: float = 12.0  # T2 适配值。
    max_episode_length_s: float = 20.0  # 论文未给出。
    robot: ArticulationCfg = T2_CFG
    terrain_type: str = "generator"
    terrain_generator: TerrainGeneratorCfg = SOCCER_TERRAINS_CFG


@configclass
class SoccerRobotCfg:
    # Robot bindings. Defaults preserve the validated T2 behavior.
    model_name: str = "booster_t2_31dof"
    soccer_actuator_class: type | None = SoccerPDActuator
    pam_supported: bool = True
    foot_body_names: tuple = ("left_ankle_roll_link", "right_ankle_roll_link")
    torso_body_name: str = "trunk"
    pelvis_body_name: str = "waist_yaw_link"
    termination_body_names: tuple = ("trunk", "head_pitch_link")
    neck_joint_names: tuple = ("aa_head_yaw_joint", "head_pitch_joint")
    waist_joint_names: tuple = ("waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint")
    ankle_pitch_joint_names: tuple = ("left_ankle_pitch_joint", "right_ankle_pitch_joint")
    pose_penalty_joint_patterns: tuple = (
        ".*_shoulder_.*",
        ".*_elbow_.*",
        ".*_wrist_.*",
        "waist_roll_joint",
        "waist_pitch_joint",
    )
    history_length: int = 3  # Joga 附录 B.1。
    action_scale: float = 0.25  # T2 适配值。
    action_clip: float = 10.0  # 将策略输出限制到 [-10, 10] 再乘 action_scale
    observation_clip: float = 100.0  # 将拼接之后的 Actor 和 Critic 观测的各元素限制到 [-100, 100]
    strike_window_s: float = 0.2  # 首次有效足部触球后，计算球离脚速度奖励的时间窗口
    strike_contact_threshold_n: float = 5.0  # 脚球接触力判定的有效阈值，超过该值才认为是有效触球
    foot_contact_threshold_n: float = 1.0  # 脚地接触有效阈值
    terminate_torso_height_m: float = 0.5
    terminate_ball_distance_m: float = 5.5
    pose_std_standing_rad: float = 0.3  # sigma_j(v) 未公开，暂用分段统一值。
    pose_std_moving_rad: float = 0.6
    foot_surface_offset_m: float = 0.04  # 用于将脚链接原点高度近似转换为脚底高度
    self_contact_sensors: bool = True  # 是否建立自碰撞接触传感器，用于计算自碰撞惩罚
    # 明确列出全身动作顺序；num_actions 从列表长度推导。
    control_joint_names: tuple = (
        "aa_head_yaw_joint",
        "head_pitch_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_elbow_pitch_joint",
        "left_elbow_yaw_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_elbow_pitch_joint",
        "right_elbow_yaw_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
        "right_wrist_roll_joint",
        "waist_pitch_joint",
        "waist_roll_joint",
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
    )  # 定义策略控制哪些关节
    collision_body_names: tuple = (
        "trunk",
        "head_pitch_link",
        "left_elbow_pitch_link",
        "left_elbow_yaw_link",
        "left_wrist_pitch_link",
        "left_wrist_roll_link",
        "right_elbow_pitch_link",
        "right_elbow_yaw_link",
        "right_wrist_pitch_link",
        "right_wrist_roll_link",
        "waist_yaw_link",
        "left_hip_pitch_link",
        "left_hip_roll_link",
        "left_hip_yaw_link",
        "left_knee_pitch_link",
        "left_ankle_roll_link",
        "right_hip_pitch_link",
        "right_hip_roll_link",
        "right_hip_yaw_link",
        "right_knee_pitch_link",
        "right_ankle_roll_link",
    )  # 要检测接触/碰撞的刚体链接


@configclass
class SoccerBallCfg:
    radius_m: float = 0.11  # 足球半径
    mass_kg: float = 0.43  # 足球质量
    inertia_factor: float = 2.0 / 3.0  # 转动惯量系数，空心球 I = (2/3)mr²。
    initial_distance_range_m: tuple = (0.4, 1.0)  # 重置时球在机器人初始朝向坐标系中的前向位置采样范围
    initial_lateral_range_m: tuple = (
        0.0,
        0.0,
    )  # 重置时球在机器人初始朝向坐标系中的侧向位置采样范围，默认重置时足球在机器人正前方
    spawn_clearance_m: float = 0.02  # 生成足球时，在球底与地形原点高度之间预留的间隙，减少初始穿透
    ground_tolerance_m: float = 0.04  # 接球区域判断中的高度容差，用于判断球是否接近地面
    # PhysX 近似值，不是 MuJoCo solref / solimp 的等价转换。
    restitution: float = 0.65  # 球材质的默认回弹系数，影响碰撞之后的反弹
    restitution_range: tuple = (0.60, 0.70)  # DR 时球的随机回弹系数
    angular_damping: float = 0.02  # 角阻尼系数，用于衰减球的转动


@configclass
class SoccerPerceptionCfg:
    camera_model: str = "t2_angular"  # t2_angular / joga_pinhole (no rendered Camera sensor).
    # 来源：根目录 t2_kick_cfg.py:532--543，而非 Joga 的相机或通用深度相机预设。
    # 相对于 head_pitch_link；相机 +Z 前方，X 水平角，Y 垂直角。
    camera_body_name: str = "head_pitch_link"
    camera_offset_m: tuple = (0.08622, 0.0, 0.08288)
    camera_orientation_wxyz: tuple = (0.46229037, 0.0, 0.88672860, 0.0)
    camera_horizontal_fov_deg: float = 105.0
    camera_vertical_fov_deg: float = 94.0
    vision_fps: float = 50.0
    ball_angle_noise_scale: float = 0.05  # 两个角度独立均匀采样 [-0.05, 0.05] rad。
    camera_body_occlusion_x: float = 0.0  # 朝向系球位置 x 小于此值，判为身体遮挡。
    camera_body_occlusion_detect_prob: float = 0.1
    # t2_kick_env.py:396--399：无遮挡概率在 7--8 m 从 0.9 降到 0.675，之后保持。
    detection_probability: float = 0.9
    detection_distance_start_m: float = 7.0
    detection_distance_span_m: float = 1.0
    detection_probability_drop: float = 0.225


@configclass
class SoccerPamCfg:
    # Offline fitted model only. No random/untrained fallback.
    checkpoint_path: str | None = None
    retain_latency: bool = True  # Keep T2 visual latency even when play disables physical DR.
    allow_synthetic_checkpoint: bool = False  # Explicit opt-in for pipeline smoke tests only.


@configclass
class SoccerNoiseCfg:
    # 本体噪声沿用 T2 量级；Joga 未给出这些幅度。
    ang_vel_noise_rad_s: float = 0.2  # 机器人角速度噪声
    gravity_noise: float = 0.05  # 重力投影噪声，无量纲
    joint_pos_noise_rad: float = 0.01  # 受控关节位置噪声
    joint_vel_noise_rad_s: float = 0.5  # 受控关节速度噪声
    # 这里的噪声是均匀分布


@configclass
class SoccerDomainRandCfg:
    ball_delay_distribution: str = "normal"  # T2 normal delay / Joga discrete_uniform.
    ball_delay_resample_on_reset: bool = True
    # Joga 表 VI；长度单位为 m。
    torso_com_offset_m: tuple = ((-0.025, 0.025), (-0.025, 0.025), (-0.03, 0.03))  # 质心位置随机化，模拟质心位置偏差
    joint_encoder_bias_rad: tuple = (
        -0.015,
        0.015,
    )  # 各关节位置的固定偏置，每个环境、每个关节启动时独立采样。与上方的 Noise 不同，偏置选定之后不再变化，而 noise 是会逐帧变化的
    # T2 kick 视觉延迟：每回合采样，round(N(mean / step_dt, std / step_dt))，截断为 0--19 步。
    ball_delay_mean_ms: float = 60.0
    ball_delay_std_ms: float = 20.0
    ball_delay_max_steps: int = 19
    push_linear_velocity: tuple = ((-0.5, 0.5), (-0.5, 0.5), (-0.4, 0.4))
    push_angular_velocity: tuple = ((-0.52, 0.52), (-0.52, 0.52), (-0.78, 0.78))
    push_interval_s: tuple = (1.0, 3.0)  # 定时扰动。大小和时间间隔
    reset_xy_m: tuple = (-0.5, 0.5)  # 每次重置时机器人相对于环境原点的 xy 偏移
    reset_yaw_rad: tuple = (-3.141592653589793, 3.141592653589793)  # 每次重置时随机采样机器人的朝向
    # 表 VIII 可在 PhysX 中近似使用的滑动摩擦范围。
    foot_ground_friction: tuple = (0.3, 1.2)  # 每次重置时机器人脚部材质的静摩擦和动摩擦系数的采样范围
    ball_ground_friction: tuple = (0.5, 0.9)  # 每次重置时足球材质的静摩擦和动摩擦系数的采样范围
    material_buckets: int = 64  # 将材质参数范围离散为 64 档，在这 64 档中进行随机选择，以控制材质种类的数量


@configclass
class SoccerCommandsCfg:
    loft_penalty: float = 0.0


@configclass
class SoccerBaseEnvCfg:
    skill: str = MISSING
    device: str = "cuda:0"
    scene: SoccerSceneSettings = SoccerSceneSettings()
    robot: SoccerRobotCfg = SoccerRobotCfg()
    ball: SoccerBallCfg = SoccerBallCfg()
    perception: SoccerPerceptionCfg = SoccerPerceptionCfg()
    pam: SoccerPamCfg = SoccerPamCfg()
    noise: SoccerNoiseCfg = SoccerNoiseCfg()
    domain_rand: SoccerDomainRandCfg = SoccerDomainRandCfg()
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg())
    commands: SoccerCommandsCfg = MISSING
    curriculum: object = MISSING
    reward: object = MISSING
    domain_randomization: bool = True
    observation_noise: bool = True
    perception_mode: str = "dr"  # dr / ideal / pam; PAM requires an offline fitted checkpoint.
    curriculum_steps_per_iteration: int = 24


@configclass
class SoccerBaseAgentCfg(RslRlOnPolicyRunnerCfg):
    # Joga 表 IV；训练总轮数、seed、desired_kl 是显式适配值。
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 30000
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic",
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
        symmetry_cfg=None,
        rnd_cfg=None,
    )
    runner_class_name = "SoccerOnPolicyRunner"
    save_interval = 100
    logger = "tensorboard"
    wandb_project = "t2_soccer"  # Override with --log_project_name; use --logger wandb to enable.
