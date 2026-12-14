"""T2 运球任务配置，按 Joga 附录表 IV-VII。

阅读顺序：RewardCfg -> CommandsCfg -> CurriculumCfg -> EnvCfg -> AgentCfg。
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from legged_lab.assets.booster_t2 import T2_CFG
from legged_lab.envs.base.base_config import PhysxCfg, SimCfg
from legged_lab.envs.booster.soccer_base_cfg import (
    SoccerBallCfg,
    SoccerBaseAgentCfg,
    SoccerBaseEnvCfg,
    SoccerCommandsCfg,
    SoccerDomainRandCfg,
    SoccerNoiseCfg,
    SoccerPerceptionCfg,
    SoccerRobotCfg,
    SoccerSceneSettings,
)
from legged_lab.envs.booster.t2_walk_cfg import T2WalkAgentCfg, T2WalkFlatEnvCfg
from legged_lab.mdp import soccer as mdp
from legged_lab.mdp import t2_dribble as exploration
from legged_lab.terrains import SOCCER_TERRAINS_CFG


@configclass
class T2DribbleRewardCfg:
    # Joga 表 V。每个奖励函数直接在 legged_lab/mdp/soccer.py 中实现。
    ball_in_zone = RewTerm(
        func=mdp.ball_in_zone,
        weight=1.5,
    )  # 足球和 [0.2, 0, 0] 的距离差距，用于衡量足球是否还在机器人的控制范围内
    ball_velocity_match = RewTerm(
        func=mdp.ball_velocity_match,
        weight=2.0,
    )  # 球速是否满足给定速度命令值
    ball_velocity_along_command = RewTerm(
        func=mdp.ball_velocity_along_command,
        weight=1.5,
    )
    face_ball = RewTerm(
        func=mdp.face_ball,
        weight=1.0,
    )  # 机器人正对足球的程度
    upright = RewTerm(
        func=mdp.upright,
        weight=1.0,
    )  # 身体姿态竖直
    pose = RewTerm(
        func=mdp.pose,
        weight=1.0,
    )
    foot_clearance = RewTerm(
        func=mdp.foot_clearance,
        weight=-2.0,
    )  # 鼓励抬脚奖励
    joint_position_limits = RewTerm(
        func=mdp.joint_position_limits,
        weight=-1.0,
    )  # 关节超软限位
    self_collisions = RewTerm(
        func=mdp.self_collisions,
        weight=-1.0,
    )  # 自碰撞惩罚
    feet_too_close = RewTerm(
        func=mdp.feet_too_close,
        weight=-1.0,
    )  # 双脚距离过近
    foot_swing_height = RewTerm(
        func=mdp.foot_swing_height,
        weight=-0.25,
    )
    foot_slip = RewTerm(
        func=mdp.foot_slip,
        weight=-0.1,
    )  # 运动脚足底滑动
    action_rate = RewTerm(
        func=mdp.action_rate,
        weight=-0.1,
    )
    torso_angular_velocity = RewTerm(
        func=mdp.torso_angular_velocity,
        weight=-0.05,
    )  # 惩罚躯干晃动
    angular_momentum = RewTerm(
        func=mdp.angular_momentum,
        weight=-0.02,
    )
    soft_landing = RewTerm(
        func=mdp.soft_landing,
        weight=-1e-05,
    )  # 落地力度过大惩罚
    # T2 探索辅助项，不属于论文表 V；阶段设置在下方集中管理。
    approach_progress = RewTerm(func=exploration.approach_progress, weight=6.0)
    first_valid_touch = RewTerm(func=exploration.first_valid_touch, weight=2.0)
    fall = RewTerm(func=exploration.fall, weight=-5.0)
    # 下面的连续项按秒积分，落脚与再次触球按事件计分。旧课程默认关闭。
    robot_velocity_tracking = RewTerm(func=exploration.robot_velocity_tracking, weight=0.0)
    robot_forward = RewTerm(func=exploration.robot_forward, weight=0.0)
    heading_alignment = RewTerm(func=exploration.heading_alignment, weight=0.0)
    standstill = RewTerm(func=exploration.standstill, weight=0.0)
    valid_step = RewTerm(func=exploration.valid_step, weight=0.0)
    alternating_steps = RewTerm(func=exploration.alternating_steps, weight=0.0)
    chase_velocity = RewTerm(func=exploration.chase_velocity, weight=0.0)
    control_zone = RewTerm(func=exploration.control_zone, weight=0.0)
    controlled_velocity = RewTerm(func=exploration.controlled_velocity, weight=0.0)
    joint_progress = RewTerm(func=exploration.joint_progress, weight=0.0)
    repeat_touch = RewTerm(func=exploration.repeat_touch, weight=0.0)
    loose_ball = RewTerm(func=exploration.loose_ball, weight=0.0)


@configclass
class T2DribbleCommandsCfg(SoccerCommandsCfg):
    speed_range_m_s: tuple = (0.0, 2.0)  # 适配值；论文未给出完整范围。
    heading_range_rad: tuple = (-3.141592653589793, 3.141592653589793)
    standing_probability: float = 0.1


@configclass
class T2DribbleStageCfg:
    """完整盘带的默认设置。所有数值均为待云端验证的 T2 工程配置。"""

    ball_distance_m: tuple = (0.4, 1.0)  # 球心相对机器人初始朝向系的 x 坐标，不是脚球间隙。
    ball_lateral_m: tuple = (0.0, 0.0)
    speed_m_s: tuple = (0.0, 2.0)
    heading_rad: tuple = (-3.141592653589793, 3.141592653589793)
    standing_probability: float = 0.1
    resampling_s: tuple | None = None  # None 使用原论文的命令周期课程。
    episode_s: float = 20.0
    terrain_type: str = "generator"
    domain_randomization: bool = True
    observation_noise: bool = True
    pushes: bool = True
    lost_distance_m: float | None = 5.5
    rolling_probability: float = 0.0
    near_probability: float = 0.0
    rolling_distance_m: tuple | None = None
    rolling_speed_m_s: tuple = (0.2, 0.7)
    # 阶段内只扩展命令范围，跨阶段仍需手动指定。每项为 (迭代, (速度上限, 半角度数))。
    command_schedule: tuple = ()
    # RewardManager 乘 step_dt；三个探索项内部除 step_dt，下面分别表示分/m、分/次、分/次。
    reward_weights: dict = {"approach_progress": 0.0, "first_valid_touch": 0.0, "fall": -5.0}


@configclass
class T2DribbleCurriculumCfg:
    # 显式选择阶段，不根据迭代数强行晋级。用指标确认后启动下一阶段并 --init_from。
    stage: str = "walk"
    normalization_prior_samples: int = 1000000
    command_std_floor: float = 0.35
    ball_std_floor: float = 0.5
    velocity_sigma: float = 0.4
    ball_velocity_sigma: float = 0.45
    chase_target_m: float = 0.45
    chase_gain: float = 1.2
    chase_speed_limit: float = 1.2
    chase_min_speed: float = 0.35  # 追静止球时避免在接触前就因目标速度归零而停住
    near_distance_m: tuple = (0.4, 0.7)
    control_x_m: tuple = (0.35, 0.65)
    control_y_m: float = 0.25
    control_radius_m: float = 0.6
    control_decay_m: float = 0.4
    control_speed_gain: float = 0.12  # 快速命令下放宽前方控球空间
    velocity_smoothing_s: float = 0.25
    step_air_s: tuple = (0.09, 0.65)
    min_step_m: float = 0.06
    min_swing_height_m: float = 0.025
    touch_release_s: float = 0.08
    repeat_interval_s: float = 0.25
    repeat_robot_m: float = 0.12
    repeat_ball_m: float = 0.10
    walk: T2DribbleStageCfg = T2DribbleStageCfg(
        # 球放在身后，屏蔽球观测和丢球终止。walk 单独使用 t2_walk_cfg 的五组速度指令。
        ball_distance_m=(-3.0, -3.0),  # 球心相对于机器人根部的前向 x 坐标
        lost_distance_m=None,
        # 速度大小、方向、零速度采样概率和重采样间隔均来自 walk.commands，无迭代课程。
        reward_weights={},
    )
    chase: T2DribbleStageCfg = T2DribbleStageCfg(
        ball_distance_m=(0.8, 2.0),
        ball_lateral_m=(-0.20, 0.20),
        lost_distance_m=4.0,
        rolling_probability=0.40,
        rolling_distance_m=(0.7, 1.5),
        near_probability=0.25,
        speed_m_s=(0.4, 0.8),
        heading_rad=(-0.1745329252, 0.1745329252),
        standing_probability=0.0,
        resampling_s=(8.0, 12.0),
        episode_s=12.0,
        terrain_type="plane",
        domain_randomization=False,
        observation_noise=False,
        pushes=False,
        reward_weights={
            "chase_velocity": 3.0,
            "control_zone": 1.0,
            "approach_progress": 2.0,
            "first_valid_touch": 1.0,
            "face_ball": 0.5,
            "ball_velocity_along_command": 0.0,
            "valid_step": 0.08,
            "alternating_steps": 0.05,
            "upright": 0.7,
            "pose": 0.2,
            "foot_clearance": 0.0,
            "foot_swing_height": 0.0,
            "angular_momentum": 0.0,
            "action_rate": -0.02,
            "foot_slip": -0.15,
        },
    )
    carry: T2DribbleStageCfg = T2DribbleStageCfg(
        ball_distance_m=(0.4, 0.85),
        ball_lateral_m=(-0.1, 0.1),
        lost_distance_m=2.5,
        rolling_probability=0.30,
        speed_m_s=(0.4, 0.9),
        heading_rad=(-0.1745329252, 0.1745329252),
        standing_probability=0.0,
        resampling_s=(8.0, 12.0),
        episode_s=15.0,
        terrain_type="plane",
        domain_randomization=False,
        observation_noise=True,
        pushes=False,
        reward_weights={
            "controlled_velocity": 3.0,
            "joint_progress": 3.0,
            "chase_velocity": 1.5,
            "control_zone": 1.0,
            "ball_velocity_along_command": 1.0,
            "repeat_touch": 0.5,
            "first_valid_touch": 0.3,
            "face_ball": 0.3,
            "loose_ball": -0.6,
            "valid_step": 0.04,
            "alternating_steps": 0.03,
            "upright": 0.5,
            "pose": 0.2,
            "foot_clearance": -0.3,
            "foot_swing_height": -0.05,
            "angular_momentum": -0.003,
            "action_rate": -0.025,
            "foot_slip": -0.15,
        },
    )
    turn: T2DribbleStageCfg = T2DribbleStageCfg(
        ball_distance_m=(0.4, 0.9),
        ball_lateral_m=(-0.15, 0.15),
        lost_distance_m=3.0,
        rolling_probability=0.2,
        speed_m_s=(0.3, 1.2),
        heading_rad=(-0.5235987756, 0.5235987756),
        command_schedule=((0, (1.2, 30)), (1500, (1.2, 60)), (3000, (1.2, 90))),
        standing_probability=0.05,
        resampling_s=(5.0, 8.0),
        episode_s=18.0,
        terrain_type="plane",
        pushes=False,
        reward_weights={
            "controlled_velocity": 3.0,
            "joint_progress": 3.0,
            "chase_velocity": 0.8,
            "control_zone": 1.0,
            "ball_velocity_along_command": 1.0,
            "repeat_touch": 0.3,
            "face_ball": 0.4,
            "loose_ball": -0.6,
            "upright": 0.6,
            "pose": 0.3,
            "foot_clearance": -0.6,
            "foot_swing_height": -0.1,
            "angular_momentum": -0.006,
            "action_rate": -0.04,
            "foot_slip": -0.15,
        },
    )
    touch: T2DribbleStageCfg = T2DribbleStageCfg(
        ball_distance_m=(0.4, 0.55),
        ball_lateral_m=(-0.08, 0.08),
        speed_m_s=(0.2, 0.5),
        heading_rad=(-0.2617993878, 0.2617993878),  # 前向 ±15°。
        standing_probability=0.0,
        resampling_s=(8.0, 8.0),
        episode_s=8.0,
        terrain_type="plane",
        domain_randomization=False,
        observation_noise=False,
        pushes=False,
        reward_weights={
            "ball_in_zone": 0.1,
            "ball_velocity_match": 0.2,
            "ball_velocity_along_command": 0.2,
            "face_ball": 0.1,
            "upright": 0.5,
            "pose": 0.1,
            "foot_clearance": -0.5,
            "foot_swing_height": -0.1,
            "action_rate": -0.025,
            "approach_progress": 6.0,
            "first_valid_touch": 2.0,
            "fall": -5.0,
        },
    )
    straight: T2DribbleStageCfg = T2DribbleStageCfg(
        ball_distance_m=(0.4, 0.75),
        ball_lateral_m=(-0.1, 0.1),
        speed_m_s=(0.3, 1.0),
        heading_rad=(-0.5235987756, 0.5235987756),  # 前向 ±30°。
        standing_probability=0.05,
        resampling_s=(5.0, 7.0),
        episode_s=15.0,
        terrain_type="plane",
        pushes=False,
        reward_weights={
            "ball_in_zone": 0.5,
            "face_ball": 0.5,
            "pose": 0.25,
            "foot_clearance": -1.0,
            "action_rate": -0.05,
            "approach_progress": 1.0,
            "first_valid_touch": 0.5,
            "fall": -5.0,
        },
    )
    legacy_full: T2DribbleStageCfg = T2DribbleStageCfg()
    full: T2DribbleStageCfg = T2DribbleStageCfg(
        reward_weights={
            "controlled_velocity": 3.0,
            "joint_progress": 3.0,
            "chase_velocity": 0.4,
            "control_zone": 1.0,
            "ball_velocity_along_command": 1.0,
            "repeat_touch": 0.2,
            "face_ball": 0.5,
            "loose_ball": -0.5,
            "upright": 0.7,
            "pose": 0.4,
            "foot_clearance": -1.0,
            "foot_swing_height": -0.15,
            "angular_momentum": -0.01,
            "action_rate": -0.05,
            "foot_slip": -0.15,
        },
    )
    touch_confirmation_s: float = 0.2  # 首次足部接触后保持安全姿态这么久才发奖金。
    max_touch_tilt_deg: float = 35.0
    touch_root_height_margin_m: float = 0.1
    # Joga 表 VII，节点单位是 PPO iteration。
    resampling_s: tuple = ((0, (7.0, 7.0)), (10000, (5.0, 7.0)), (14000, (3.0, 7.0)), (18000, (2.0, 8.0)))


@configclass
class T2LocomotionAmpCfg:
    """仅训练使用。专家为 T2 的 23 关节走跑 TXT，策略始终控制 31 个关节。"""

    mode: str = "off"  # off / fixed / masked
    motion_dir: str = "legged_lab/envs/booster/datasets/motion_amp_expert_t2"
    # walk 使用全量专家及 MotionWeight。足球阶段仍按实测速率筛选连续帧。
    walk_patterns: tuple = ("*.txt",)
    soccer_patterns: tuple = ("*walk*.txt", "*run*.txt", "stand*.txt", "turn*.txt")
    soccer_speed_range: tuple = (0.15, 2.5)
    walk_preload: int = 0
    reward_coef: float = 0.4
    task_lerp: float = 0.7
    idle_fraction: float = 0.05
    # 专家手端是腕轴原点，按肘 yaw 链接坐标表示，不受策略的手腕关节影响。
    elbow_names: tuple = ("left_elbow_yaw_link", "right_elbow_yaw_link")
    hand_offsets: tuple = ((-0.00092228, 0.212, 0.0), (-0.00092228, -0.212, 0.0))
    near_m: float = 0.6
    far_m: float = 1.5
    near_weight: float = 0.1
    negative_threshold: float = 0.5
    contact_exclusion_s: float = 0.2
    style_per_s: float = 2.0  # 每秒最大风格偏差扣分，按 step_dt 积分一次
    hidden_dims: tuple = (512, 256)
    learning_rate: float = 0.0001
    grad_penalty: float = 10.0
    updates_per_rollout: int = 4
    batch_size: int = 2048
    min_samples: int = 256


@configclass
class T2SoccerWalkCfg:
    """只保存足球环境需要的步态选项，不引入旧任务的观测、里程计和动作索引。"""

    rsi_probability: float = 0.8
    rsi_lift_m: float = 0.05
    velocity_alpha: float = 0.1
    double_support_limit_s: float = 0.5
    move_threshold: float = 0.1
    yaw_limit_rad: float = 0.5
    commands: object = None
    reward_names: tuple = ()
    events: object = None
    position_offset: tuple = (0.0, 0.0)
    velocity_offset: tuple = (0.0, 0.0)
    root_velocity: tuple = ()


def apply_walk_cfg(cfg, source, agent):
    """从 t2_walk_cfg 的独立实例取值，保留足球的关节映射、三帧历史和归一化。"""
    walk = cfg.walk
    walk.commands = source.commands
    walk.commands.debug_vis = False
    walk.commands.asset_name = "robot"
    walk.yaw_limit_rad = source.robot.terminate_yaw_error
    walk.position_offset = source.reset_joint_position_offset_range
    walk.velocity_offset = source.reset_joint_velocity_range
    axes = ("x", "y", "z", "roll", "pitch", "yaw")
    walk.root_velocity = tuple(source.reset_root_velocity_range[k] for k in axes)
    # 启动事件复用旧步态的材质、增益和躯干质量。重置和推扰由足球环境统一执行。
    walk.events = source.domain_rand.events
    push = walk.events.push_robot
    cfg.domain_rand.push_interval_s = push.interval_range_s
    ranges = push.params["velocity_range"]
    cfg.domain_rand.push_linear_velocity = tuple(ranges[k] for k in axes[:3])
    cfg.domain_rand.push_angular_velocity = tuple(ranges[k] for k in axes[3:])
    walk.events.reset_base = walk.events.reset_robot_joints = walk.events.push_robot = None
    cfg.scene.num_envs = source.scene.num_envs
    cfg.scene.max_episode_length_s = source.scene.max_episode_length_s
    cfg.scene.terrain_type = source.scene.terrain_type
    cfg.scene.terrain_generator = source.scene.terrain_generator
    cfg.observation_noise = source.noise.add_noise
    cfg.curriculum.walk.resampling_s = walk.commands.resampling_time_range
    cfg.reward = source.reward
    walk.reward_names = tuple(vars(cfg.reward))
    # 两项旧函数依赖旧动作缓冲区及 reset_buf，改用当前控制步的等价状态。
    cfg.reward.action_rate_l2.func = mdp.action_rate
    cfg.reward.termination_penalty.func = exploration.walk_termination
    amp = cfg.locomotion_amp
    if agent.amp_transition_steps != 2:
        raise ValueError("T2 soccer AMP expects two adjacent frames.")
    amp.walk_preload = agent.amp_num_preload_transitions
    amp.reward_coef = agent.amp_reward_coef
    amp.task_lerp = agent.amp_task_reward_lerp
    amp.hidden_dims = tuple(agent.amp_discr_hidden_dims)
    amp.updates_per_rollout = agent.algorithm.num_learning_epochs * agent.algorithm.num_mini_batches


@configclass
class T2DribbleEnvCfg(SoccerBaseEnvCfg):
    skill: str = "dribble"
    mask_ball_observations: bool = False
    resample_after_reward: bool = True
    locomotion_amp: T2LocomotionAmpCfg = T2LocomotionAmpCfg()
    walk: T2SoccerWalkCfg = T2SoccerWalkCfg()
    scene: SoccerSceneSettings = SoccerSceneSettings(
        num_envs=16384,
        max_episode_length_s=20.0,
        env_spacing=12.0,
        robot=T2_CFG,
        terrain_type="generator",
        terrain_generator=SOCCER_TERRAINS_CFG,
    )
    robot: SoccerRobotCfg = SoccerRobotCfg(history_length=3, action_scale=0.25)
    ball: SoccerBallCfg = SoccerBallCfg(
        radius_m=0.11,
        mass_kg=0.43,
        initial_distance_range_m=(0.4, 1.0),
        initial_lateral_range_m=(0.0, 0.0),
    )
    commands: T2DribbleCommandsCfg = T2DribbleCommandsCfg()
    curriculum: T2DribbleCurriculumCfg = T2DribbleCurriculumCfg()
    reward = T2DribbleRewardCfg()
    perception: SoccerPerceptionCfg = SoccerPerceptionCfg()
    noise: SoccerNoiseCfg = SoccerNoiseCfg()
    domain_rand: SoccerDomainRandCfg = SoccerDomainRandCfg()
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg())

    def __post_init__(self):
        self.apply_training_stage()

    def apply_training_stage(self, stage_name=None):
        """每次从完整基线重建覆盖值，防止 touch 的参数泄漏到 full。"""
        name = stage_name or self.curriculum.stage
        if name not in ("walk", "chase", "carry", "turn", "full", "touch", "straight", "legacy_full"):
            raise ValueError(f"Unknown T2 dribble stage: {name}")
        self.curriculum.stage = name
        # 注册时默认实例化 walk。切到带球阶段时还原步态专属配置。
        self.domain_rand = SoccerDomainRandCfg()
        self.scene.num_envs = 16384
        self.locomotion_amp = T2LocomotionAmpCfg()
        self.walk = T2SoccerWalkCfg()
        self.mask_ball_observations = name == "walk"
        self.resample_after_reward = name not in ("touch", "straight", "legacy_full")
        stage = getattr(self.curriculum, name)
        self.ball.initial_distance_range_m = stage.ball_distance_m
        self.ball.initial_lateral_range_m = stage.ball_lateral_m
        self.commands.speed_range_m_s = stage.speed_m_s
        self.commands.heading_range_rad = stage.heading_rad
        self.commands.standing_probability = stage.standing_probability
        self.scene.max_episode_length_s = stage.episode_s
        self.scene.terrain_type = stage.terrain_type
        self.scene.terrain_generator = SOCCER_TERRAINS_CFG if stage.terrain_type == "generator" else None
        self.domain_randomization = stage.domain_randomization
        self.observation_noise = stage.observation_noise
        self.domain_rand.push_interval_s = SoccerDomainRandCfg().push_interval_s if stage.pushes else (1e6, 1e6)
        if name == "walk":
            apply_walk_cfg(self, T2WalkFlatEnvCfg(), T2WalkAgentCfg())
            return
        self.reward = T2DribbleRewardCfg()
        # 默认完整阶段关闭两项辅助奖励，保留跌倒惩罚。
        self.reward.approach_progress.weight = 0.0
        self.reward.first_valid_touch.weight = 0.0
        if name not in ("touch", "straight", "legacy_full"):
            # 新课程只用受控球速和合理控球区，避免额外叠加旧版无距离限制的速度收益。
            self.reward.ball_in_zone.weight = 0.0
            self.reward.ball_velocity_match.weight = 0.0
        for term_name, weight in stage.reward_weights.items():
            getattr(self.reward, term_name).weight = weight


@configclass
class T2DribbleAgentCfg(SoccerBaseAgentCfg):
    experiment_name = "t2_soccer_dribble"

    def apply_training_stage(self, stage):
        source = T2WalkAgentCfg() if stage == "walk" else SoccerBaseAgentCfg()
        self.num_steps_per_env = source.num_steps_per_env
        self.max_iterations = source.max_iterations
        self.save_interval = source.save_interval
        self.policy = source.policy
        self.algorithm = source.algorithm
        # 足球 Runner 已负责 AMP。沿用镜像损失权重，按 31 动作和三帧历史重新映射。
        self.algorithm.class_name = "PPO"
        if stage == "walk":
            self.algorithm.symmetry_cfg.data_augmentation_func = exploration.walk_symmetry
