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
    # RewardManager 乘 step_dt；三个探索项内部除 step_dt，下面分别表示分/m、分/次、分/次。
    reward_weights: dict = {"approach_progress": 0.0, "first_valid_touch": 0.0, "fall": -5.0}


@configclass
class T2DribbleCurriculumCfg:
    # 显式选择阶段，不根据迭代数强行晋级。用指标确认后启动下一阶段并 --init_from。
    stage: str = "touch"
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
    full: T2DribbleStageCfg = T2DribbleStageCfg()
    touch_confirmation_s: float = 0.2  # 首次足部接触后保持安全姿态这么久才发奖金。
    max_touch_tilt_deg: float = 35.0
    touch_root_height_margin_m: float = 0.1
    # Joga 表 VII，节点单位是 PPO iteration。
    resampling_s: tuple = ((0, (7.0, 7.0)), (10000, (5.0, 7.0)), (14000, (3.0, 7.0)), (18000, (2.0, 8.0)))


@configclass
class T2DribbleEnvCfg(SoccerBaseEnvCfg):
    skill: str = "dribble"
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
        if name not in ("touch", "straight", "full"):
            raise ValueError("T2 dribble stage must be touch, straight or full.")
        self.curriculum.stage = name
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
        self.reward = T2DribbleRewardCfg()
        # 默认完整阶段关闭两项辅助奖励，保留跌倒惩罚。
        self.reward.approach_progress.weight = 0.0
        self.reward.first_valid_touch.weight = 0.0
        for term_name, weight in stage.reward_weights.items():
            getattr(self.reward, term_name).weight = weight


@configclass
class T2DribbleAgentCfg(SoccerBaseAgentCfg):
    experiment_name = "t2_soccer_dribble"
