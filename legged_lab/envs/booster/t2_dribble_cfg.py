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


@configclass
class T2DribbleCommandsCfg(SoccerCommandsCfg):
    speed_range_m_s: tuple = (0.0, 2.0)  # 适配值；论文未给出完整范围。
    heading_range_rad: tuple = (-3.141592653589793, 3.141592653589793)
    standing_probability: float = 0.1


@configclass
class T2DribbleCurriculumCfg:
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


@configclass
class T2DribbleAgentCfg(SoccerBaseAgentCfg):
    experiment_name = "t2_soccer_dribble"
