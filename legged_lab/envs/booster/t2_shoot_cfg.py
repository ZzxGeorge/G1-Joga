"""T2 射门任务配置，按 Joga 附录表 IV-VII。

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
class T2ShootRewardCfg:
    # Joga 表 V。每个奖励函数直接在 legged_lab/mdp/soccer.py 中实现。
    ball_exit_velocity = RewTerm(func=mdp.ball_exit_velocity, weight=15.0)
    ball_in_strike_zone = RewTerm(func=mdp.ball_in_strike_zone, weight=1.5)
    face_ball_prestrike = RewTerm(func=mdp.face_ball_prestrike, weight=1.0)
    stay_still_after_kick = RewTerm(func=mdp.stay_still_after_kick, weight=2.0)
    upright = RewTerm(func=mdp.upright, weight=1.0)
    pose = RewTerm(func=mdp.pose, weight=1.0)
    foot_clearance = RewTerm(func=mdp.foot_clearance, weight=-2.0)
    flat_orientation = RewTerm(func=mdp.flat_orientation, weight=-1.5)
    joint_position_limits = RewTerm(func=mdp.joint_position_limits, weight=-1.0)
    self_collisions = RewTerm(func=mdp.self_collisions, weight=-1.0)
    arm_ball_contact = RewTerm(func=mdp.arm_ball_contact, weight=-1.0)
    leg_ball_contact = RewTerm(func=mdp.leg_ball_contact, weight=-1.0)
    foot_swing_height = RewTerm(func=mdp.foot_swing_height, weight=-0.25)
    time_to_kick = RewTerm(func=mdp.time_to_kick, weight=-0.25)
    foot_slip = RewTerm(func=mdp.foot_slip, weight=-0.1)
    action_rate = RewTerm(func=mdp.action_rate, weight=-0.1)
    torso_angular_velocity = RewTerm(func=mdp.torso_angular_velocity, weight=-0.05)
    angular_momentum = RewTerm(func=mdp.angular_momentum, weight=-0.02)
    soft_landing = RewTerm(func=mdp.soft_landing, weight=-1e-05)


@configclass
class T2ShootCommandsCfg(SoccerCommandsCfg):
    heading_range_rad: tuple = (-1.5707963268, 1.5707963268)  # 适配值。
    loft_penalty: float = 0.0  # 传球/射门唯一的奖励差别。


@configclass
class T2ShootCurriculumCfg:
    # Joga 表 VII，节点单位是 PPO iteration。
    zone_weight: tuple = ((0, 1.5), (400, 1.0), (1200, 0.5))
    speed_m_s: tuple = (
        (0, (1.5, 2.5)),
        (2000, (2.0, 3.0)),
        (4000, (2.5, 4.0)),
        (6000, (3.0, 5.0)),
        (8000, (3.0, 6.0)),
        (10000, (4.0, 8.0)),
        (12000, (5.0, 10.0)),
        (14000, (6.0, 12.0)),
    )


@configclass
class T2ShootEnvCfg(SoccerBaseEnvCfg):
    skill: str = "shoot"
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
        initial_distance_range_m=(0.35, 0.65),
        initial_lateral_range_m=(-0.15, 0.15),
    )
    commands: T2ShootCommandsCfg = T2ShootCommandsCfg()
    curriculum: T2ShootCurriculumCfg = T2ShootCurriculumCfg()
    reward = T2ShootRewardCfg()
    perception: SoccerPerceptionCfg = SoccerPerceptionCfg()
    noise: SoccerNoiseCfg = SoccerNoiseCfg()
    domain_rand: SoccerDomainRandCfg = SoccerDomainRandCfg()
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg())


@configclass
class T2ShootAgentCfg(SoccerBaseAgentCfg):
    experiment_name = "t2_soccer_shoot"
