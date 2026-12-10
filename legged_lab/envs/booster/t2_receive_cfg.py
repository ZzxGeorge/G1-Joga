"""T2 接球任务配置，按 Joga 附录表 IV-VII。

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
class T2ReceiveRewardCfg:
    # Joga 表 V。每个奖励函数直接在 legged_lab/mdp/soccer.py 中实现。
    ball_in_zone = RewTerm(func=mdp.ball_in_zone, weight=1.0)
    face_ball = RewTerm(func=mdp.face_ball, weight=0.5)
    ball_trapped = RewTerm(func=mdp.ball_trapped, weight=2.0)
    settle_progress = RewTerm(func=mdp.settle_progress, weight=2.0)
    side_foot_first_touch = RewTerm(func=mdp.side_foot_first_touch, weight=6.0)
    touch_velocity_kill = RewTerm(func=mdp.touch_velocity_kill, weight=1.5)
    near_foot = RewTerm(func=mdp.near_foot, weight=2.0)
    approach_loose_ball = RewTerm(func=mdp.approach_loose_ball, weight=1.0)
    stand_still = RewTerm(func=mdp.stand_still, weight=1.0)
    upright = RewTerm(func=mdp.upright, weight=1.0)
    pose = RewTerm(func=mdp.pose, weight=2.0)
    joint_position_limits = RewTerm(func=mdp.joint_position_limits, weight=-1.0)
    self_collisions = RewTerm(func=mdp.self_collisions, weight=-1.0)
    arm_ball_contact = RewTerm(func=mdp.arm_ball_contact, weight=-1.0)
    leg_ball_contact = RewTerm(func=mdp.leg_ball_contact, weight=-5.0)
    action_rate = RewTerm(func=mdp.action_rate, weight=-0.3)
    torso_angular_velocity = RewTerm(func=mdp.torso_angular_velocity, weight=-0.05)
    angular_momentum = RewTerm(func=mdp.angular_momentum, weight=-0.02)
    pelvis_height = RewTerm(func=mdp.pelvis_height, weight=-20.0)
    foot_on_ball = RewTerm(func=mdp.foot_on_ball, weight=-3.0)
    sole_contact = RewTerm(func=mdp.sole_contact, weight=-1.0)
    arm_waist_deviation = RewTerm(func=mdp.arm_waist_deviation, weight=-0.35)
    move_when_blind = RewTerm(func=mdp.move_when_blind, weight=-1.0)
    neck_rate = RewTerm(func=mdp.neck_rate, weight=-0.005)


@configclass
class T2ReceiveCommandsCfg(SoccerCommandsCfg):
    velocity: tuple = (0.0, 0.0, 0.0)  # 接球目标为使来球停下。


@configclass
class T2ReceiveCurriculumCfg:
    # Joga 表 VII，节点单位是 PPO iteration。
    distance_m: tuple = ((0, (1.5, 2.5)), (8000, (1.5, 3.0)), (14000, (1.5, 3.8)), (20000, (1.8, 5.0)))
    bearing_deg: tuple = ((0, 20.0), (8000, 30.0), (14000, 40.0), (20000, 45.0))
    lateral_offset_m: tuple = ((0, 0.1), (8000, 0.3), (14000, 0.48), (20000, 0.6))
    speed_m_s: tuple = ((0, (1.5, 2.8)), (8000, (2.0, 3.5)), (14000, (2.3, 4.5)), (20000, (2.6, 5.5)))
    settle_s: tuple = ((0, 0.5), (8000, 1.0), (14000, 1.5), (20000, 2.0))
    side_threshold: tuple = ((0, 0.0), (5000, 0.35), (10000, 0.55), (15000, 0.7))


@configclass
class T2ReceiveEnvCfg(SoccerBaseEnvCfg):
    skill: str = "receive"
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
        # 来球的位置和速度由本文件的 CurriculumCfg 及 T2ReceiveEnv 初始化。
    )
    commands: T2ReceiveCommandsCfg = T2ReceiveCommandsCfg()
    curriculum: T2ReceiveCurriculumCfg = T2ReceiveCurriculumCfg()
    reward = T2ReceiveRewardCfg()
    perception: SoccerPerceptionCfg = SoccerPerceptionCfg()
    noise: SoccerNoiseCfg = SoccerNoiseCfg()
    domain_rand: SoccerDomainRandCfg = SoccerDomainRandCfg()
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg())


@configclass
class T2ReceiveAgentCfg(SoccerBaseAgentCfg):
    experiment_name = "t2_soccer_receive"
