"""Shared G1 hardware bindings; each skill keeps its own readable env/cfg files.

The supplied stock model has no actuated neck. Camera mounting comes from its
d435_joint; optical axes and FOV below are explicit simulation assumptions.
"""

from isaaclab.utils import configclass

from legged_lab.assets.unitree_g1 import G1_SOCCER_CFG
from legged_lab.assets.unitree_g1.robot_spec import COLLISION_BODY_NAMES, CONTROL_JOINT_NAMES
from legged_lab.envs.booster.soccer_base_cfg import (
    SoccerBaseAgentCfg,
    SoccerBaseEnvCfg,
    SoccerDomainRandCfg,
    SoccerPerceptionCfg,
    SoccerRobotCfg,
    SoccerSceneSettings,
)


@configclass
class G1SoccerRobotCfg(SoccerRobotCfg):
    model_name: str = "g1_29dof_rev_1_0"
    # The asset already selects G1SoccerPDActuator; do not overwrite it with T2's actuator.
    soccer_actuator_class: type | None = None
    pam_supported: bool = False
    history_length: int = 3
    action_scale: float = 0.25  # Initial angle offset scale; not tuned on G1 hardware.
    control_joint_names: tuple = CONTROL_JOINT_NAMES
    collision_body_names: tuple = COLLISION_BODY_NAMES
    torso_body_name: str = "torso_link"
    pelvis_body_name: str = "pelvis"
    termination_body_names: tuple = ("pelvis", "torso_link")  # Fixed head colliders merge into torso_link.
    neck_joint_names: tuple = ()
    waist_joint_names: tuple = ("waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint")
    pose_penalty_joint_patterns: tuple = (
        ".*_shoulder_.*",
        ".*_elbow_joint",
        ".*_wrist_.*",
        "waist_roll_joint",
        "waist_pitch_joint",
    )
    terminate_torso_height_m: float = 0.45  # Threshold on root/pelvis height; engineering starting value.
    foot_surface_offset_m: float = 0.035409145  # Lowest point of the supplied foot visual mesh.


@configclass
class G1SoccerPerceptionCfg(SoccerPerceptionCfg):
    camera_body_name: str = "torso_link"
    # d435_joint in the supplied URDF, relative to torso_link.
    camera_offset_m: tuple = (0.0576235, 0.01753, 0.42987)
    # URDF Ry(0.8307767239493009) composed with a ROS-body -> optical-axis convention.
    # Optical +Z forward, +X right, +Y down. This is NOT measured detector calibration.
    camera_orientation_wxyz: tuple = (0.25570718575, -0.65925248210, 0.65925248210, -0.25570718575)
    camera_horizontal_fov_deg: float = 90.0  # Simulation choice, NOT a D435 specification or paper value.
    camera_vertical_fov_deg: float = 60.0
    vision_fps: float = 50.0
    # Baseline DR assumptions, not fitted G1 hardware statistics.
    ball_angle_noise_scale: float = 0.05
    detection_probability: float = 0.9
    camera_body_occlusion_x: float = 0.0
    camera_body_occlusion_detect_prob: float = 0.1
    detection_distance_start_m: float = 7.0
    detection_distance_span_m: float = 1.0
    detection_probability_drop: float = 0.225


@configclass
class G1SoccerDomainRandCfg(SoccerDomainRandCfg):
    # Unmeasured G1 visual latency: no claim that T2's 60 +/- 20 ms applies.
    ball_delay_mean_ms: float = 0.0
    ball_delay_std_ms: float = 0.0
    ball_delay_max_steps: int = 19


@configclass
class G1SoccerBaseEnvCfg(SoccerBaseEnvCfg):
    scene: SoccerSceneSettings = SoccerSceneSettings(robot=G1_SOCCER_CFG)
    robot: G1SoccerRobotCfg = G1SoccerRobotCfg()
    perception: G1SoccerPerceptionCfg = G1SoccerPerceptionCfg()
    domain_rand: G1SoccerDomainRandCfg = G1SoccerDomainRandCfg()


@configclass
class G1SoccerBaseAgentCfg(SoccerBaseAgentCfg):
    wandb_project = "g1_soccer"
