"""Simulation-only Joga: G1 body + author's 2-DoF neck and analytic camera.

Intrinsics and kinematics are attributed in assets/unitree_g1/joga_reference.json.
No rendered camera or physical deployment calibration is required.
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
    model_name: str = "g1_29dof_rev_1_0_joga_neck_31dof"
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
    neck_joint_names: tuple = ("neck_revolute_1", "neck_revolute_2")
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
    camera_model: str = "joga_pinhole"
    camera_body_name: str = "neck_tilt_link"
    # The author's camera_joint relative to tilt_link; fixed camera frame merges into this body.
    # Paper camera axes: +X forward, +Y left, +Z up.
    camera_offset_m: tuple = (-0.00883897264, 0.0487498674, -0.0144588247)
    camera_orientation_wxyz: tuple = (
        2.597623701327737e-06,
        7.212489158422744e-07,
        -0.7071080798591057,
        -0.707105482506465,
    )
    # Official Joga demo: rectified / letterboxed detector stream, NOT OAK-1 W raw lens FOV.
    camera_image_width: int = 416
    camera_image_height: int = 416
    camera_fx: float = 249.496
    camera_fy: float = 249.371
    camera_cx: float = 206.358
    camera_cy: float = 206.038
    # For reporting only; visibility uses actual intrinsics and asymmetric image bounds.
    camera_horizontal_fov_deg: float = 79.6331896524522
    camera_vertical_fov_deg: float = 79.66081786081376
    vision_fps: float = 50.0
    # Geometry-only stage, pending PAM: no borrowed T2 error distribution.
    ball_angle_noise_scale: float = 0.0
    detection_probability: float = 1.0
    camera_body_occlusion_x: float = 0.0
    camera_body_occlusion_detect_prob: float = 1.0
    detection_distance_start_m: float = 7.0
    detection_distance_span_m: float = 1.0
    detection_probability_drop: float = 0.0


@configclass
class G1SoccerDomainRandCfg(SoccerDomainRandCfg):
    # Table VI: uniform {0,1,2} policy steps, sampled once per environment startup.
    ball_delay_distribution: str = "discrete_uniform"
    ball_delay_resample_on_reset: bool = False
    ball_delay_mean_ms: float = 0.0
    ball_delay_std_ms: float = 0.0
    ball_delay_max_steps: int = 2


@configclass
class G1SoccerBaseEnvCfg(SoccerBaseEnvCfg):
    scene: SoccerSceneSettings = SoccerSceneSettings(robot=G1_SOCCER_CFG)
    robot: G1SoccerRobotCfg = G1SoccerRobotCfg()
    perception: G1SoccerPerceptionCfg = G1SoccerPerceptionCfg()
    domain_rand: G1SoccerDomainRandCfg = G1SoccerDomainRandCfg()


@configclass
class G1SoccerBaseAgentCfg(SoccerBaseAgentCfg):
    wandb_project = "g1_soccer"
