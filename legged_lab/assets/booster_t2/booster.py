# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


"""Configuration for Booster robots.
This file contains the configuration for the Booster T2 robot model used in Legged Lab.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from legged_lab.assets import ISAAC_ASSET_DIR
from legged_lab.assets.booster_t2 import actuator
from legged_lab.assets.booster_t2.actuator import BoosterDelayedPDActuatorCfg

T2_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        asset_path=f"{ISAAC_ASSET_DIR}/booster_t2/T2_v1p2_31dof.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.05),
        joint_pos={
            ".*_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": -1.3,
            "right_shoulder_roll_joint": 1.3,
            "left_elbow_yaw_joint": -0.5, 
            "right_elbow_yaw_joint": 0.5,
            ".*_knee_pitch_joint": 0.05,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "head": BoosterDelayedPDActuatorCfg(
            max_delay=0,
            min_delay=0,
            joint_names_expr=[
                "aa_head_yaw_joint",
                "head_pitch_joint",
            ],
            booster_joint_cfgs={
                "aa_head_yaw_joint": actuator.BoosterJointB4522_35(),
                "head_pitch_joint": actuator.BoosterJointB4522_35(),
            },
        ),
        "arms": BoosterDelayedPDActuatorCfg(
            max_delay=8,
            min_delay=0,
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_elbow_pitch_joint",
                ".*_elbow_yaw_joint",
            ],
            booster_joint_cfgs={
                ".*_shoulder_pitch_joint": actuator.BoosterJointB6030_24(),
                ".*_shoulder_roll_joint": actuator.BoosterJointB6025_24(),
                ".*_elbow_pitch_joint": actuator.BoosterJointB6025_24(),
                ".*_elbow_yaw_joint": actuator.BoosterJointB6025_24(),
            },
        ),
        "wrists": BoosterDelayedPDActuatorCfg(
            max_delay=0,
            min_delay=0,
            joint_names_expr=[
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
                ".*_wrist_roll_joint",
            ],
            booster_joint_cfgs={
                ".*_wrist_pitch_joint": actuator.BoosterJointB4522_35(),
                ".*_wrist_yaw_joint": actuator.BoosterJointB4522_35(),
                ".*_wrist_roll_joint": actuator.BoosterJointB4522_35(),
            },
        ),
        "waist": BoosterDelayedPDActuatorCfg(
            max_delay=12,
            min_delay=0,
            joint_names_expr=[
                "waist_pitch_joint",
                "waist_roll_joint",
                "waist_yaw_joint",
            ],
            booster_joint_cfgs={
                "waist_pitch_joint": actuator.BoosterJointB6025_waist_pitch(),
                "waist_roll_joint": actuator.BoosterJointB6025_waist_roll(),
                "waist_yaw_joint": actuator.BoosterJointB7629_22(),
            },
        ),
        "legs": BoosterDelayedPDActuatorCfg(
            max_delay=8,
            min_delay=0,
            joint_names_expr=[
                ".*_hip_pitch_joint",
                ".*_hip_roll_joint",
                ".*_hip_yaw_joint",
                ".*_knee_pitch_joint",
            ],
            booster_joint_cfgs={
                ".*_hip_pitch_joint": actuator.BoosterJointB7629_22(),
                ".*_hip_roll_joint": actuator.BoosterJointB7629_22(),
                ".*_hip_yaw_joint": actuator.BoosterJointB7629_22(),
                ".*_knee_pitch_joint": actuator.BoosterJointB7629_22(),
            },
        ),
        "feet": BoosterDelayedPDActuatorCfg(
            max_delay=12,
            min_delay=0,
            joint_names_expr=[
                ".*_ankle_pitch_joint", 
                ".*_ankle_roll_joint"
            ],
            booster_joint_cfgs={
                ".*_ankle_pitch_joint": actuator.BoosterJointB6025_ankle_pitch(),
                ".*_ankle_roll_joint": actuator.BoosterJointB6025_ankle_roll(),
            },
        ),
    },
)
