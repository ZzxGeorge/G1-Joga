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
This file contains the configuration for the Booster T1 robot model used in Legged Lab.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from legged_lab.assets import ISAAC_ASSET_DIR

T1_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        asset_path=f"{ISAAC_ASSET_DIR}/booster_t1/T1_serial.urdf",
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
        pos=(0.0, 0.0, 0.70),
        joint_pos={
            ".*_Shoulder_Pitch": 0.2,
            "Left_Shoulder_Roll": -1.3,
            "Right_Shoulder_Roll": 1.3,
            "Left_Elbow_Yaw": -0.5, 
            "Right_Elbow_Yaw": 0.5,
            ".*_Hip_Pitch": -0.2,
            ".*_Knee_Pitch": 0.4,
            ".*_Ankle_Pitch": -0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_Shoulder_Pitch",
                ".*_Shoulder_Roll",
                ".*_Elbow_Pitch",
                ".*_Elbow_Yaw",
            ],
            effort_limit_sim={
                ".*_Shoulder_Pitch": 18.0,
                ".*_Shoulder_Roll": 18.0,
                ".*_Elbow_Pitch": 18.0,
                ".*_Elbow_Yaw": 18.0,
            },
            velocity_limit_sim={
                ".*_Shoulder_Pitch": 7.33,
                ".*_Shoulder_Roll": 7.33,
                ".*_Elbow_Pitch": 7.33,
                ".*_Elbow_Yaw": 7.33,
            },
            stiffness={
                ".*_Shoulder_Pitch": 50.,
                ".*_Shoulder_Roll": 50.,
                ".*_Elbow_Pitch": 50.,
                ".*_Elbow_Yaw": 50.,
            },
            damping={
                ".*_Shoulder_Pitch": 1.,
                ".*_Shoulder_Roll": 1.,
                ".*_Elbow_Pitch": 1.,
                ".*_Elbow_Yaw": 1.,
            },
            armature={
                ".*_Shoulder_Pitch": 0.0282528,
                ".*_Shoulder_Roll": 0.0282528,
                ".*_Elbow_Pitch": 0.0282528,
                ".*_Elbow_Yaw": 0.0282528,
            },
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["Waist"],
            effort_limit_sim=25.0,
            velocity_limit_sim=12.57,
            stiffness=200.,
            damping=5.,
            armature=0.0478125,
        ),
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_Hip_Pitch",
                ".*_Hip_Roll",
                ".*_Hip_Yaw",
                ".*_Knee_Pitch",
            ],
            effort_limit_sim={
                ".*_Hip_Pitch": 45.,
                ".*_Hip_Roll": 25.,
                ".*_Hip_Yaw": 25.,
                ".*_Knee_Pitch": 60.,
            },
            velocity_limit_sim={
                ".*_Hip_Pitch": 16.76,
                ".*_Hip_Roll": 12.57,
                ".*_Hip_Yaw": 12.57,
                ".*_Knee_Pitch": 12.57,
            },
            stiffness={
                ".*_Hip_Pitch": 200.,
                ".*_Hip_Roll": 200.,
                ".*_Hip_Yaw": 200.,
                ".*_Knee_Pitch": 200.,
            },
            damping={
                ".*_Hip_Pitch": 5.,
                ".*_Hip_Roll": 5.,
                ".*_Hip_Yaw": 5.,
                ".*_Knee_Pitch": 5.,
            },
            armature={
                ".*_Hip_Pitch": 0.0523908,
                ".*_Hip_Roll": 0.0478125,
                ".*_Hip_Yaw": 0.0478125,
                ".*_Knee_Pitch": 0.0636012,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_Ankle_Pitch", 
                ".*_Ankle_Roll"
            ],
            effort_limit_sim={
                ".*_Ankle_Pitch": 24.0,
                ".*_Ankle_Roll": 15.0,
            },
            velocity_limit_sim={
                ".*_Ankle_Pitch": 18.8,
                ".*_Ankle_Roll": 12.4,
            },
            stiffness=50,
            damping=1.0,
            armature={
                ".*_Ankle_Pitch": 0.0339552 * 2.0,
                ".*_Ankle_Roll": 0.0339552 * 0.65,
            }
        ),
    },
)
