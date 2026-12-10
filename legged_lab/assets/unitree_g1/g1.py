"""G1 rev 1.0 + the author's Joga neck: 31 joints, geometric camera only.

The original G1 body and soccer foot hulls are retained; neck visuals are omitted.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg

from legged_lab.assets import ISAAC_ASSET_DIR

from .robot_spec import DEFAULT_JOINT_POS, MOTOR_GROUPS
from .soccer_actuator import G1SoccerPDActuatorCfg

G1_SOCCER_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=f"{ISAAC_ASSET_DIR}/unitree_g1/g1_31dof_joga.urdf",
        fix_base=False,
        root_link_name="pelvis",
        merge_fixed_joints=True,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.80),
        joint_pos=DEFAULT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        name: (DelayedPDActuatorCfg if name.startswith("neck_") else G1SoccerPDActuatorCfg)(
            joint_names_expr=expressions,
            effort_limit=effort,
            velocity_limit=velocity,
            effort_limit_sim=effort,
            velocity_limit_sim=velocity,
            stiffness=kp,
            damping=kd,
            armature=armature,
            min_delay=2 if name.startswith("neck_") else 0,  # Paper: 10 ms at dt=5 ms.
            max_delay=2 if name.startswith("neck_") else 0,
        )
        for name, (expressions, effort, velocity, kp, kd, armature) in MOTOR_GROUPS.items()
    },
)

# The author's receiving skill looks farther ahead with nominal pitch 0.38 rad.
G1_RECEIVE_CFG = G1_SOCCER_CFG.replace(
    init_state=G1_SOCCER_CFG.init_state.replace(joint_pos={**DEFAULT_JOINT_POS, "neck_revolute_2": 0.38})
)
