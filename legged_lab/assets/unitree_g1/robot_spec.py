"""G1 rev 1.0 plus the paper's two-axis Joga neck; no simulator imports.

Effort/velocity limits are from the supplied g1_29dof_rev_1_0.urdf.
Body PD gains, armature, initial pose and zero body command delay are engineering
starting values. The added neck uses the published Joga identified parameters.
"""

BODY_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

NECK_JOINT_NAMES = ("neck_revolute_1", "neck_revolute_2")
# Same order as the author's published 31-joint skill configuration.
CONTROL_JOINT_NAMES = BODY_JOINT_NAMES[:15] + NECK_JOINT_NAMES + BODY_JOINT_NAMES[15:]

# Author's g1_joga_neck.xml <contact>, pinned at 8a3a47d82d0054b9400f6183380930ab24d597fe.
# Full foot hulls overlap the knee-mounted brace even at the default pose.
# These grandparent/grandchild pairs are not covered by adjacent-link filtering.
SELF_COLLISION_EXCLUDED_BODY_PAIRS = (
    ("left_elbow_link", "left_wrist_pitch_link"),
    ("right_elbow_link", "right_wrist_pitch_link"),
    ("pelvis", "right_hip_roll_link"),
    ("pelvis", "left_hip_roll_link"),
    ("left_knee_link", "left_ankle_roll_link"),
    ("right_knee_link", "right_ankle_roll_link"),
)

# After fixed-joint merging: head/logo -> torso, pelvis_contour -> pelvis.
# Empty waist links and rubber-hand links without collisions are excluded.
COLLISION_BODY_NAMES = (
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)

DEFAULT_JOINT_POS = {name: 0.0 for name in CONTROL_JOINT_NAMES}
DEFAULT_JOINT_POS.update(
    {
        "left_hip_pitch_joint": -0.20,
        "right_hip_pitch_joint": -0.20,
        "left_knee_joint": 0.42,
        "right_knee_joint": 0.42,
        "left_ankle_pitch_joint": -0.22,
        "right_ankle_pitch_joint": -0.22,
        "left_shoulder_pitch_joint": 0.35,
        "right_shoulder_pitch_joint": 0.35,
        "left_shoulder_roll_joint": 0.16,
        "right_shoulder_roll_joint": -0.16,
        "left_elbow_joint": 0.8,
        "right_elbow_joint": 0.8,
        "neck_revolute_1": 0.0,
        "neck_revolute_2": 1.0,
    }
)

# Each group: expressions, effort [Nm], velocity [rad/s], Kp, Kd, armature [kg m^2].
MOTOR_GROUPS = {
    "hip_pitch_yaw": ([".*_hip_pitch_joint", ".*_hip_yaw_joint"], 88.0, 32.0, 100.0, 3.0, 0.01),
    "hip_roll_knee": ([".*_hip_roll_joint", ".*_knee_joint"], 139.0, 20.0, 150.0, 4.0, 0.01),
    "ankles": ([".*_ankle_pitch_joint", ".*_ankle_roll_joint"], 35.0, 30.0, 40.0, 2.0, 0.01),
    "waist_yaw": (["waist_yaw_joint"], 88.0, 32.0, 150.0, 4.0, 0.01),
    "waist_tilt": (["waist_roll_joint", "waist_pitch_joint"], 35.0, 30.0, 80.0, 2.0, 0.01),
    "arms": ([".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_roll_joint"], 25.0, 37.0, 40.0, 2.0, 0.001),
    "wrist_pitch_yaw": ([".*_wrist_pitch_joint", ".*_wrist_yaw_joint"], 5.0, 22.0, 10.0, 0.5, 0.001),
    # Kp/Kd from the official demo, matching Appendix D.2; armature from D.2.
    # Limits are for the paper's XC330-M288-T in the released neck URDF.
    "neck_yaw": (["neck_revolute_1"], 0.93, 8.48, 6.598042715801079, 0.15478643110593085, 0.00117),
    "neck_pitch": (["neck_revolute_2"], 0.93, 8.48, 5.9210751771615575, 0.1366540078891292, 0.00132),
}
