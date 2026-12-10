import os
import sys
import glob
import time
import select
import argparse
import numpy as np
import torch
import mujoco
import mujoco.viewer


def quat_rotate_inverse(q, v):
    q_w = q[-1]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * (q_w * 2.0)
    c = q_vec * (np.dot(q_vec, v) * 2.0)
    return a - b + c


def quat_to_rpy(quat):
    x, y, z, w = quat
    norm = np.sqrt(w**2 + x**2 + y**2 + z**2)
    w /= norm
    x /= norm
    y /= norm
    z /= norm
    roll = np.atan2(2 * (w * x + y * z), 1 - 2 * (x**2 + y**2))
    pitch = np.asin(2 * (w * y - x * z))
    yaw = np.atan2(2 * (w * z + x * y), 1 - 2 * (z**2 + y**2))
    return roll, pitch, yaw


def get_robot_preset(robot_type):
    """Get preset configuration for different robot types."""
    presets = {
        "k1": {
            "model_path": "legged_lab/assets/booster_k1/K1_serial.xml",
            "num_action": 20,
            "num_obs_per_step": 69,
            "actor_obs_history_length": 10,
            "init_pos": [0.0, 0.0, 0.6],
            "init_rot": [1.0, 0.0, 0.0, 0.0],  # w, x, y, z
            "default_joint_angles": {
                "Shoulder_Pitch": 0.2,
                "Left_Shoulder_Roll": -1.25,
                "Right_Shoulder_Roll": 1.25,
                "Left_Elbow_Yaw": -0.5,
                "Right_Elbow_Yaw": 0.5,
                "Hip_Pitch": -0.15,
                "Knee_Pitch": 0.3,
                "Ankle_Pitch": -0.15,
                "default": 0.0,
            },
            "stiffness": {
                "_Shoulder_": 20.0,
                "_Elbow_": 20.0,
                "_Hip_": 100.0,
                "_Knee_": 100.0,
                "_Ankle_": 50.0,
            },
            "damping": {
                "_Shoulder_": 2.0,
                "_Elbow_": 2.0,
                "_Hip_": 2.0,
                "_Knee_": 2.0,
                "_Ankle_": 1.0,
            },
            # fmt:off
            "mujoco_to_isaac_idx": [
                0, 4, 8, 14,
                1, 5, 9, 15,
                2, 6, 10, 16,
                3, 7, 11, 17,
                12, 18, 13, 19,
            ],
            "isaac_to_mujoco_idx": [
                0, 4, 8, 12,
                1, 5, 9, 13,
                2, 6, 10, 14, 16, 18,
                3, 7, 11, 15, 17, 19,
            ],
            # fmt:on
        },
        "k1_leg": {
            "model_path": "legged_lab/assets/booster_k1/K1_serial_leg.xml",
            "num_action": 12,  # 6 joints per leg * 2 legs
            "num_obs_per_step": 51,  # Adjusted for leg-only
            "actor_obs_history_length": 10,
            "init_pos": [0.0, 0.0, 0.6],
            "init_rot": [1.0, 0.0, 0.0, 0.0],
            "default_joint_angles": {
                "Hip_Pitch": -0.15,
                "Knee_Pitch": 0.3,
                "Ankle_Pitch": -0.15,
                "default": 0.0,
            },
            "stiffness": {
                "_Hip_": 100.0,
                "_Knee_": 100.0,
                "_Ankle_": 50.0,
            },
            "damping": {
                "_Hip_": 2.0,
                "_Knee_": 2.0,
                "_Ankle_": 1.0,
            },
            "mujoco_to_isaac_idx": list(range(12)),  # Placeholder, adjust based on actual mapping
            "isaac_to_mujoco_idx": list(range(12)),  # Placeholder, adjust based on actual mapping
        },
        "t1": {
            "model_path": "legged_lab/assets/booster_t1/T1_serial_collision.xml",
            "num_action": 21,
            "num_obs_per_step": 72,
            "actor_obs_history_length": 10,
            "init_pos": [0.0, 0.0, 0.7],
            "init_rot": [1.0, 0.0, 0.0, 0.0],
            "default_joint_angles": {
                "Shoulder_Pitch": 0.2,
                "Left_Shoulder_Roll": -1.3,
                "Right_Shoulder_Roll": 1.3,
                "Left_Elbow_Yaw": -0.5,
                "Right_Elbow_Yaw": 0.5,
                "Hip_Pitch": -0.2,
                "Knee_Pitch": 0.4,
                "Ankle_Pitch": -0.2,
                "Waist": 0.0,
                "default": 0.0,
            },
            "stiffness": {
                "_Shoulder_": 50.0,
                "_Elbow_": 50.0,
                "Waist": 200.0,
                "_Hip_": 200.0,
                "_Knee_": 200.0,
                "_Ankle_": 50.0,
            },
            "damping": {
                "_Shoulder_": 1.0,
                "_Elbow_": 1.0,
                "Waist": 5.0,
                "_Hip_": 5.0,
                "_Knee_": 5.0,
                "_Ankle_": 1.0,
            },
            # fmt:off
            "mujoco_to_isaac_idx": [
                0,  4,  8,  1, 5,  9, 15,  2, 6, 10, 16,  3, 7, 11, 17, 12, 18, 13, 19, 14, 20
            ],
            "isaac_to_mujoco_idx": [
                0,  3,  7, 11, 1,  4,  8, 12, 2, 5,  9, 13, 15, 17, 19, 6, 10, 14, 16, 18, 20
            ],
            # fmt:on
        },
        "t1p": {
            "model_path": "legged_lab/assets/booster_t1p/T1P_serial_25_v2.xml",
            "num_action": 21,  # Adjust if different
            "num_obs_per_step": 72,
            "actor_obs_history_length": 10,
            "init_pos": [0.0, 0.0, 0.7],
            "init_rot": [1.0, 0.0, 0.0, 0.0],
            "default_joint_angles": {
                "Shoulder_Pitch": 0.2,
                "Left_Shoulder_Roll": -1.3,
                "Right_Shoulder_Roll": 1.3,
                "Left_Elbow_Yaw": -0.5,
                "Right_Elbow_Yaw": 0.5,
                "Hip_Pitch": -0.2,
                "Knee_Pitch": 0.4,
                "Ankle_Pitch": -0.2,
                "default": 0.0,
            },
            "stiffness": {
                "_Shoulder_": 50.0,
                "_Elbow_": 50.0,
                "_Hip_": 200.0,
                "_Knee_": 200.0,
                "_Ankle_": 50.0,
            },
            "damping": {
                "_Shoulder_": 1.0,
                "_Elbow_": 1.0,
                "_Hip_": 5.0,
                "_Knee_": 5.0,
                "_Ankle_": 1.0,
            },
            "mujoco_to_isaac_idx": list(range(21)),  # Placeholder, adjust based on actual mapping
            "isaac_to_mujoco_idx": list(range(21)),  # Placeholder, adjust based on actual mapping
        },
    }
    return presets.get(robot_type.lower(), None)


def main():
    parser = argparse.ArgumentParser(description="Sim2Sim simulation with support for different robots.")
    parser.add_argument(
        "--robot_type",
        type=str,
        required=True,
        choices=["k1", "k1_leg", "t1", "t1p"],
        help="Robot type (k1, k1_leg, t1, t1p)",
    )
    parser.add_argument(
        "--policy_path",
        type=str,
        required=False,
        default=None,
        help="Path to the exported policy JIT model. If not specified, will try to auto-detect from robot type.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=False,
        default=None,
        help="Path to the MuJoCo XML model file. Overrides robot preset.",
    )
    parser.add_argument(
        "--num_action",
        type=int,
        required=False,
        default=None,
        help="Number of actions. Overrides robot preset.",
    )
    parser.add_argument(
        "--num_obs_per_step",
        type=int,
        required=False,
        default=None,
        help="Number of observations per step. Overrides robot preset.",
    )
    parser.add_argument(
        "--sim_duration",
        type=float,
        required=False,
        default=100.0,
        help="Simulation duration in seconds (default: 100.0)",
    )
    parser.add_argument(
        "--dt",
        type=float,
        required=False,
        default=0.005,
        help="Simulation timestep (default: 0.005)",
    )
    parser.add_argument(
        "--decimation",
        type=int,
        required=False,
        default=4,
        help="Control decimation factor (default: 4)",
    )
    parser.add_argument(
        "--action_scale",
        type=float,
        required=False,
        default=None,
        help="Action scaling factor. Overrides robot preset.",
    )
    parser.add_argument(
        "--smooth_factor",
        type=float,
        required=False,
        default=0.0,
        help="Action smoothing factor (default: 0.0)",
    )
    args = parser.parse_args()

    # Get robot preset
    robot_preset = get_robot_preset(args.robot_type)
    if robot_preset is None:
        raise ValueError(f"Unknown robot type: {args.robot_type}")

    # Use provided values or preset values
    policy_path = args.policy_path
    if policy_path is None:
        # Try to auto-detect policy path
        # Common pattern: logs/{robot_type}_walk/*/exported/exported_policy_{robot_type}.pt
        possible_paths = glob.glob(f"logs/*{args.robot_type}*/**/exported/exported_policy*.pt", recursive=True)
        if possible_paths:
            # Get the most recent one
            policy_path = max(possible_paths, key=os.path.getmtime)
            print(f"[INFO] Auto-detected policy path: {policy_path}")
        else:
            raise ValueError(
                f"Could not auto-detect policy path. Please specify --policy_path or ensure model exists at logs/*{args.robot_type}*/**/exported/exported_policy*.pt"
            )

    model_path = args.model_path if args.model_path is not None else robot_preset["model_path"]
    num_action = args.num_action if args.num_action is not None else robot_preset["num_action"]
    num_obs_per_step = args.num_obs_per_step if args.num_obs_per_step is not None else robot_preset["num_obs_per_step"]
    action_scale = args.action_scale if args.action_scale is not None else 0.25

    print(f"[INFO] Robot type: {args.robot_type}")
    print(f"[INFO] Model path: {model_path}")
    print(f"[INFO] Policy path: {policy_path}")
    print(f"[INFO] Number of actions: {num_action}")
    print(f"[INFO] Number of observations per step: {num_obs_per_step}")
    print(f"[INFO] Action scale: {action_scale}")

    # Load policy
    policy = torch.jit.load(policy_path, map_location="cpu")

    # Load MuJoCo model
    mj_model = mujoco.MjModel.from_xml_path(model_path)
    mj_model.opt.timestep = args.dt
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)

    # Setup default joint positions, stiffness, and damping
    default_dof_pos = np.zeros(mj_model.nu, dtype=np.float32)
    dof_stiffness = np.zeros(mj_model.nu, dtype=np.float32)
    dof_damping = np.zeros(mj_model.nu, dtype=np.float32)

    for i in range(mj_model.nu):
        # Set default joint positions
        found = False
        actuator_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        for name in robot_preset["default_joint_angles"].keys():
            if name in actuator_name:
                default_dof_pos[i] = robot_preset["default_joint_angles"][name]
                found = True
                break
        if not found:
            default_dof_pos[i] = robot_preset["default_joint_angles"]["default"]

        # Set stiffness and damping
        found = False
        for name in robot_preset["stiffness"].keys():
            if name in actuator_name:
                dof_stiffness[i] = robot_preset["stiffness"][name]
                dof_damping[i] = robot_preset["damping"][name]
                found = True
                break
        if not found:
            raise ValueError(f"PD gain of joint {actuator_name} were not defined")

    # Set initial state
    mj_data.qpos = np.concatenate(
        [
            np.array(robot_preset["init_pos"], dtype=np.float32),
            np.array(robot_preset["init_rot"], dtype=np.float32),
            default_dof_pos,
        ]
    )
    mujoco.mj_forward(mj_model, mj_data)

    # Initialize buffers
    actions = np.zeros(num_action, dtype=np.float32)
    smoothed_actions = np.zeros(num_action, dtype=np.float32)
    obs_history = np.zeros((num_obs_per_step * robot_preset["actor_obs_history_length"]), dtype=np.float32)
    dof_targets = np.zeros(default_dof_pos.shape, dtype=np.float32)
    lin_vel_x = 0.0
    lin_vel_y = 0.0
    ang_vel_yaw = 0.0
    it = 0

    # Get joint index mappings
    mujoco_to_isaac_idx = robot_preset["mujoco_to_isaac_idx"]
    isaac_to_mujoco_idx = robot_preset["isaac_to_mujoco_idx"]

    # Simulation loop
    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        viewer.cam.elevation = -20
        print(f"Set command (x, y, yaw): ", end="")
        while viewer.is_running():
            time_start = time.time()

            # Handle command input
            if select.select([sys.stdin], [], [], 0)[0]:
                try:
                    parts = sys.stdin.readline().strip().split()
                    if len(parts) == 3:
                        lin_vel_x, lin_vel_y, ang_vel_yaw = map(float, parts)
                        print(
                            f"Updated command to: x={lin_vel_x}, y={lin_vel_y}, yaw={ang_vel_yaw}\nSet command (x, y, yaw): ",
                            end="",
                        )
                    else:
                        raise ValueError
                except ValueError:
                    print("Invalid input. Enter three numeric values.\nSet command (x, y, yaw): ", end="")

            # Get current state
            dof_pos = mj_data.qpos.astype(np.float32)[7:]
            dof_vel = mj_data.qvel.astype(np.float32)[6:]
            base_quat = mj_data.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32)
            base_lin_vel = mj_data.sensor("linear-velocity").data.astype(np.float32)
            base_ang_vel = mj_data.sensor("angular-velocity").data.astype(np.float32)
            projected_gravity = quat_rotate_inverse(base_quat, np.array([0.0, 0.0, -1.0]))

            # Compute observations and actions at decimation rate
            if it % args.decimation == 0:
                obs = np.zeros(num_obs_per_step, dtype=np.float32)
                obs[0:3] = base_ang_vel
                obs[3:6] = projected_gravity
                obs[6] = lin_vel_x
                obs[7] = lin_vel_y
                obs[8] = ang_vel_yaw

                # Map joint positions and velocities
                # Structure: obs[9:9+num_actions] = joint_pos, obs[9+num_actions:9+2*num_actions] = joint_vel, obs[9+2*num_actions:9+3*num_actions] = actions
                if len(mujoco_to_isaac_idx) >= num_action:
                    obs[9 : 9 + num_action] = (dof_pos - default_dof_pos)[mujoco_to_isaac_idx[:num_action]]
                    obs[9 + num_action : 9 + 2 * num_action] = dof_vel[mujoco_to_isaac_idx[:num_action]]
                    obs[9 + 2 * num_action : 9 + 3 * num_action] = actions
                else:
                    # Fallback when mapping is shorter than num_action
                    obs[9 : 9 + len(mujoco_to_isaac_idx)] = dof_pos - default_dof_pos[mujoco_to_isaac_idx]
                    obs[9 + len(mujoco_to_isaac_idx) : 9 + 2 * len(mujoco_to_isaac_idx)] = dof_vel[mujoco_to_isaac_idx]
                    obs[9 + 2 * len(mujoco_to_isaac_idx) : 9 + 2 * len(mujoco_to_isaac_idx) + num_action] = actions[:num_action]

                # Update observation history
                obs_history = np.roll(obs_history, shift=-num_obs_per_step)
                obs_history[-num_obs_per_step:] = obs.copy()
                obs_history = np.clip(obs_history, -100.0, 100.0)

                # Get action from policy
                actions = policy(torch.tensor(obs_history, dtype=torch.float32)).detach().numpy().squeeze(0)
                actions[:] = np.clip(actions, -100.0, 100.0)

            # Smooth actions
            smoothed_actions = smoothed_actions * args.smooth_factor + actions * (1.0 - args.smooth_factor)

            # Compute target positions
            # isaac_to_mujoco_idx maps from Isaac action indices to MuJoCo actuator indices
            dof_targets[:] = default_dof_pos
            # Apply actions to all actuators using the mapping (isaac_to_mujoco_idx should have length num_action)
            if len(isaac_to_mujoco_idx) == num_action:
                dof_targets[:] += action_scale * smoothed_actions[isaac_to_mujoco_idx]
            elif len(isaac_to_mujoco_idx) > num_action:
                # Use first num_action elements if mapping is longer
                dof_targets[:] += action_scale * smoothed_actions[isaac_to_mujoco_idx[:num_action]]
            else:
                # If mapping is shorter, only apply to mapped indices
                for i, mujoco_idx in enumerate(isaac_to_mujoco_idx):
                    if i < num_action:
                        dof_targets[mujoco_idx] += action_scale * smoothed_actions[i]

            # Apply PD control
            mj_data.ctrl = np.clip(
                dof_stiffness * (dof_targets - dof_pos) - dof_damping * dof_vel,
                mj_model.actuator_ctrlrange[:, 0],
                mj_model.actuator_ctrlrange[:, 1],
            )

            # Step simulation
            mujoco.mj_step(mj_model, mj_data)
            viewer.cam.lookat[:] = mj_data.qpos.astype(np.float32)[0:3]
            viewer.sync()

            # Sleep to maintain real-time
            time_end = time.time()
            time.sleep(max(0, args.dt - (time_end - time_start)))
            it += 1


if __name__ == "__main__":
    main()
