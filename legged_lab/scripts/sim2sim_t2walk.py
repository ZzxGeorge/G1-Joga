import argparse
import glob
import os
import select
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch


T2_XML_PATH = "legged_lab/assets/booster_t2/T2_v1p2_31dof.xml"
NUM_ACTIONS = 23
NUM_OBS_PER_STEP = 80
HISTORY_LEN = 10
RPM2RADPS = 2.0 * np.pi / 60.0

POLICY_CONTROL_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_elbow_pitch_joint",
    "left_elbow_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_elbow_pitch_joint",
    "right_elbow_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

DEFAULT_JOINT_POS = {
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": -1.3,
    "right_shoulder_roll_joint": 1.3,
    "left_elbow_yaw_joint": -0.5,
    "right_elbow_yaw_joint": 0.5,
    "left_knee_pitch_joint": 0.05,
    "right_knee_pitch_joint": 0.05,
}

JOINT_ARMATURE = {
    "left_shoulder_pitch_joint": 0.017,
    "right_shoulder_pitch_joint": 0.017,
    "left_shoulder_roll_joint": 0.0137,
    "right_shoulder_roll_joint": 0.0137,
    "left_elbow_pitch_joint": 0.0137,
    "right_elbow_pitch_joint": 0.0137,
    "left_elbow_yaw_joint": 0.0137,
    "right_elbow_yaw_joint": 0.0137,
    "waist_pitch_joint": 0.0137 * 2.884254,
    "waist_roll_joint": 0.0137 * 3.825669,
    "waist_yaw_joint": 0.0281,
    "left_hip_pitch_joint": 0.0281,
    "right_hip_pitch_joint": 0.0281,
    "left_hip_roll_joint": 0.0281,
    "right_hip_roll_joint": 0.0281,
    "left_hip_yaw_joint": 0.0281,
    "right_hip_yaw_joint": 0.0281,
    "left_knee_pitch_joint": 0.0281,
    "right_knee_pitch_joint": 0.0281,
    "left_ankle_pitch_joint": 0.0137 * 2.620008,
    "right_ankle_pitch_joint": 0.0137 * 2.620008,
    "left_ankle_roll_joint": 0.0137 * 0.9734019,
    "right_ankle_roll_joint": 0.0137 * 0.9734019,
}

JOINT_EFFORT_LIMIT = {
    "left_shoulder_pitch_joint": 74.0,
    "right_shoulder_pitch_joint": 74.0,
    "left_shoulder_roll_joint": 60.0,
    "right_shoulder_roll_joint": 60.0,
    "left_elbow_pitch_joint": 60.0,
    "right_elbow_pitch_joint": 60.0,
    "left_elbow_yaw_joint": 60.0,
    "right_elbow_yaw_joint": 60.0,
    "waist_pitch_joint": 60.0 * 2.3,
    "waist_roll_joint": 60.0 * 2.4,
    "waist_yaw_joint": 135.0,
    "left_hip_pitch_joint": 135.0,
    "right_hip_pitch_joint": 135.0,
    "left_hip_roll_joint": 135.0,
    "right_hip_roll_joint": 135.0,
    "left_hip_yaw_joint": 135.0,
    "right_hip_yaw_joint": 135.0,
    "left_knee_pitch_joint": 135.0,
    "right_knee_pitch_joint": 135.0,
    "left_ankle_pitch_joint": 60.0,
    "right_ankle_pitch_joint": 60.0,
    "left_ankle_roll_joint": 20.0,
    "right_ankle_roll_joint": 20.0,
}

JOINT_VELOCITY_LIMIT = {
    "left_shoulder_pitch_joint": 224.0 * RPM2RADPS,
    "right_shoulder_pitch_joint": 224.0 * RPM2RADPS,
    "left_shoulder_roll_joint": 227.0 * RPM2RADPS,
    "right_shoulder_roll_joint": 227.0 * RPM2RADPS,
    "left_elbow_pitch_joint": 227.0 * RPM2RADPS,
    "right_elbow_pitch_joint": 227.0 * RPM2RADPS,
    "left_elbow_yaw_joint": 227.0 * RPM2RADPS,
    "right_elbow_yaw_joint": 227.0 * RPM2RADPS,
    "waist_pitch_joint": 227.0 * RPM2RADPS * 0.5,
    "waist_roll_joint": 227.0 * RPM2RADPS * 0.4,
    "waist_yaw_joint": 200.0 * RPM2RADPS,
    "left_hip_pitch_joint": 200.0 * RPM2RADPS,
    "right_hip_pitch_joint": 200.0 * RPM2RADPS,
    "left_hip_roll_joint": 200.0 * RPM2RADPS,
    "right_hip_roll_joint": 200.0 * RPM2RADPS,
    "left_hip_yaw_joint": 200.0 * RPM2RADPS,
    "right_hip_yaw_joint": 200.0 * RPM2RADPS,
    "left_knee_pitch_joint": 200.0 * RPM2RADPS,
    "right_knee_pitch_joint": 200.0 * RPM2RADPS,
    "left_ankle_pitch_joint": 227.0 * RPM2RADPS * 0.7,
    "right_ankle_pitch_joint": 227.0 * RPM2RADPS * 0.7,
    "left_ankle_roll_joint": 227.0 * RPM2RADPS,
    "right_ankle_roll_joint": 227.0 * RPM2RADPS,
}

JOINT_KNEE_POINT_VELOCITY = {
    "left_shoulder_pitch_joint": 110.0 * RPM2RADPS,
    "right_shoulder_pitch_joint": 110.0 * RPM2RADPS,
    "left_shoulder_roll_joint": 123.0 * RPM2RADPS,
    "right_shoulder_roll_joint": 123.0 * RPM2RADPS,
    "left_elbow_pitch_joint": 123.0 * RPM2RADPS,
    "right_elbow_pitch_joint": 123.0 * RPM2RADPS,
    "left_elbow_yaw_joint": 123.0 * RPM2RADPS,
    "right_elbow_yaw_joint": 123.0 * RPM2RADPS,
    "waist_pitch_joint": 123.0 * RPM2RADPS * 0.5,
    "waist_roll_joint": 123.0 * RPM2RADPS * 0.4,
    "waist_yaw_joint": 59.0 * RPM2RADPS,
    "left_hip_pitch_joint": 59.0 * RPM2RADPS,
    "right_hip_pitch_joint": 59.0 * RPM2RADPS,
    "left_hip_roll_joint": 59.0 * RPM2RADPS,
    "right_hip_roll_joint": 59.0 * RPM2RADPS,
    "left_hip_yaw_joint": 59.0 * RPM2RADPS,
    "right_hip_yaw_joint": 59.0 * RPM2RADPS,
    "left_knee_pitch_joint": 59.0 * RPM2RADPS,
    "right_knee_pitch_joint": 59.0 * RPM2RADPS,
    "left_ankle_pitch_joint": 123.0 * RPM2RADPS * 0.7,
    "right_ankle_pitch_joint": 123.0 * RPM2RADPS * 0.7,
    "left_ankle_roll_joint": 123.0 * RPM2RADPS,
    "right_ankle_roll_joint": 123.0 * RPM2RADPS,
}


def quat_rotate_inverse(q, v):
    q_w = q[-1]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * (q_w * 2.0)
    c = q_vec * (np.dot(q_vec, v) * 2.0)
    return a - b + c


def yaw_from_quat_xyzw(q):
    x, y, z, w = q
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_to_pi(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def find_policy_path(policy_path):
    if policy_path is not None:
        return policy_path

    possible_paths = glob.glob("logs/t2_walk/**/exported/exported_policy*.pt", recursive=True)
    possible_paths += glob.glob("logs/*t2*/**/exported/exported_policy*.pt", recursive=True)
    if not possible_paths:
        raise ValueError(
            "Could not auto-detect T2 policy path. Pass --policy_path or export a policy under "
            "logs/t2_walk/**/exported/exported_policy*.pt."
        )
    return max(possible_paths, key=os.path.getmtime)


def get_actuated_joint_names(model):
    joint_names = []
    for actuator_id in range(model.nu):
        actuator_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
        if actuator_name is None:
            raise RuntimeError(f"Actuator {actuator_id} has no name.")
        joint_names.append(actuator_name)
    return joint_names


def get_joint_arrays(model, data, joint_names):
    qpos = np.zeros(len(joint_names), dtype=np.float32)
    qvel = np.zeros(len(joint_names), dtype=np.float32)
    for i, joint_name in enumerate(joint_names):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise RuntimeError(f"Joint {joint_name} was not found in MuJoCo model.")
        qpos[i] = data.qpos[model.jnt_qposadr[joint_id]]
        qvel[i] = data.qvel[model.jnt_dofadr[joint_id]]
    return qpos, qvel


def set_joint_qpos(model, data, joint_names, joint_pos):
    for joint_name, pos in zip(joint_names, joint_pos):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        data.qpos[model.jnt_qposadr[joint_id]] = pos


def build_default_joint_pos(joint_names):
    return np.array([DEFAULT_JOINT_POS.get(name, 0.0) for name in joint_names], dtype=np.float32)


def build_pd_gains(joint_names, natural_freq_hz):
    omega = 2.0 * np.pi * natural_freq_hz
    stiffness = np.zeros(len(joint_names), dtype=np.float32)
    damping = np.zeros(len(joint_names), dtype=np.float32)
    for i, joint_name in enumerate(joint_names):
        if joint_name not in JOINT_ARMATURE:
            raise ValueError(f"PD gain of joint {joint_name} was not defined.")
        armature = JOINT_ARMATURE[joint_name]
        stiffness[i] = armature * omega**2
        damping[i] = 2.0 * armature * omega
    return stiffness, damping


def build_torque_speed_params(joint_names):
    effort_limit = np.zeros(len(joint_names), dtype=np.float32)
    velocity_limit = np.zeros(len(joint_names), dtype=np.float32)
    knee_point_velocity = np.zeros(len(joint_names), dtype=np.float32)
    for i, joint_name in enumerate(joint_names):
        if joint_name not in JOINT_EFFORT_LIMIT:
            raise ValueError(f"Effort limit of joint {joint_name} was not defined.")
        effort_limit[i] = JOINT_EFFORT_LIMIT[joint_name]
        velocity_limit[i] = JOINT_VELOCITY_LIMIT[joint_name]
        knee_point_velocity[i] = min(JOINT_KNEE_POINT_VELOCITY[joint_name], velocity_limit[i])
    return effort_limit, velocity_limit, knee_point_velocity


def clip_effort_with_torque_speed_curve(effort, joint_vel, effort_limit, velocity_limit, knee_point_velocity):
    joint_vel_abs = np.abs(joint_vel)
    denom = np.maximum(velocity_limit - knee_point_velocity, 1e-6)
    linear_limit = effort_limit * (velocity_limit - joint_vel_abs) / denom
    max_effort = np.clip(linear_limit, 0.0, effort_limit)
    max_effort = np.where(np.isfinite(velocity_limit) & (velocity_limit > 0.0), max_effort, effort_limit)
    return np.clip(effort, -max_effort, max_effort)


def build_name_mapping(source_names, target_names):
    source_index = {name: i for i, name in enumerate(source_names)}
    missing_names = [name for name in target_names if name not in source_index]
    if missing_names:
        raise RuntimeError(f"Missing joints in MuJoCo model: {missing_names}")
    return np.array([source_index[name] for name in target_names], dtype=np.int64)


def print_joint_order(label, joint_names):
    print(f"[INFO] {label}:")
    for i, joint_name in enumerate(joint_names):
        print(f"  {i:02d}: {joint_name}")


def parse_args():
    parser = argparse.ArgumentParser(description="MuJoCo sim2sim runner for the T2 walk policy.")
    parser.add_argument("--policy_path", type=str, default=None, help="Path to exported_policy*.pt.")
    parser.add_argument("--model_path", type=str, default=T2_XML_PATH, help="Path to T2 MuJoCo XML.")
    parser.add_argument("--sim_duration", type=float, default=100.0, help="Simulation duration in seconds.")
    parser.add_argument("--dt", type=float, default=0.005, help="MuJoCo simulation timestep.")
    parser.add_argument("--decimation", type=int, default=4, help="Policy control decimation.")
    parser.add_argument("--action_scale", type=float, default=0.25, help="T2 walk action scale.")
    parser.add_argument("--natural_freq_hz", type=float, default=10.0, help="PD natural frequency.")
    parser.add_argument("--smooth_factor", type=float, default=0.0, help="Action smoothing factor.")
    parser.add_argument("--init_height", type=float, default=1.05, help="Initial base height.")
    return parser.parse_args()


def main():
    args = parse_args()
    policy_path = find_policy_path(args.policy_path)

    print(f"[INFO] Model path: {args.model_path}")
    print(f"[INFO] Policy path: {policy_path}")
    print(f"[INFO] Actions: {NUM_ACTIONS}, obs per step: {NUM_OBS_PER_STEP}, history: {HISTORY_LEN}")
    print(f"[INFO] dt: {args.dt}, decimation: {args.decimation}, action scale: {args.action_scale}")

    policy = torch.jit.load(policy_path, map_location="cpu")
    policy.eval()

    model = mujoco.MjModel.from_xml_path(args.model_path)
    model.opt.timestep = args.dt
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    mujoco_joint_names = get_actuated_joint_names(model)
    if len(mujoco_joint_names) != NUM_ACTIONS:
        raise RuntimeError(f"T2 walk expects {NUM_ACTIONS} actuators, got {len(mujoco_joint_names)}.")

    mujoco_to_policy_idx = build_name_mapping(mujoco_joint_names, POLICY_CONTROL_JOINT_NAMES)
    policy_to_mujoco_idx = build_name_mapping(POLICY_CONTROL_JOINT_NAMES, mujoco_joint_names)

    default_mujoco_pos = build_default_joint_pos(mujoco_joint_names)
    default_policy_pos = default_mujoco_pos[mujoco_to_policy_idx]
    dof_stiffness, dof_damping = build_pd_gains(mujoco_joint_names, args.natural_freq_hz)
    effort_limit, velocity_limit, knee_point_velocity = build_torque_speed_params(mujoco_joint_names)

    print_joint_order("MuJoCo actuator order", mujoco_joint_names)
    print_joint_order("Policy control order", POLICY_CONTROL_JOINT_NAMES)

    data.qpos[0:3] = np.array([0.0, 0.0, args.init_height], dtype=np.float32)
    data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    set_joint_qpos(model, data, mujoco_joint_names, default_mujoco_pos)
    mujoco.mj_forward(model, data)

    actions = np.zeros(NUM_ACTIONS, dtype=np.float32)
    smoothed_actions = np.zeros(NUM_ACTIONS, dtype=np.float32)
    obs_history = np.zeros(NUM_OBS_PER_STEP * HISTORY_LEN, dtype=np.float32)
    dof_targets = default_mujoco_pos.copy()
    command = np.zeros(3, dtype=np.float32)
    last_command = np.zeros(3, dtype=np.float32)
    yaw_target = yaw_from_quat_xyzw(data.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32))
    it = 0
    sim_steps = int(args.sim_duration / args.dt)
    control_dt = args.dt * args.decimation

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.elevation = -20
        print("Set command (x, y, yaw): ", end="")

        while viewer.is_running():
            time_start = time.time()

            if select.select([sys.stdin], [], [], 0)[0]:
                try:
                    parts = sys.stdin.readline().strip().split()
                    if len(parts) != 3:
                        raise ValueError
                    command[:] = np.array([float(part) for part in parts], dtype=np.float32)
                    last_command[:] = command
                    yaw_target = yaw_from_quat_xyzw(data.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32))
                    print(
                        f"Updated command to: x={command[0]}, y={command[1]}, yaw={command[2]}\n"
                        "Set command (x, y, yaw): ",
                        end="",
                    )
                except ValueError:
                    print("Invalid input. Enter three numeric values.\nSet command (x, y, yaw): ", end="")

            dof_pos_mujoco, dof_vel_mujoco = get_joint_arrays(model, data, mujoco_joint_names)
            base_quat = data.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32)
            base_ang_vel = data.sensor("angular-velocity").data.astype(np.float32)
            base_yaw = yaw_from_quat_xyzw(base_quat)
            projected_gravity = quat_rotate_inverse(base_quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))

            if it % args.decimation == 0:
                yaw_target = wrap_to_pi(yaw_target + control_dt * command[2])
                if abs(command[2] - last_command[2]) > 0.01:
                    yaw_target = base_yaw
                if np.linalg.norm(command) < 0.01:
                    yaw_target = base_yaw
                last_command[:] = command

                obs = np.zeros(NUM_OBS_PER_STEP, dtype=np.float32)
                obs[0:3] = base_ang_vel
                obs[3:6] = projected_gravity
                obs[6:9] = command
                obs[9:32] = dof_pos_mujoco[mujoco_to_policy_idx] - default_policy_pos
                obs[32:55] = dof_vel_mujoco[mujoco_to_policy_idx]
                obs[55:78] = actions
                obs[78] = np.clip(wrap_to_pi(yaw_target - base_yaw), -0.5, 0.5)
                obs[79] = 10.0 if np.linalg.norm(command) >= 0.1 else 0.0

                obs_history = np.roll(obs_history, shift=-NUM_OBS_PER_STEP)
                obs_history[-NUM_OBS_PER_STEP:] = obs
                obs_history = np.clip(obs_history, -100.0, 100.0)

                with torch.no_grad():
                    policy_input = torch.tensor(obs_history, dtype=torch.float32).unsqueeze(0)
                    actions = policy(policy_input).detach().cpu().numpy().squeeze(0)
                actions = np.clip(actions, -100.0, 100.0).astype(np.float32)

            smoothed_actions = smoothed_actions * args.smooth_factor + actions * (1.0 - args.smooth_factor)
            target_policy_pos = default_policy_pos + args.action_scale * smoothed_actions
            dof_targets[:] = target_policy_pos[policy_to_mujoco_idx]

            computed_effort = dof_stiffness * (dof_targets - dof_pos_mujoco) - dof_damping * dof_vel_mujoco
            data.ctrl[:] = clip_effort_with_torque_speed_curve(
                computed_effort,
                dof_vel_mujoco,
                effort_limit,
                velocity_limit,
                knee_point_velocity,
            )

            mujoco.mj_step(model, data)
            viewer.cam.lookat[:] = data.qpos.astype(np.float32)[0:3]
            viewer.sync()

            time_end = time.time()
            time.sleep(max(0.0, args.dt - (time_end - time_start)))
            it += 1


if __name__ == "__main__":
    main()
