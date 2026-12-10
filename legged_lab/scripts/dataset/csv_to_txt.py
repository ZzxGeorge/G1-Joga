import os
import time
import numpy as np
import pandas as pd
import mujoco
import torch
from mujoco import viewer

CSV_PATH = "legged_lab/envs/booster/datasets/t2_v1p2_20260315_cwh/csv"
MUJOCO_XML_PATH = "legged_lab/assets/booster_t2/T2_v1p2_31dof.xml"
VISUALIZE = False

FRAME_DT = 0.02
FRAME_FPS = 1.0 / FRAME_DT

MUJOCO_DT = 0.001


def draw_sphere(viewer, position, radius=0.01, color=[1, 0, 0, 1]):
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[viewer.user_scn.ngeom],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius, radius, radius],
        pos=position,
        mat=np.eye(3, dtype=np.float32).flatten(),
        rgba=color
    )
    viewer.user_scn.geoms[viewer.user_scn.ngeom].rgba = color
    viewer.user_scn.ngeom += 1


def quat_rotate_inverse(q, v):
    """
    q: xyzw
    v: (..., 3)
    """
    q_w = q[-1]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * (q_w * 2.0)
    c = q_vec * (np.dot(q_vec, v) * 2.0)
    return a - b + c


def copysign(a, b):
    a = torch.tensor(a, device=b.device, dtype=torch.float).repeat(b.shape[0])
    return torch.abs(a) * torch.sign(b)


def get_euler_xyz(q):
    """
    q: torch tensor, shape [N, 4], xyzw
    return: roll, pitch, yaw
    """
    qx, qy, qz, qw = 0, 1, 2, 3

    sinr_cosp = 2.0 * (q[:, qw] * q[:, qx] + q[:, qy] * q[:, qz])
    cosr_cosp = q[:, qw] * q[:, qw] - q[:, qx] * q[:, qx] - q[:, qy] * q[:, qy] + q[:, qz] * q[:, qz]
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (q[:, qw] * q[:, qy] - q[:, qz] * q[:, qx])
    pitch = torch.where(torch.abs(sinp) >= 1, copysign(np.pi / 2.0, sinp), torch.asin(sinp))

    siny_cosp = 2.0 * (q[:, qw] * q[:, qz] + q[:, qx] * q[:, qy])
    cosy_cosp = q[:, qw] * q[:, qw] + q[:, qx] * q[:, qx] - q[:, qy] * q[:, qy] - q[:, qz] * q[:, qz]
    yaw = torch.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def write_amp_file(txt_path, amp_obs):
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    with open(txt_path, "w") as f:
        f.write("{\n")
        f.write(f'"FrameDuration": {FRAME_DT},\n')
        f.write(f'"MotionWeight": 1.0,\n\n')
        f.write(f'"Frames":\n')
        f.write(f"[\n")
        num_frames = len(amp_obs)
        for i in range(num_frames):
            formatted = [f"{x:.5f}" for x in amp_obs[i].tolist()]
            formatted = ", ".join(formatted)
            if i == num_frames - 1:
                f.write(f"\t[{formatted}]\n")
            else:
                f.write(f"\t[{formatted}],\n")
        f.write(f"]\n")
        f.write("}\n")

def convert_csv_to_txt(csv_path, mj_model, visualize=False):
    motion_data = pd.read_csv(csv_path, header=None).to_numpy().astype(np.float32)

    torso_pos = motion_data[:, 0:3]
    torso_quat = motion_data[:, 3:7]
    joint_pos = motion_data[:, 7:30]
    trajectory_len = motion_data.shape[0]

    torso_quat_mujoco = np.zeros_like(torso_quat)
    for i in range(trajectory_len):
        torso_quat_mujoco[i, :] = torso_quat[i, [3, 0, 1, 2]]

    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)

    base_pos_all = np.zeros((trajectory_len, 3), dtype=np.float32)
    base_quat_all = np.zeros((trajectory_len, 4), dtype=np.float32)   # xyzw
    dof_pos_all = np.zeros((trajectory_len, joint_pos.shape[1]), dtype=np.float32)
    tar_ee_pos_local_all = np.zeros((trajectory_len, 12), dtype=np.float32)

    for i in range(trajectory_len):
        mj_data.qpos[:3] = torso_pos[i]
        mj_data.qpos[3:7] = torso_quat_mujoco[i]
        mj_data.qpos[7:] = joint_pos[i]
        mujoco.mj_forward(mj_model, mj_data)

        base_pos = mj_data.qpos[:3].astype(np.float32)
        base_quat_wxyz = mj_data.sensor("orientation").data.astype(np.float32)
        base_quat_xyzw = base_quat_wxyz[[1, 2, 3, 0]]
        dof_pos = mj_data.qpos[7:].astype(np.float32)

        tar_ee_pos_global = np.stack([
            mj_data.site("left_foot_end").xpos,
            mj_data.site("right_foot_end").xpos,
            mj_data.site("left_hand_end").xpos,
            mj_data.site("right_hand_end").xpos
        ]).astype(np.float32)

        tar_ee_pos_local = np.array([
            quat_rotate_inverse(base_quat_xyzw, tar_ee_pos_global[k] - base_pos)
            for k in range(len(tar_ee_pos_global))
        ], dtype=np.float32).reshape(-1)

        base_pos_all[i] = base_pos
        base_quat_all[i] = base_quat_xyzw
        dof_pos_all[i] = dof_pos
        tar_ee_pos_local_all[i] = tar_ee_pos_local

    lin_vel_global = np.zeros_like(base_pos_all, dtype=np.float32)
    lin_vel_local = np.zeros_like(base_pos_all, dtype=np.float32)

    ang_vel_global = np.zeros_like(base_pos_all, dtype=np.float32)
    ang_vel_local = np.zeros_like(base_pos_all, dtype=np.float32)

    dof_vel = np.zeros_like(dof_pos_all, dtype=np.float32)
    tar_ee_vel_local = np.zeros_like(tar_ee_pos_local_all, dtype=np.float32)

    for i in range(1, trajectory_len):
        lin_vel_global[i] = (base_pos_all[i] - base_pos_all[i - 1]) * FRAME_FPS

        q_last = torch.from_numpy(base_quat_all[i - 1]).unsqueeze(0)
        q_now = torch.from_numpy(base_quat_all[i]).unsqueeze(0)

        roll_last, pitch_last, yaw_last = [x.item() for x in get_euler_xyz(q_last)]
        roll_now, pitch_now, yaw_now = [x.item() for x in get_euler_xyz(q_now)]

        ang_vel_global[i] = np.array([
            ((roll_now  - roll_last  + np.pi) % (2 * np.pi) - np.pi) * FRAME_FPS,
            ((pitch_now - pitch_last + np.pi) % (2 * np.pi) - np.pi) * FRAME_FPS,
            ((yaw_now   - yaw_last   + np.pi) % (2 * np.pi) - np.pi) * FRAME_FPS,
        ], dtype=np.float32)

        dof_vel[i] = (dof_pos_all[i] - dof_pos_all[i - 1]) * FRAME_FPS

        tar_ee_vel_local[i] = (tar_ee_pos_local_all[i] - tar_ee_pos_local_all[i - 1]) * FRAME_FPS

    if trajectory_len > 1:
        lin_vel_global[0] = lin_vel_global[1]
        ang_vel_global[0] = ang_vel_global[1]
        dof_vel[0] = dof_vel[1]
        tar_ee_vel_local[0] = tar_ee_vel_local[1]

    for i in range(trajectory_len):
        lin_vel_local[i] = quat_rotate_inverse(base_quat_all[i], lin_vel_global[i])
        ang_vel_local[i] = quat_rotate_inverse(base_quat_all[i], ang_vel_global[i])

    amp_obs = []
    for i in range(trajectory_len):
        amp_obs.append(np.concatenate([
            base_pos_all[i],              # 3
            base_quat_all[i],             # 4
            dof_pos_all[i],               # 23
            tar_ee_pos_local_all[i],      # 12
            lin_vel_local[i],             # 3
            ang_vel_local[i],             # 3
            dof_vel[i],                   # 23
            tar_ee_vel_local[i],          # 12
        ]).astype(np.float32))

    if visualize:
        with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
            viewer.cam.elevation = -20
            it = 0
            while viewer.is_running():
                start_time = time.time()

                mj_data.qpos[:3] = torso_pos[it]
                mj_data.qpos[3:7] = torso_quat_mujoco[it]
                mj_data.qpos[7:] = joint_pos[it]
                mujoco.mj_forward(mj_model, mj_data)

                tar_ee_pos_global = np.stack([
                    mj_data.site("left_foot_end").xpos,
                    mj_data.site("right_foot_end").xpos,
                    mj_data.site("left_hand_end").xpos,
                    mj_data.site("right_hand_end").xpos
                ]).astype(np.float32)

                viewer.user_scn.ngeom = 0
                draw_sphere(viewer, tar_ee_pos_global[0], radius=0.02, color=[1, 0, 0, 1])
                draw_sphere(viewer, tar_ee_pos_global[1], radius=0.02, color=[1, 0, 0, 1])
                draw_sphere(viewer, tar_ee_pos_global[2], radius=0.02, color=[1, 0, 0, 1])
                draw_sphere(viewer, tar_ee_pos_global[3], radius=0.02, color=[1, 0, 0, 1])

                viewer.cam.lookat[:] = mj_data.qpos[:3]
                viewer.sync()

                end_time = time.time()
                time.sleep(max(FRAME_DT - (end_time - start_time), 0.0))

                it += 1
                if it >= trajectory_len:
                    break

    txt_path = csv_path.replace(".csv", ".txt")
    write_amp_file(txt_path, amp_obs)
    return txt_path


if __name__ == "__main__":
    mj_model = mujoco.MjModel.from_xml_path(MUJOCO_XML_PATH)
    mj_model.opt.timestep = MUJOCO_DT

    if os.path.isdir(CSV_PATH):
        csv_paths = [
            os.path.join(CSV_PATH, file_name)
            for file_name in sorted(os.listdir(CSV_PATH))
            if file_name.endswith(".csv")
        ]
    else:
        csv_paths = [CSV_PATH]

    for csv_path in csv_paths:
        txt_path = convert_csv_to_txt(csv_path, mj_model, visualize=VISUALIZE)
        print(f"Converted {csv_path} -> {txt_path}")
