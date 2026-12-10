import argparse
import pandas as pd
import numpy as np
import mujoco, mujoco.viewer
import time

MUJOCO_XML_PATH = "legged_lab/assets/booster_t2/T2_v1p2_31dof.xml"
MUJOCO_DT = 0.001

POS_SIZE = 3
ROT_SIZE = 4
JOINT_POS_SIZE = 23

ROOT_POS_START_IDX = 0
ROOT_POS_END_IDX = ROOT_POS_START_IDX + POS_SIZE
ROOT_ROT_START_IDX = ROOT_POS_END_IDX
ROOT_ROT_END_IDX = ROOT_ROT_START_IDX + ROT_SIZE
JOINT_POSE_START_IDX = ROOT_ROT_END_IDX
JOINT_POSE_END_IDX = JOINT_POSE_START_IDX + JOINT_POS_SIZE


def quat_rotate(q, v):
    q_w = q[-1]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * (q_w * 2.0)
    c = q_vec * (np.dot(q_vec, v) * 2.0)
    return a + b + c

def draw_trajectory(viewer, positions, color=[0, 1, 0, 1], width=0.002):
    viewer.user_scn.ngeom = 0

    for i in range(len(positions) - 1):
        mujoco.mjv_connector(
            viewer.user_scn.geoms[viewer.user_scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            width=width,
            from_=positions[i],
            to=positions[i + 1]
        )
        viewer.user_scn.geoms[viewer.user_scn.ngeom].rgba = color
        viewer.user_scn.ngeom += 1

def draw_sphere(viewer, position, radius=0.01, color=[1, 0, 0, 1]):
    # viewer.user_scn.ngeom = 0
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, help="Path to the motion file.")
    parser.add_argument("--fps", type=int, default=50, help="Frames per second.")
    parser.add_argument("--with_head", action="store_true", help="Whether raw data includes head joints which are not used in the simulation.")
    parser = parser.parse_args()

    motion_data = pd.read_csv(parser.path, header=None).to_numpy().astype(np.float32)

    torso_pos = motion_data[:, ROOT_POS_START_IDX:ROOT_POS_END_IDX]
    torso_quat = motion_data[:, ROOT_ROT_START_IDX:ROOT_ROT_END_IDX]
    if parser.with_head:
        joint_pos = motion_data[:, JOINT_POSE_START_IDX+2:JOINT_POSE_END_IDX+2]  
    else:
        joint_pos = motion_data[:, JOINT_POSE_START_IDX:JOINT_POSE_END_IDX]
    trajectory_len = motion_data.shape[0]

    for i in range(trajectory_len):
        torso_quat[i, :] = torso_quat[i, [3, 0, 1, 2]]  # w, x, y, z

    mj_model = mujoco.MjModel.from_xml_path(MUJOCO_XML_PATH)
    mj_model.opt.timestep = MUJOCO_DT
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        viewer.cam.elevation = -20
        it = 0
        while viewer.is_running():
            start_time = time.time()
            mj_data.qpos[:3] = torso_pos[it % trajectory_len]
            mj_data.qpos[3:7] = torso_quat[it % trajectory_len]
            mj_data.qpos[7:] = joint_pos[it % trajectory_len]
            mujoco.mj_forward(mj_model, mj_data)
            mujoco.mj_step(mj_model, mj_data)

            draw_trajectory(viewer, torso_pos[:it % trajectory_len + 1, :3], color=[0, 0, 1, 1], width=0.003)

            viewer.cam.lookat[:] = mj_data.qpos.astype(np.float32)[0:3]
            viewer.sync()
            end_time = time.time()
            time.sleep(max(1 / parser.fps - (end_time - start_time), 0))
            it += 1
