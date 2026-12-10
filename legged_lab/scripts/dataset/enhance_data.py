import argparse
import json
import numpy as np
import mujoco, mujoco.viewer
import time

MUJOCO_XML_PATH = "legged_lab/assets/booster_t2/T2_v1p2_31dof.xml"
MUJOCO_DT = 0.001

POS_SIZE = 3
ROT_SIZE = 4
JOINT_POS_SIZE = 23
TAR_TOE_POS_LOCAL_SIZE = 12
LINEAR_VEL_SIZE = 3
ANGULAR_VEL_SIZE = 3
JOINT_VEL_SIZE = 23
TAR_TOE_VEL_LOCAL_SIZE = 12

ROOT_POS_START_IDX = 0
ROOT_POS_END_IDX = ROOT_POS_START_IDX + POS_SIZE
ROOT_ROT_START_IDX = ROOT_POS_END_IDX
ROOT_ROT_END_IDX = ROOT_ROT_START_IDX + ROT_SIZE
JOINT_POSE_START_IDX = ROOT_ROT_END_IDX
JOINT_POSE_END_IDX = JOINT_POSE_START_IDX + JOINT_POS_SIZE
TAR_TOE_POS_LOCAL_START_IDX = JOINT_POSE_END_IDX
TAR_TOE_POS_LOCAL_END_IDX = TAR_TOE_POS_LOCAL_START_IDX + TAR_TOE_POS_LOCAL_SIZE
LINEAR_VEL_START_IDX = TAR_TOE_POS_LOCAL_END_IDX
LINEAR_VEL_END_IDX = LINEAR_VEL_START_IDX + LINEAR_VEL_SIZE
ANGULAR_VEL_START_IDX = LINEAR_VEL_END_IDX
ANGULAR_VEL_END_IDX = ANGULAR_VEL_START_IDX + ANGULAR_VEL_SIZE
JOINT_VEL_START_IDX = ANGULAR_VEL_END_IDX
JOINT_VEL_END_IDX = JOINT_VEL_START_IDX + JOINT_VEL_SIZE
TAR_TOE_VEL_LOCAL_START_IDX = JOINT_VEL_END_IDX
TAR_TOE_VEL_LOCAL_END_IDX = TAR_TOE_VEL_LOCAL_START_IDX + TAR_TOE_VEL_LOCAL_SIZE

T2_JOINT_MIRROR_INDICES = np.array([4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 17, 18, 19, 20, 21, 22, 11, 12, 13, 14, 15, 16], dtype=np.int64)
T2_JOINT_MIRROR_SIGNS = np.ones(JOINT_POS_SIZE, dtype=np.float32)
T2_JOINT_MIRROR_SIGNS[[1, 3, 5, 7, 9, 10, 12, 13, 16, 18, 19, 22]] = -1.0
T2_EE_MIRROR_INDICES = np.array([1, 0, 3, 2], dtype=np.int64)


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

def mirror_joints(joint_data):
    return joint_data[:, T2_JOINT_MIRROR_INDICES] * T2_JOINT_MIRROR_SIGNS

def mirror_quat_left_right(quat):
    mirrored_quat = quat.copy()
    mirrored_quat[:, [0, 2]] *= -1.0
    mirrored_quat /= np.linalg.norm(mirrored_quat, axis=1, keepdims=True)
    return mirrored_quat

def mirror_local_end_effectors(local_data):
    mirrored_local_data = local_data.reshape(-1, 4, 3)[:, T2_EE_MIRROR_INDICES, :].copy()
    mirrored_local_data[:, :, 1] *= -1.0
    return mirrored_local_data.reshape(local_data.shape)

def write_enhanced_motion_to_json(output_path, motion_json, enhanced_data):
    enhanced_motion_json = motion_json.copy()
    enhanced_motion_json["Frames"] = np.round(enhanced_data, 4).tolist()
    json_str = json.dumps(enhanced_motion_json, indent=4, separators=(",", ": "), sort_keys=False)
    json_str = json_str.replace('"Frames": [\n', '\n    "Frames":\n    [\n')
    json_str = json_str.replace('\n        ]', ']')
    json_str = json_str.replace('\n            ', ' ')
    with open(output_path, "w") as f:
        f.write(json_str)
    print(f"Enhanced motion data written to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True, help="Path to the motion file.")
    parser.add_argument("--speedup", type=float, default=1.0, help="Speedup factor for original motion (Negative for reverse).")
    parser.add_argument("--mirror", action="store_true", help="Whether to mirror the motion data.")
    parser.add_argument("--save_enhanced", action="store_true", help="Whether to save the enhanced motion data.")
    parser.add_argument("--no_viewer", action="store_true", help="Skip MuJoCo viewer after processing.")
    parser = parser.parse_args()

    with open(parser.path, "r") as f:
        motion_json = json.load(f)
        motion_duration = motion_json["FrameDuration"]
        motion_data = np.array(motion_json["Frames"])

    # original data extraction
    torso_pos = motion_data[:, ROOT_POS_START_IDX:ROOT_POS_END_IDX]
    torso_quat = motion_data[:, ROOT_ROT_START_IDX:ROOT_ROT_END_IDX] # xyzw
    joint_pos = motion_data[:, JOINT_POSE_START_IDX:JOINT_POSE_END_IDX]
    target_ee_pos_local = motion_data[:, TAR_TOE_POS_LOCAL_START_IDX:TAR_TOE_POS_LOCAL_END_IDX]
    torso_lin_vel_local = motion_data[:, LINEAR_VEL_START_IDX:LINEAR_VEL_END_IDX]
    torso_ang_vel = motion_data[:, ANGULAR_VEL_START_IDX:ANGULAR_VEL_END_IDX]
    joint_vel = motion_data[:, JOINT_VEL_START_IDX:JOINT_VEL_END_IDX]
    target_ee_vel_local = motion_data[:, TAR_TOE_VEL_LOCAL_START_IDX:TAR_TOE_VEL_LOCAL_END_IDX]
    trajectory_len = motion_data.shape[0]

    if parser.speedup != 1.0:
        # speedup data process
        torso_lin_vel_local *= parser.speedup
        torso_ang_vel *= parser.speedup
        joint_vel *= parser.speedup
        target_ee_vel_local *= parser.speedup
        if parser.speedup < 0.0:
            torso_pos = torso_pos[::-1, :]
            torso_quat = torso_quat[::-1, :]
            joint_pos = joint_pos[::-1, :]
            target_ee_pos_local = target_ee_pos_local[::-1, :]
            torso_lin_vel_local = torso_lin_vel_local[::-1, :]
            torso_ang_vel = torso_ang_vel[::-1, :]
            joint_vel = joint_vel[::-1, :]
            target_ee_vel_local = target_ee_vel_local[::-1, :]

    if parser.mirror:
        # mirror data process (left-right mirror along the XZ plane)
        torso_pos[:, 1] = -torso_pos[:, 1]
        torso_quat = mirror_quat_left_right(torso_quat)
        joint_pos = mirror_joints(joint_pos)
        target_ee_pos_local = mirror_local_end_effectors(target_ee_pos_local)
        torso_lin_vel_local[:, 1] = -torso_lin_vel_local[:, 1]
        torso_ang_vel[:, 0] = -torso_ang_vel[:, 0]
        torso_ang_vel[:, 2] = -torso_ang_vel[:, 2]
        joint_vel = mirror_joints(joint_vel)
        target_ee_vel_local = mirror_local_end_effectors(target_ee_vel_local)

    # for display
    torso_lin_vel_global = np.zeros_like(torso_lin_vel_local)
    target_ee_pos_global = np.zeros_like(target_ee_pos_local)
    for i in range(trajectory_len):
        torso_lin_vel_global[i] = quat_rotate(torso_quat[i], torso_lin_vel_local[i])
        for j in range(4):
            target_ee_pos_global[i, j*3:(j+1)*3] = quat_rotate(torso_quat[i], target_ee_pos_local[i, j*3:(j+1)*3]) + torso_pos[i]
        torso_quat[i, :] = torso_quat[i, [3, 0, 1, 2]]  # w, x, y, z

    if parser.save_enhanced:
        # write to file
        enhanced_data = np.concatenate(
            [
                torso_pos,
                torso_quat[:, [1, 2, 3, 0]],
                joint_pos,
                target_ee_pos_local,
                torso_lin_vel_local,
                torso_ang_vel,
                joint_vel,
                target_ee_vel_local
            ], axis=1
        )
        output_path = parser.path
        if parser.speedup != 1.0:
            motion_json["FrameDuration"] = motion_duration / np.abs(parser.speedup)
            output_path = parser.path.replace(".txt", f"_speedup{parser.speedup}.txt")
        if parser.mirror:
            output_path = output_path.replace(".txt", "_mirrored.txt")
        write_enhanced_motion_to_json(output_path, motion_json, enhanced_data)

    if parser.no_viewer:
        raise SystemExit(0)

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
            mj_data.qvel[:3] = torso_lin_vel_global[it % trajectory_len]
            mj_data.qvel[3:6] = torso_ang_vel[it % trajectory_len]
            mj_data.qvel[6:] = joint_vel[it % trajectory_len]
            mujoco.mj_forward(mj_model, mj_data)
            mujoco.mj_step(mj_model, mj_data)

            draw_trajectory(viewer, torso_pos[:it % trajectory_len + 1, :3], color=[0, 0, 1, 1], width=0.003)
            draw_sphere(viewer, target_ee_pos_global[it % trajectory_len, :3], radius=0.02, color=[1, 0, 0, 1])
            draw_sphere(viewer, target_ee_pos_global[it % trajectory_len, 3:6], radius=0.02, color=[1, 0, 0, 1])
            draw_sphere(viewer, target_ee_pos_global[it % trajectory_len, 6:9], radius=0.02, color=[1, 0, 0, 1])
            draw_sphere(viewer, target_ee_pos_global[it % trajectory_len, 9:12], radius=0.02, color=[1, 0, 0, 1])

            viewer.cam.lookat[:] = mj_data.qpos.astype(np.float32)[0:3]
            viewer.sync()
            end_time = time.time()
            time.sleep(max(motion_duration - (end_time - start_time), 0))
            it += 1
