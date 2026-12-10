import argparse
import time

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np
import pandas as pd
from matplotlib.widgets import Button, Slider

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


def draw_trajectory(viewer, positions, color=(0, 0, 1, 1), width=0.003, stride=1):
    viewer.user_scn.ngeom = 0
    positions = positions[::stride]
    for i in range(len(positions) - 1):
        if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
            break
        mujoco.mjv_connector(
            viewer.user_scn.geoms[viewer.user_scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            width=width,
            from_=positions[i],
            to=positions[i + 1],
        )
        viewer.user_scn.geoms[viewer.user_scn.ngeom].rgba = color
        viewer.user_scn.ngeom += 1


def load_csv_motion(path, with_head):
    motion_data = pd.read_csv(path, header=None).to_numpy().astype(np.float32)
    torso_pos = motion_data[:, ROOT_POS_START_IDX:ROOT_POS_END_IDX]
    torso_quat = motion_data[:, ROOT_ROT_START_IDX:ROOT_ROT_END_IDX].copy()
    if with_head:
        joint_pos = motion_data[:, JOINT_POSE_START_IDX + 2 : JOINT_POSE_END_IDX + 2]
    else:
        joint_pos = motion_data[:, JOINT_POSE_START_IDX:JOINT_POSE_END_IDX]

    torso_quat[:, :] = torso_quat[:, [3, 0, 1, 2]]
    return torso_pos, torso_quat, joint_pos


def set_frame(mj_model, mj_data, torso_pos, torso_quat, joint_pos, frame_idx):
    mj_data.qpos[:3] = torso_pos[frame_idx]
    mj_data.qpos[3:7] = torso_quat[frame_idx]
    mj_data.qpos[7:] = joint_pos[frame_idx]
    mujoco.mj_forward(mj_model, mj_data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True, help="Path to the CSV motion file.")
    parser.add_argument("--fps", type=int, default=50, help="Playback frames per second.")
    parser.add_argument(
        "--with_head", action="store_true", help="Whether raw data includes head joints which are not used."
    )
    parser.add_argument("--trail_stride", type=int, default=4, help="Draw every Nth trajectory segment.")
    args = parser.parse_args()

    torso_pos, torso_quat, joint_pos = load_csv_motion(args.path, args.with_head)
    trajectory_len = torso_pos.shape[0]

    mj_model = mujoco.MjModel.from_xml_path(MUJOCO_XML_PATH)
    mj_model.opt.timestep = MUJOCO_DT
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)

    state = {
        "frame": 0,
        "playing": False,
        "setting_slider": False,
    }

    plt.ion()
    fig, _ = plt.subplots(figsize=(9, 1.8))
    fig.canvas.manager.set_window_title("CSV motion navigator")
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.45, top=0.82)
    ax_slider = fig.add_axes((0.08, 0.52, 0.88, 0.24))
    ax_prev = fig.add_axes((0.08, 0.12, 0.10, 0.24))
    ax_play = fig.add_axes((0.20, 0.12, 0.12, 0.24))
    ax_next = fig.add_axes((0.34, 0.12, 0.10, 0.24))

    slider = Slider(ax_slider, "frame", 0, trajectory_len - 1, valinit=0, valstep=1)
    prev_button = Button(ax_prev, "prev")
    play_button = Button(ax_play, "play")
    next_button = Button(ax_next, "next")

    def set_current_frame(frame_idx, update_slider=True):
        frame_idx = int(np.clip(frame_idx, 0, trajectory_len - 1))
        state["frame"] = frame_idx
        set_frame(mj_model, mj_data, torso_pos, torso_quat, joint_pos, frame_idx)
        if update_slider:
            state["setting_slider"] = True
            slider.set_val(frame_idx)
            state["setting_slider"] = False

    def on_slider(value):
        if state["setting_slider"]:
            return
        state["playing"] = False
        play_button.label.set_text("play")
        set_current_frame(int(value), update_slider=False)

    def on_prev(_event):
        state["playing"] = False
        play_button.label.set_text("play")
        set_current_frame(state["frame"] - 1)

    def on_play(_event):
        state["playing"] = not state["playing"]
        play_button.label.set_text("pause" if state["playing"] else "play")

    def on_next(_event):
        state["playing"] = False
        play_button.label.set_text("play")
        set_current_frame(state["frame"] + 1)

    slider.on_changed(on_slider)
    prev_button.on_clicked(on_prev)
    play_button.on_clicked(on_play)
    next_button.on_clicked(on_next)

    set_current_frame(0)
    last_step_time = time.time()

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        viewer.cam.elevation = -20
        while viewer.is_running() and plt.fignum_exists(fig.number):
            now = time.time()
            if state["playing"] and now - last_step_time >= 1.0 / args.fps:
                set_current_frame((state["frame"] + 1) % trajectory_len)
                last_step_time = now

            draw_trajectory(
                viewer,
                torso_pos[: state["frame"] + 1, :3],
                color=(0, 0, 1, 1),
                width=0.003,
                stride=max(1, args.trail_stride),
            )
            viewer.cam.lookat[:] = mj_data.qpos.astype(np.float32)[0:3]
            viewer.sync()
            plt.pause(0.001)
            time.sleep(0.001)

    plt.close(fig)


if __name__ == "__main__":
    main()
