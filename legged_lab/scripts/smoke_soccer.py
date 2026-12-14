"""Small Isaac Lab runtime check before committing to a soccer training run.

Example: python legged_lab/scripts/smoke_soccer.py --task t2_soccer_receive --headless
Runs no optimizer and writes no training checkpoint.
"""

import argparse

from isaaclab.app import AppLauncher

from legged_lab.utils.cli_args import (
    add_soccer_perception_args,
    add_t2_dribble_args,
    update_soccer_perception_cfg,
    update_t2_dribble_cfg,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--task",
    choices=[f"{robot}_soccer_{s}" for robot in ("t2", "g1") for s in ("dribble", "pass", "shoot", "receive")],
    default="t2_soccer_dribble",
)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--iteration", type=int, default=0, help="Exercise a specific curriculum stage.")
parser.add_argument(
    "--default_pose", action="store_true", help="No policy: hold default joint targets on a plane, with noise/DR off."
)
parser.add_argument("--roll_test", action="store_true", help="Measure free rolling on a plane in four T2 environments.")
add_soccer_perception_args(parser)
add_t2_dribble_args(parser)
parser.add_argument("--amp_motion_dir", default=None, help="T2 expert TXT directory for the AMP forward check.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)

import torch
from isaaclab.utils.math import quat_apply

from legged_lab.envs import task_registry


def measure_ball_roll(env):
    """平地自由滚动诊断，绕开策略、推扰和回合 reset。轨迹与机器人横向错开 3 m。"""
    speeds = torch.tensor([0.3, 0.5, 1.0, 2.0], device=env.device)
    state = env.ball.data.default_root_state.clone()
    state[:, :3] = env.scene.env_origins
    state[:, 0] -= 4.8
    state[:, 1] += 3
    state[:, 2] += env.cfg.ball.radius_m
    state[:, 7:] = 0
    state[:, 7] = speeds
    state[:, 11] = speeds / env.cfg.ball.radius_m
    env.ball.write_root_pose_to_sim(state[:, :7])
    env.ball.write_root_velocity_to_sim(state[:, 7:])
    env.scene.write_data_to_sim()
    env.sim.forward()
    print(f"[ROLL] initial_m_s={speeds.tolist()}")
    for tick in range(1, round(5 / env.physics_dt) + 1):
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
        if tick in {round(t / env.physics_dt) for t in (1, 2, 3, 5)}:
            v = env.ball.data.root_lin_vel_w[:, :2].norm(dim=-1)
            distance = (env.ball.data.root_pos_w[:, :2] - state[:, :2]).norm(dim=-1)
            assert torch.isfinite(v).all() and torch.isfinite(distance).all()
            print(f"[ROLL] t={tick * env.physics_dt:g}s speed_m_s={v.tolist()} displacement_m={distance.tolist()}")


def check_amp_setup(env, cfg):
    """只检查特征与前向奖励，不更新随机初始化的判别器或策略。"""
    if args.dribble_amp == "off":
        return None
    from rsl_rl.algorithms.soccer_amp import SoccerAMP

    amp = SoccerAMP(cfg.locomotion_amp, cfg.curriculum.stage, env.step_dt, env.num_envs, args.steps, env.device)
    env.enable_locomotion_amp(cfg.locomotion_amp)
    if amp.walk and not args.default_pose:
        env.attach_walk_experts(amp.experts)
    return amp


def main():
    cfg, _ = task_registry.get_cfgs(args.task)
    update_t2_dribble_cfg(cfg, args, training=True)
    if args.dribble_amp != "off" and (args.roll_test or args.steps < 2):
        raise ValueError("AMP smoke requires at least two steps and no --roll_test.")
    update_soccer_perception_cfg(cfg, args)
    if args.roll_test and (args.task != "t2_soccer_dribble" or args.default_pose):
        raise ValueError("--roll_test requires t2_soccer_dribble without --default_pose")
    cfg.scene.num_envs = 4 if args.roll_test else args.num_envs
    cfg.device = args.device
    if args.default_pose or args.roll_test:
        cfg.scene.terrain_type = "plane"
        cfg.scene.terrain_generator = None
        cfg.observation_noise = False
        cfg.domain_randomization = False
    env = task_registry.get_task_class(args.task)(cfg, args.headless)
    try:
        if args.roll_test:
            measure_ball_roll(env)
            return
        env.set_training_iteration(args.iteration)
        ids = torch.arange(env.num_envs, device=env.device)
        env.reset(ids)
        env._update_observations(ids)
        amp = check_amp_setup(env, cfg)
        obs, extras = env.get_observations()
        expected_actions = len(cfg.robot.control_joint_names)
        expected_actor = cfg.robot.history_length * (14 + 3 * expected_actions)
        assert env.num_actions == expected_actions
        assert obs.shape == (args.num_envs, expected_actor), obs.shape
        assert extras["observations"]["critic"].shape == (args.num_envs, expected_actor + 21)
        if getattr(cfg, "mask_ball_observations", False):
            assert not env.actor_history[:, :, -4:].any()
            assert not env.critic_history[:, :, -4:].any()
            assert not extras["observations"]["critic"][:, -6:].any()
        assert env.ball_history.shape == (args.num_envs, cfg.domain_rand.ball_delay_max_steps + 1, 4)
        assert torch.allclose(env._camera_mount_quat.norm(dim=-1), torch.ones(args.num_envs, device=env.device))
        if env.pam is not None:
            assert not env.pam.model.training
            assert all(not parameter.requires_grad for parameter in env.pam.model.parameters())
        for sensor in env.ground_sensors + env.self_sensors:
            assert sensor.data.force_matrix_w is not None
            assert sensor.data.force_matrix_w.shape[0:2] == (args.num_envs, 1)
            assert torch.isfinite(sensor.data.force_matrix_w).all()
        ground_contact_frames = 0
        resets = 0
        history = env.actor_history.clone()
        env.get_observations()
        assert torch.equal(history, env.actor_history), "Observation reads must not advance history."
        for step in range(args.steps):
            # Small perturbations exercise all actuator and sensor paths.
            actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
            if not args.default_pose:
                actions.normal_(std=0.05)
            obs, reward, done, extras = env.step(actions)
            if amp is not None:
                packet = extras["locomotion_amp"]
                assert packet[0].shape == (env.num_envs, 64) and torch.isfinite(packet[0]).all()
                combined = amp.reward(reward, done, packet)
                assert torch.isfinite(combined).all() and (combined <= reward).all()
            resets += int(done.sum().item())
            assert torch.isfinite(obs).all()
            assert torch.isfinite(extras["observations"]["critic"]).all()
            assert torch.isfinite(reward).all()
            assert reward.shape == done.shape == (args.num_envs,)
            ground_contact_frames += int(env.soccer_state["ground_contact"].any(-1).sum().item())
            perception = extras["perception"]
            assert torch.isfinite(perception["ball_camera_position"]).all()
            assert (
                (perception["ball_delay_steps"] >= 0)
                & (perception["ball_delay_steps"] <= cfg.domain_rand.ball_delay_max_steps)
            ).all()
            assert torch.allclose(perception["ball_delay_ms"], perception["ball_delay_steps"] * env.step_dt * 1000)
            if abs(cfg.perception.vision_fps * env.step_dt - 1.0) < 1e-6:
                assert perception["vision_update"].all()
            if cfg.skill == "receive":
                assert (env.command == 0).all()
            if args.default_pose and (step == 0 or (step + 1) % max(1, round(1 / env.step_dt)) == 0):
                # Report env 0: foot-frame height is NOT the height of the lowest collision vertex.
                quats = env.robot.data.body_quat_w[0, env.foot_ids]
                axis = torch.zeros(2, 3, device=env.device)
                axis[:, 0] = 1
                foot_x = quat_apply(quats, axis)
                pitch = torch.atan2(-foot_x[:, 2], foot_x[:, :2].norm(dim=-1)) * (180 / torch.pi)
                height = env.robot.data.body_pos_w[0, env.foot_ids, 2] - env.scene.env_origins[0, 2]
                root_height = env.robot.data.root_pos_w[0, 2] - env.scene.env_origins[0, 2]
                forces = env._ground_forces()[0].norm(dim=-1)
                print(
                    f"[ASSET] t={(step + 1) * env.step_dt:.2f}s root_z={root_height.item():.3f}m"
                    f" foot_frame_z(L/R)={height.tolist()}m foot_pitch(L/R)={pitch.tolist()}deg"
                    f" ground_force(L/R)={forces.tolist()}N resets(all_envs)={resets}",
                    flush=True,
                )
        if amp is not None:
            assert torch.stack(amp.stats)[:, 3].sum() > 0, "No same-episode AMP frame pairs."
            print(f"[AMP] forward only, mode={args.dribble_amp}, valid_negative_rate={amp.valid.float().mean():.3f}")
        if args.steps >= 100:
            assert ground_contact_frames > 0, "No terrain-filtered foot contacts observed; inspect collision filters."
        print(
            f"PASS: {args.task}, actions={expected_actions}, actor={expected_actor},"
            f" critic={expected_actor + 21}, steps={args.steps},"
            f" ground_contacts={ground_contact_frames}, resets={resets}"
        )
    finally:
        env.sim.stop()
        env.sim.clear_all_callbacks()
        env.sim.clear_instance()


if __name__ == "__main__":
    main()
    launcher.app.close()
