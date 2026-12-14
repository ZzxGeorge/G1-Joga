# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


import argparse
import os

import torch
from isaaclab.app import AppLauncher

# local imports
import legged_lab.utils.cli_args as cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--ball_velocity",
    type=float,
    nargs=2,
    default=None,
    metavar=("VX", "VY"),
    help="World-frame ball velocity command for soccer playback.",
)
parser.add_argument("--hide_ball_velocity_arrows", action="store_true", help="Hide soccer ball velocity arrows.")
parser.add_argument(
    "--ball_arrow_scale", type=float, default=0.5, help="Arrow metres per 1 m/s (length capped at 1.5 m)."
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
cli_args.add_soccer_perception_args(parser)
cli_args.add_t2_dribble_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# Start camera rendering
if "sensor" in args_cli.task:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

from legged_lab.envs import *  # noqa:F401, F403
from legged_lab.utils import task_registry
from legged_lab.utils.cli_args import update_rsl_rl_cfg
from rsl_rl.runners import AmpOnPolicyRunner, OnPolicyRunner, SoccerOnPolicyRunner


def _override_soccer_ball_command(env, velocity):
    """Keep a manual command in sync with the current observation, including after resets."""
    env.command[:, :2] = torch.tensor(velocity, device=env.device)
    env.command[:, 2] = 0
    if hasattr(env, "set_walk_velocity") and getattr(env, "_locomotion_only", False):
        env.set_walk_velocity(velocity)
    env.command_remaining[:] = 1e9
    start = 6 + 3 * env.num_actions
    env.actor_history[:, -1, start : start + 3] = env.command
    env.actor_obs = env.actor_history.flatten(1)
    return env.get_observations()[0]


def play():
    runner: OnPolicyRunner
    env_cfg: BaseEnvCfg  # noqa:F405

    env_class_name = args_cli.task
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)
    cli_args.update_t2_dribble_cfg(env_cfg, args_cli, agent_cfg)
    cli_args.update_soccer_perception_cfg(env_cfg, args_cli)

    is_soccer = agent_cfg.runner_class_name == "SoccerOnPolicyRunner"
    if is_soccer:
        env_cfg.observation_noise = False
        env_cfg.domain_randomization = False
        env_cfg.scene.num_envs = 1
        if env_cfg.skill == "receive" and args_cli.ball_velocity and any(args_cli.ball_velocity):
            raise ValueError("Receiving must use a zero commanded ball velocity.")
    else:
        env_cfg.noise.add_noise = False
        env_cfg.domain_rand.events.push_robot = None
        env_cfg.scene.max_episode_length_s = 40.0
        env_cfg.scene.num_envs = 50
        env_cfg.scene.env_spacing = 2.5
        env_cfg.scene.height_scanner.drift_range = (0.0, 0.0)
        env_cfg.scene.terrain_generator = None
        env_cfg.scene.terrain_type = "plane"

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.seed = agent_cfg.seed

    env_class = task_registry.get_task_class(env_class_name)
    env = env_class(env_cfg, args_cli.headless)

    log_root_path = os.path.join("logs", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = os.path.dirname(resume_path)

    runner_class = {
        "OnPolicyRunner": OnPolicyRunner,
        "AmpOnPolicyRunner": AmpOnPolicyRunner,
        "SoccerOnPolicyRunner": SoccerOnPolicyRunner,
    }[agent_cfg.runner_class_name]
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.load(resume_path, load_optimizer=False)

    policy = runner.get_inference_policy(device=env.device)

    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(runner.alg.policy, runner.obs_normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(
        runner.alg.policy, normalizer=runner.obs_normalizer, path=export_model_dir, filename="policy.onnx"
    )

    ball_arrows = None
    if is_soccer and not args_cli.headless and not args_cli.hide_ball_velocity_arrows:
        from legged_lab.utils.ball_velocity_visualizer import BallVelocityVisualizer

        ball_arrows = BallVelocityVisualizer(env.cfg.ball.radius_m, args_cli.ball_arrow_scale)

    if not args_cli.headless and not is_soccer:
        from legged_lab.utils.keyboard import Keyboard

        keyboard = Keyboard(env)  # noqa:F841

    obs, _ = env.get_observations()

    while simulation_app.is_running():

        with torch.inference_mode():
            if is_soccer and args_cli.ball_velocity is not None:
                obs = _override_soccer_ball_command(env, args_cli.ball_velocity)
            actions = policy(obs)
            if is_soccer:
                # Draw after physics/reset and before rendering: arrows match the displayed ball.
                obs, _, _, _ = env.step(actions, render=False)
                if args_cli.ball_velocity is not None:
                    obs = _override_soccer_ball_command(env, args_cli.ball_velocity)
                if ball_arrows is not None:
                    if getattr(env.cfg, "mask_ball_observations", False):
                        # walk 的目标是机器人速度，箭头锚点放在根部正下方。
                        anchor = env.robot.data.root_pos_w.clone()
                        anchor[:, 2] = env.scene.env_origins[:, 2] + env.cfg.ball.radius_m
                        ball_arrows.update(anchor, env.command, env.robot.data.root_lin_vel_w)
                    else:
                        ball_arrows.update(env.ball.data.root_pos_w, env.command, env.ball.data.root_lin_vel_w)
                if not args_cli.headless:
                    env.sim.render()
            else:
                obs, _, _, _ = env.step(actions)


if __name__ == "__main__":
    play()
    simulation_app.close()
