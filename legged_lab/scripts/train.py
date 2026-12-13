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

from isaaclab.app import AppLauncher

# local imports
import legged_lab.utils.cli_args as cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--save_path", type=str, default=".", help="Save path of logs.")
parser.add_argument(
    "--init_from", type=str, default=None, help="Soccer checkpoint for a NEW training run; no optimizer/clock."
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
cli_args.add_soccer_perception_args(parser)
cli_args.add_t2_dribble_args(parser)
parser.add_argument("--amp_motion_dir", default=None, help="Directory containing T2 locomotion expert TXT files.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# Start camera rendering
if "sensor" in args_cli.task:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
import os
from datetime import datetime

import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path

from legged_lab.envs import *  # noqa:F401, F403
from legged_lab.utils import task_registry
from rsl_rl.runners import AmpOnPolicyRunner, OnPolicyRunner, SoccerOnPolicyRunner

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def train():
    runner: OnPolicyRunner | AmpOnPolicyRunner

    env_class_name = args_cli.task
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)
    cli_args.update_t2_dribble_cfg(env_cfg, args_cli, agent_cfg, training=True)
    cli_args.update_soccer_perception_cfg(env_cfg, args_cli)
    env_class = task_registry.get_task_class(env_class_name)

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.init_from and agent_cfg.resume:
        raise ValueError("Use --init_from for a new stage OR --resume True for continuation, not both.")
    if args_cli.init_from and agent_cfg.runner_class_name != "SoccerOnPolicyRunner":
        raise ValueError("--init_from is currently supported only for soccer tasks.")
    env_cfg.scene.seed = agent_cfg.seed

    if args_cli.distributed:
        env_cfg.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.scene.seed = seed
        agent_cfg.seed = seed

    env = env_class(env_cfg, args_cli.headless)
    log_root_path = os.path.join(args_cli.save_path, "logs", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    runner_class = {
        "OnPolicyRunner": OnPolicyRunner,
        "AmpOnPolicyRunner": AmpOnPolicyRunner,
        "SoccerOnPolicyRunner": SoccerOnPolicyRunner,
    }[agent_cfg.runner_class_name]
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    if agent_cfg.resume:
        # get path to previous checkpoint
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)
    elif args_cli.init_from:
        runner.initialize_from(os.path.abspath(os.path.expanduser(args_cli.init_from)))

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    exit_code = 1
    try:
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        exit_code = 0
    except KeyboardInterrupt:
        exit_code = 130
        raise
    finally:
        try:
            if runner.writer is not None:
                if runner.logger_type == "wandb":
                    runner.writer.stop(exit_code=exit_code)
                else:
                    runner.writer.close()
        finally:
            runner.env.sim.stop()
            runner.env.sim.clear_all_callbacks()
            runner.env.sim.clear_instance()


if __name__ == "__main__":
    # Isaac Sim 5.1 fast shutdown may terminate the process inside close(),
    # hiding an in-flight exception and replacing its exit code with zero.
    # Keep close() on the success path so Python can report training failures.
    train()
    simulation_app.close()
