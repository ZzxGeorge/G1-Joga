# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


from __future__ import annotations

import argparse
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from legged_lab.envs.base.base_env_config import BaseAgentConfig


def add_soccer_perception_args(parser):
    group = parser.add_argument_group("soccer perception")
    group.add_argument("--perception_mode", choices=("dr", "ideal", "pam"), default=None)
    group.add_argument("--pam_checkpoint", default=None, help="Frozen fitted PAM; implies --perception_mode pam.")
    group.add_argument("--allow_synthetic_pam", action="store_true", help="Allow a synthetic PAM only for smoke tests.")


def add_t2_dribble_args(parser):
    parser.add_argument(
        "--dribble_amp",
        choices=("off", "fixed", "masked"),
        default=None,
        help="Default: masked for T2 walk pretraining, off elsewhere. Playback only selects the log directory.",
    )
    parser.add_argument(
        "--dribble_stage",
        choices=("walk", "chase", "carry", "turn", "full", "touch", "straight", "legacy_full"),
        default=None,
        help="T2 dribble: walk (default) -> chase -> carry -> turn -> full. Last three choices are legacy stages.",
    )


def update_t2_dribble_cfg(env_cfg, args, agent_cfg=None, *, training=False):
    stage = getattr(args, "dribble_stage", None)
    default_walk = hasattr(env_cfg, "apply_training_stage") and (stage or env_cfg.curriculum.stage) == "walk"
    enable_amp = default_walk and not (getattr(args, "roll_test", False) or getattr(args, "default_pose", False))
    mode = getattr(args, "dribble_amp", None) or ("masked" if enable_amp else "off")
    args.dribble_amp = mode
    motion_dir = getattr(args, "amp_motion_dir", None)
    if motion_dir and mode == "off":
        raise ValueError("--amp_motion_dir requires --dribble_amp fixed or masked.")
    if not hasattr(env_cfg, "apply_training_stage"):
        if stage is not None or mode != "off":
            raise ValueError("--dribble_stage and --dribble_amp are only supported by t2_soccer_dribble.")
        return
    env_cfg.apply_training_stage(stage)
    if mode != "off" and env_cfg.curriculum.stage not in ("walk", "chase", "carry", "turn", "full"):
        raise ValueError("Locomotion AMP requires walk, chase, carry, turn or full.")
    if training:
        env_cfg.locomotion_amp.mode = mode
        if motion_dir:
            env_cfg.locomotion_amp.motion_dir = motion_dir
    if agent_cfg is not None:
        if hasattr(agent_cfg, "apply_training_stage"):
            agent_cfg.apply_training_stage(env_cfg.curriculum.stage)
        # Different stage logs/checkpoints cannot accidentally select each other's latest run.
        agent_cfg.experiment_name = f"t2_soccer_dribble_{env_cfg.curriculum.stage}"
        if mode != "off":
            agent_cfg.experiment_name += f"_amp_{mode}"


def update_soccer_perception_cfg(env_cfg, args):
    mode = args.perception_mode
    checkpoint = args.pam_checkpoint
    if mode is None and checkpoint:
        mode = "pam"
    if mode is None and not args.allow_synthetic_pam:
        return
    if not hasattr(env_cfg, "pam"):
        raise ValueError("Soccer perception arguments require a soccer task.")
    if checkpoint and mode != "pam":
        raise ValueError("--pam_checkpoint requires --perception_mode pam.")
    if mode is not None:
        env_cfg.perception_mode = mode
    if checkpoint:
        env_cfg.pam.checkpoint_path = checkpoint
    env_cfg.pam.allow_synthetic_checkpoint = args.allow_synthetic_pam


def add_rsl_rl_args(parser: argparse.ArgumentParser):
    # create a new argument group
    arg_group = parser.add_argument_group("rsl_rl", description="Arguments for RSL-RL agent.")
    # -- experiment arguments
    arg_group.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
    arg_group.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Name of the experiment folder where logs will be stored.",
    )
    arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix to the log directory.")
    # -- load arguments
    arg_group.add_argument("--resume", type=bool, default=None, help="Whether to resume from a checkpoint.")
    arg_group.add_argument("--load_run", type=str, default=None, help="Name of the run folder to resume from.")
    arg_group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to resume from.")
    # -- logger arguments
    arg_group.add_argument(
        "--logger",
        type=str,
        default=None,
        choices={"wandb", "tensorboard", "neptune", "swanlab"},
        help="Logger module to use.",
    )
    arg_group.add_argument(
        "--log_project_name",
        type=str,
        default=None,
        help="Name of the logging project when using wandb, neptune or swanlab.",
    )
    arg_group.add_argument(
        "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
    )


def update_rsl_rl_cfg(agent_cfg: BaseAgentConfig, args_cli: argparse.Namespace):
    # override the default configuration with CLI arguments
    if args_cli.seed is not None:
        if args_cli.seed == -1:
            args_cli.seed = random.randint(0, 10000)
        agent_cfg.seed = args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name
    if args_cli.resume is not None:
        agent_cfg.resume = args_cli.resume
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.checkpoint
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.logger is not None:
        agent_cfg.logger = args_cli.logger
    # set the project name for wandb, neptune and swanlab logging
    if agent_cfg.logger in {"wandb", "neptune", "swanlab"} and args_cli.log_project_name:
        agent_cfg.wandb_project = args_cli.log_project_name
        agent_cfg.neptune_project = args_cli.log_project_name
        agent_cfg.swanlab_project = args_cli.log_project_name

    return agent_cfg
