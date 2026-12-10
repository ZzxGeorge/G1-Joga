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

import os
from dataclasses import asdict

from torch.utils.tensorboard import SummaryWriter

try:
    import wandb
except ModuleNotFoundError:
    raise ModuleNotFoundError("Wandb is required to log to Weights and Biases.")


class WandbSummaryWriter(SummaryWriter):
    """Summary writer for Weights and Biases."""

    def __init__(self, log_dir: str, flush_secs: int, cfg):
        project = cfg.get("wandb_project")
        if not project:
            raise ValueError("Specify wandb_project in the runner config or use --log_project_name.")
        self._wandb_run = None
        super().__init__(log_dir, flush_secs=flush_secs)
        # Prefer the standard W&B entity variable; preserve the legacy repository alias.
        entity = os.environ.get("WANDB_ENTITY") or os.environ.get("WANDB_USERNAME")
        try:
            self._wandb_run = wandb.init(
                project=project,
                entity=entity,
                name=os.path.basename(os.path.normpath(log_dir)),
                dir=os.path.abspath(log_dir),
            )
        except BaseException:
            super().close()
            raise
        self._wandb_run.config.update({"log_dir": os.path.abspath(log_dir)})

        self.name_map = {
            "Train/mean_reward/time": "Train/mean_reward_time",
            "Train/mean_episode_length/time": "Train/mean_episode_length_time",
        }

    def store_config(self, env_cfg, runner_cfg, alg_cfg, policy_cfg):
        self._wandb_run.config.update({"runner_cfg": runner_cfg})
        self._wandb_run.config.update({"policy_cfg": policy_cfg})
        self._wandb_run.config.update({"alg_cfg": alg_cfg})
        try:
            self._wandb_run.config.update({"env_cfg": env_cfg.to_dict()})
        except Exception:
            self._wandb_run.config.update({"env_cfg": asdict(env_cfg)})

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False):
        super().add_scalar(
            tag,
            scalar_value,
            global_step=global_step,
            walltime=walltime,
            new_style=new_style,
        )
        self._wandb_run.log({self._map_path(tag): scalar_value}, step=global_step)

    def close(self, exit_code=0):
        """Flush TensorBoard and finish this run once, including on interrupted training."""
        try:
            super().close()
        finally:
            if self._wandb_run is not None:
                run, self._wandb_run = self._wandb_run, None
                run.finish(exit_code=exit_code)

    def stop(self, exit_code=0):
        self.close(exit_code=exit_code)

    def log_config(self, env_cfg, runner_cfg, alg_cfg, policy_cfg):
        self.store_config(env_cfg, runner_cfg, alg_cfg, policy_cfg)

    def save_model(self, model_path, iter):
        self._wandb_run.save(model_path, base_path=os.path.dirname(model_path))

    def save_file(self, path, iter=None):
        self._wandb_run.save(path, base_path=os.path.dirname(path))

    """
    Private methods.
    """

    def _map_path(self, path):
        if path in self.name_map:
            return self.name_map[path]
        else:
            return path
