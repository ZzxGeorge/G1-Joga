"""W&B configuration and offline logging checks, without Isaac Lab or cloud uploads."""

import argparse
import importlib.util
import os
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_joga_soccer import AGENT, load_file

cli = load_file("soccer_wandb_cli_test", "legged_lab/utils/cli_args.py")
HAS_WANDB = importlib.util.find_spec("wandb") is not None and importlib.util.find_spec("tensorboard") is not None
if HAS_WANDB:
    backend = load_file("soccer_wandb_backend_test", "rsl_rl/rsl_rl/utils/wandb_utils.py")


class SoccerWandbConfigurationTest(unittest.TestCase):
    def test_shared_soccer_project_and_explicit_logger_selection(self):
        self.assertEqual(AGENT["wandb_project"], "t2_soccer")
        self.assertEqual(AGENT["logger"], "tensorboard")
        parser = argparse.ArgumentParser()
        parser.add_argument("--seed", type=int, default=None)
        cli.add_rsl_rl_args(parser)
        args = parser.parse_args(["--logger", "wandb", "--log_project_name", "soccer-test", "--run_name", "seed42"])
        cfg = SimpleNamespace(logger="tensorboard", seed=42)
        cli.update_rsl_rl_cfg(cfg, args)
        self.assertEqual(cfg.logger, "wandb")
        self.assertEqual(cfg.wandb_project, "soccer-test")
        self.assertEqual(cfg.run_name, "seed42")


@unittest.skipUnless(HAS_WANDB, "Install wandb and tensorboard to run offline SDK tests")
class SoccerWandbOfflineTest(unittest.TestCase):
    def test_real_offline_run_config_metrics_and_clean_shutdown(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        @dataclass
        class EnvConfig:
            skill: str = "dribble"
            perception_mode: str = "dr"

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"WANDB_MODE": "offline", "WANDB_SILENT": "true", "WANDB_ENTITY": "offline-test"}
        ):
            folder = Path(directory) / "seed42"
            cfg = {"wandb_project": "t2_soccer_test", "logger": "wandb"}
            writer = backend.WandbSummaryWriter(str(folder), flush_secs=10, cfg=cfg)
            run = writer._wandb_run
            try:
                writer.log_config(EnvConfig(), cfg, {"learning_rate": 1e-3}, {"actor_hidden_dims": [8]})
                self.assertEqual(run.config["env_cfg"]["skill"], "dribble")
                self.assertEqual(run.name, "seed42")
                self.assertEqual(run.settings.mode, "offline")
                writer.add_scalar("Train/mean_reward", 1.5, global_step=0)
                writer.add_scalar("Loss/value_function", 0.2, global_step=0)
                writer.add_scalar("Train/mean_reward", 2.5, global_step=1)
                with patch.object(run, "save", return_value=[]) as save:
                    checkpoint = str(folder / "model_1.pt")
                    writer.save_model(checkpoint, 1)
                    save.assert_called_once_with(checkpoint, base_path=str(folder))
            finally:
                try:
                    with patch.object(run, "finish", wraps=run.finish) as finish:
                        writer.stop()
                        writer.close()
                        finish.assert_called_once_with(exit_code=0)
                finally:
                    # Stop the SDK service before TemporaryDirectory deletes open logs on Windows.
                    backend.wandb.teardown()
            events = EventAccumulator(str(folder)).Reload()
            self.assertEqual([e.value for e in events.Scalars("Train/mean_reward")], [1.5, 2.5])
            self.assertEqual([e.step for e in events.Scalars("Train/mean_reward")], [0, 1])
            self.assertTrue(list(folder.glob("wandb/offline-run-*/run-*.wandb")))

    def test_entity_priority_and_interrupted_run_status(self):
        run = SimpleNamespace(config=SimpleNamespace(update=lambda value: None), finish=lambda **kwargs: None)
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"WANDB_ENTITY": "my-team", "WANDB_USERNAME": "legacy-user"}
        ), patch.object(backend.wandb, "init", return_value=run) as init, patch.object(run, "finish") as finish:
            writer = backend.WandbSummaryWriter(directory, flush_secs=10, cfg={"wandb_project": "soccer"})
            self.assertEqual(init.call_args.kwargs["entity"], "my-team")
            writer.stop(exit_code=130)
            writer.close()
            finish.assert_called_once_with(exit_code=130)

    def test_missing_project_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "log_project_name"):
                backend.WandbSummaryWriter(directory, flush_secs=10, cfg={})


if __name__ == "__main__":
    unittest.main()
