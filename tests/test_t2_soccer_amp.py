"""T2 走跑先验的 CPU 回归，使用合成帧和临时 checkpoint，无 Isaac Sim 或 PPO 训练。"""

import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

from test_joga_soccer import ROOT, class_values, load_file, torch
from test_t2_collection import build_classes, fixture
from test_t2_dribble_stages import CFG, cli, make_config


def amp_cfg():
    return NS(**class_values(CFG, "T2LocomotionAmpCfg"))


class AmpOptionsTest(unittest.TestCase):
    def test_cli_log_isolation_and_play_does_not_need_experts(self):
        parser = argparse.ArgumentParser()
        cli.add_t2_dribble_args(parser)
        for mode in ("off", "fixed", "masked"):
            args = parser.parse_args(["--dribble_amp", mode])
            cfg, agent = make_config(), NS()
            cfg.locomotion_amp = amp_cfg()
            cli.update_t2_dribble_cfg(cfg, args, agent)
            self.assertEqual(cfg.locomotion_amp.mode, "off")
            suffix = "" if mode == "off" else "_amp_" + mode
            self.assertEqual(agent.experiment_name, "t2_soccer_dribble_walk" + suffix)
            cli.update_t2_dribble_cfg(cfg, args, agent, training=True)
            self.assertEqual(cfg.locomotion_amp.mode, mode)
        args.dribble_stage = "touch"
        with self.assertRaises(ValueError):
            cli.update_t2_dribble_cfg(cfg, args, agent, training=True)


@unittest.skipIf(torch is None, "PyTorch required")
class SoccerAmpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 仅隔离旧里程计的 Isaac 依赖和 Git 日志依赖。使用仓库的真实判别器和 Runner。
        sys.path.insert(0, str(ROOT / "rsl_rl"))
        stubs = {"git": NS(), "rsl_rl.utils.online_odom": NS(OnlineOdomTrainer=None)}
        added = []
        try:
            for name, stub in stubs.items():
                if name not in sys.modules:
                    sys.modules[name] = stub
                    added.append(name)
            from rsl_rl.algorithms import soccer_amp
            from rsl_rl.runners import SoccerOnPolicyRunner

            cls.module = soccer_amp
            cls.runner_cls = SoccerOnPolicyRunner
        finally:
            for name in added:
                sys.modules.pop(name)
            sys.path.pop(0)
        core = load_file("amp_core", "legged_lab/mdp/soccer.py")
        motion = load_file("amp_motion", "legged_lab/mdp/t2_dribble.py")
        cls.env_cls = build_classes(core, motion)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = amp_cfg()
        self.cfg.mode, self.cfg.motion_dir = "masked", tmp.name
        self.cfg.hidden_dims = (16, 8)
        self.cfg.walk_preload = 128
        self.cfg.batch_size, self.cfg.min_samples, self.cfg.updates_per_rollout = 4, 2, 1
        self.clip("walk_forward.txt", [0.4, 0.5, 0, 0.7, 0.8])
        self.clip("run_forward.txt", [1.6, 1.7, 1.8])
        self.clip("stand60.txt", [0, 0, 0])
        self.out = io.StringIO()
        log = redirect_stdout(self.out)
        log.__enter__()
        self.addCleanup(log.__exit__, None, None, None)

    def clip(self, name, speeds, dt=0.02, width=83):
        data = torch.zeros(len(speeds), width)
        if width >= 7:
            data[:, 6] = 1
        if width > 42:
            data[:, 42] = torch.tensor(speeds)
            data[:, 7] = torch.arange(len(speeds))
        (self.root / name).write_text(json.dumps(dict(Frames=data.tolist(), FrameDuration=dt)), encoding="utf8")

    def amp(self, stage="carry"):
        return self.module.SoccerAMP(self.cfg, stage, 0.02, 4, 24, "cpu")

    def step(self, amp, distances=(2.0, 2.0, 2.0, 2.0), contact=(), done=(), value=0.0):
        frame = torch.full((4, 64), float(value))
        touch, terminal = torch.zeros(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)
        touch[list(contact)], terminal[list(done)] = True, True
        packet = (frame, None, None) if amp.walk else (frame, torch.tensor(distances), touch)
        with torch.inference_mode():
            return amp.reward(torch.full((4,), 0.16), terminal, packet)

    def test_expert_pairs_are_adjacent_and_stage_filtered(self):
        (self.root / "dribble.csv").write_text("not an expert TXT")
        data = self.amp("walk").experts
        self.assertEqual(data.moving.shape, (8, 128))
        self.assertTrue((data.moving[:, 64] - data.moving[:, 0] == 1).all())
        self.assertEqual(data.sample_reset(5).shape, (5, 71))
        self.assertEqual(self.amp("chase").experts.moving.shape, (4, 128))
        self.clip("walk_forward.txt", [1.0, 1.0], dt=0.01)
        with self.assertRaisesRegex(ValueError, "FrameDuration"):
            self.amp()
        self.clip("walk_forward.txt", [1.0, 1.0], width=32)
        with self.assertRaisesRegex(ValueError, "83-column"):
            self.amp()
        self.cfg.motion_dir = str(self.root / "missing")
        with self.assertRaisesRegex(FileNotFoundError, "amp_motion_dir"):
            self.amp()

    def test_feature_order_hand_offsets_and_joint_selection(self):
        env = fixture(self.env_cls, "walk")
        names = env.cfg.robot.control_joint_names
        env.robot.find_joints = lambda requested, preserve_order: ([names.index(n) for n in requested], requested)
        env.robot.find_bodies = lambda requested, preserve_order: ([0, 3], requested)
        env.enable_locomotion_amp(self.cfg)
        data = env.robot.data
        data.joint_pos[:] = torch.arange(31)
        data.joint_vel[:] = -data.joint_pos
        data.body_pos_w[:] = data.root_pos_w[:, None]
        data.body_pos_w[:, 1, 2] -= 1
        frame = env._amp_frame(data.body_pos_w[:, env.foot_ids])
        ids = [2, 3, 4, 5, 9, 10, 11, 12, *range(16, 31)]
        self.assertEqual(frame.shape, (4, 64))
        self.assertEqual(frame[0, :23].tolist(), ids)
        self.assertEqual(frame[0, 23:29].tolist(), [0, 0, -1, 0, 0, 0])
        torch.testing.assert_close(frame[0, 29:35], torch.tensor(self.cfg.hand_offsets).flatten())
        torch.testing.assert_close(frame[:, 35:38], data.root_lin_vel_b)
        torch.testing.assert_close(frame[:, 38:41], data.root_ang_vel_b)
        self.assertEqual(frame[0, 41:].tolist(), [-i for i in ids])

    def test_continuous_mask_and_once_only_dt(self):
        d = (0.1, 0.6, 1.05, 1.6)
        torch.testing.assert_close(
            self.module.locomotion_mask(torch.tensor(d), self.cfg), torch.tensor([0.1, 0.1, 0.55, 1.0])
        )
        for mode, stage in (("masked", "walk"), ("masked", "carry"), ("fixed", "carry")):
            self.cfg.mode = mode
            amp = self.amp(stage)
            amp.updates = 1
            for param in amp.discriminator.parameters():
                param.data.zero_()
            torch.testing.assert_close(self.step(amp, d), torch.full((4,), 0.16))
            r = self.step(amp, d)
            weight = torch.tensor([0.1, 0.1, 0.55, 1.0]) if stage == "carry" and mode == "masked" else torch.ones(4)
            expected = 0.7 * 0.16 + 0.3 * 0.4 if stage == "walk" else 0.16 - 0.02 * weight
            torch.testing.assert_close(r, expected * torch.ones(4))
            self.assertEqual(amp.valid[1].tolist(), [True] * 4 if stage == "walk" else [False, False, True, True])

    def test_hopping_diagnostics_distinguish_simultaneous_landings(self):
        env = fixture(self.env_cls, "walk")
        env.robot.data.root_lin_vel_w[:, 2] = 0.3
        for tick in range(2):
            force = env._zeros(2, 3)
            if tick:
                force[0, :, 2] = 50
                force[1, 0, 2] = 50
            state = env._geometry(force)
            state["fallen"] = env._zeros(dtype=torch.bool)
            env._update_events(state)
            env.previous_ground.copy_(state["ground_contact"])
        log = {}
        env.motion.log(log, torch.arange(4), env._zeros(dtype=torch.bool))
        self.assertEqual(log["Locomotion/synchronous_landing_rate"].tolist(), [1, 0])
        self.assertEqual(log["Locomotion/flight_rate"].tolist(), [0.5, 0.5, 1, 1])
        torch.testing.assert_close(log["Locomotion/vertical_velocity_rms"], torch.full((4,), 0.3))

    def test_terminal_frame_cooldown_and_partial_reset(self):
        amp = self.amp()
        self.step(amp, value=1)
        self.step(amp, contact=[0], done=[1], value=2)
        self.assertEqual(amp.valid[1].tolist(), [False, False, True, True])
        r = self.step(amp, value=3)
        self.assertAlmostEqual(float(r[1]), 0.16)
        self.assertFalse(amp.valid[2, 1])
        self.step(amp, value=4)
        self.assertTrue(amp.valid[3, 1])
        expected = amp.normalize(torch.cat((torch.full((64,), 3.0), torch.full((64,), 4.0))))
        torch.testing.assert_close(amp.pairs[3, 1], expected)
        for _ in range(9):
            self.step(amp)
        self.assertFalse(amp.valid[2:12, 0].any())
        self.assertTrue(amp.valid[12, 0])

    def test_freeze_on_insufficient_pairs_and_gradient_on_valid_samples(self):
        amp = self.amp()
        self.step(amp)
        torch.testing.assert_close(self.step(amp, [0.5] * 4), torch.full((4,), 0.16))
        self.assertEqual(amp.update()["AMP/update_skipped"], 1)
        self.assertFalse(amp.optimizer.state)
        old = [p.detach().clone() for p in amp.discriminator.parameters()]
        self.step(amp)
        self.step(amp)
        metrics = amp.update()
        self.assertEqual(metrics["AMP/update_skipped"], 0)
        self.assertIn("AMP/discriminator_loss", metrics)
        self.assertTrue(all(torch.isfinite(torch.as_tensor(x)) for x in metrics.values()))
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(old, amp.discriminator.parameters())))

    def runner(self, stage, mode):
        env = fixture(self.env_cls, stage)
        env.cfg.skill, env.cfg.perception_mode, env.pam = "dribble", "dr", None
        cfg = NS(**vars(self.cfg))
        cfg.mode = mode
        env.cfg.locomotion_amp = cfg
        env.enable_locomotion_amp = lambda cfg: None
        env.reset = lambda ids: None
        env._update_observations(torch.arange(4))
        train_cfg = dict(
            num_steps_per_env=24,
            save_interval=100,
            empirical_normalization=True,
            policy=dict(class_name="ActorCritic", actor_hidden_dims=[8], critic_hidden_dims=[8]),
            algorithm=dict(class_name="PPO"),
        )
        runner = self.runner_cls(env, train_cfg, device="cpu")
        runner.logger_type = "tensorboard"
        return runner

    def test_real_runner_resume_transfer_mode_guard_and_play(self):
        path = self.root / "model.pt"
        source = self.runner("walk", "masked")
        source.env.training_steps = 72
        amp = source.locomotion_amp
        self.step(amp)
        self.step(amp)
        amp.update()
        source.save(path)
        resumed = self.runner("walk", "masked")
        resumed.load(path)
        self.assertEqual(resumed.current_learning_iteration, 3)
        self.assertTrue(resumed.locomotion_amp.optimizer.state)
        self.assertEqual(resumed.locomotion_amp.updates, 1)
        self.assertFalse(resumed.locomotion_amp.ready.any())
        target = self.runner("chase", "masked")
        target.initialize_from(path)
        self.assertEqual(target.current_learning_iteration, 0)
        self.assertFalse(target.locomotion_amp.optimizer.state)
        torch.testing.assert_close(target.locomotion_amp.scale, amp.scale)
        torch.testing.assert_close(target.locomotion_amp.discriminator.state_dict(), amp.discriminator.state_dict())
        with self.assertRaisesRegex(ValueError, "Checkpoint AMP"):
            self.runner("walk", "fixed").load(path)
        self.cfg.motion_dir = str(self.root / "absent")
        play = self.runner("walk", "off")
        with self.assertRaisesRegex(ValueError, "Checkpoint AMP"):
            play.load(path)
        play.load(path, load_optimizer=False)
        self.assertIsNone(play.locomotion_amp)
        torch.testing.assert_close(play.alg.policy.state_dict(), source.alg.policy.state_dict())

    def test_runner_handoff_uses_combined_reward_before_ppo(self):
        # 单元测试只走采集调用顺序。模拟环境、动作、PPO 和更新，不写日志或模型。
        runner = self.runner("walk", "masked")
        runner.disable_logs = True
        runner.locomotion_amp.updates = 1
        runner.locomotion_amp.update = Mock(return_value={"AMP/update_skipped": 1})
        runner.alg.act = Mock(return_value=torch.zeros(4, 31))
        runner.alg.process_env_step = Mock()
        runner.alg.compute_returns = Mock()
        runner.alg.update = Mock(return_value={})
        env = runner.env
        obs, extras = env.get_observations()
        extras["locomotion_amp"] = (torch.zeros(4, 64), None, None)
        task = torch.full((4,), 0.15)
        env.step = Mock(return_value=(obs, task, torch.zeros(4, dtype=torch.bool), extras))
        runner.learn(1)
        calls = runner.alg.process_env_step.call_args_list
        self.assertEqual(len(calls), 24)
        torch.testing.assert_close(calls[0].args[0], task)
        self.assertTrue((calls[-1].args[0] >= 0.7 * task).all())
        self.assertTrue((calls[-1].args[0] <= 0.7 * task + 0.24).all())
        torch.testing.assert_close(task, torch.full((4,), 0.15))
        runner.locomotion_amp.update.assert_called_once()

    def test_resume_checks_data_and_ppo_initialization_starts_without_style(self):
        path = self.root / "ppo.pt"
        self.runner("walk", "off").save(path)
        target = self.runner("walk", "masked")
        target.initialize_from(path)
        self.assertEqual(target.locomotion_amp.updates, 0)
        self.assertFalse(target.locomotion_amp.optimizer.state)
        target.save(path)
        self.clip("walk_forward.txt", [0.32, 0.4, 0.45])
        with self.assertRaisesRegex(ValueError, "expert files changed"):
            self.runner("walk", "masked").load(path)

    def test_walk_discriminator_size_survives_chase_transfer_and_resume(self):
        path = self.root / "walk.pt"
        source = self.runner("walk", "masked")
        source.save(path)
        self.cfg.hidden_dims = (4,)
        chase = self.runner("chase", "masked")
        chase.initialize_from(path)
        self.assertEqual(chase.locomotion_amp.cfg.hidden_dims, (16, 8))
        chase.save(path)
        resumed = self.runner("chase", "masked")
        resumed.load(path)
        torch.testing.assert_close(
            resumed.locomotion_amp.discriminator.state_dict(), source.locomotion_amp.discriminator.state_dict()
        )
