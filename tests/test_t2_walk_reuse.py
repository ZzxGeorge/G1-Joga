"""足球 walk 的旧配置复用与 31 关节接口回归。不启动仿真。"""

import argparse
import copy
import math
import unittest
from types import SimpleNamespace as NS

from test_joga_soccer import load_file, torch
from test_t2_collection import build_classes, fixture
from test_t2_dribble_stages import CFG, cli, extract_class, make_config, walk_sources


class WalkSettingsTest(unittest.TestCase):
    def test_training_defaults_and_explicit_opt_out(self):
        parser = argparse.ArgumentParser()
        cli.add_t2_dribble_args(parser)
        for argv, mode in (([], "masked"), (["--dribble_amp", "off"], "off"), (["--dribble_stage", "chase"], "off")):
            cfg = make_config()
            args = parser.parse_args(argv)
            cli.update_t2_dribble_cfg(cfg, args, training=True)
            self.assertEqual(cfg.locomotion_amp.mode, mode)
        self.assertEqual(cfg.scene.num_envs, 16384)
        self.assertEqual(cfg.curriculum.chase.speed_m_s, (0.4, 0.8))

    def test_same_walk_source_with_soccer_runner(self):
        env, original = walk_sources()
        cfg = make_config()
        self.assertEqual(cfg.walk.commands.case_ranges, env.commands.case_ranges)
        self.assertEqual(cfg.walk.commands.case_ratios, env.commands.case_ratios)
        self.assertEqual(cfg.scene.num_envs, 4096)
        self.assertEqual(cfg.scene.terrain_generator, "GRAVEL_TERRAINS_CFG")
        self.assertEqual(cfg.scene.max_episode_length_s, 20)
        self.assertEqual(cfg.locomotion_amp.updates_per_rollout, 20)
        self.assertEqual(cfg.locomotion_amp.walk_preload, 200000)
        self.assertEqual(cfg.curriculum.walk.resampling_s, (8.0, 12.0))
        self.assertEqual(cfg.walk.rsi_probability, 0.8)
        self.assertEqual(
            {k: v.weight for k, v in vars(cfg.reward).items()}, {k: v.weight for k, v in vars(env.reward).items()}
        )
        self.assertEqual(cfg.reward.termination_penalty.func, "dribble.walk_termination")
        self.assertEqual(cfg.reward.action_rate_l2.func, "soccer.action_rate")
        self.assertIsNotNone(env.domain_rand.events.push_robot)
        self.assertIsNone(cfg.walk.events.push_robot)
        agent = extract_class(
            CFG,
            "T2DribbleAgentCfg",
            dict(
                SoccerBaseAgentCfg=type(
                    "Agent", (), dict(runner_class_name="SoccerOnPolicyRunner", empirical_normalization=True)
                ),
                T2WalkAgentCfg=lambda: copy.deepcopy(original),
                exploration=NS(walk_symmetry="soccer_mirror"),
            ),
        )()
        agent.apply_training_stage("walk")
        self.assertEqual(agent.runner_class_name, "SoccerOnPolicyRunner")
        self.assertTrue(agent.empirical_normalization)
        self.assertEqual(agent.algorithm.class_name, "PPO")
        self.assertEqual(agent.algorithm.entropy_coef, 0.005)
        self.assertEqual(agent.algorithm.symmetry_cfg.data_augmentation_func, "soccer_mirror")
        self.assertEqual(original.algorithm.class_name, "AMPPPO")


@unittest.skipIf(torch is None, "PyTorch required")
class WalkTensorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        core = load_file("walk_soccer", "legged_lab/mdp/soccer.py")
        cls.motion = load_file("walk_motion", "legged_lab/mdp/t2_dribble.py")
        cls.env_class = build_classes(core, cls.motion)

    def test_no_iteration_schedule_world_command_and_manual_override(self):
        env = fixture(self.env_class, "walk", 512)
        ids = torch.arange(512)
        env.robot.data.root_quat_w[:, 3] = math.pi / 2  # fixture 用后三列代替欧拉角
        for i in (0, 1500, 10000):
            env.set_training_iteration(i)
            with torch.random.fork_rng():
                torch.manual_seed(12)
                env._sample_commands(ids)
            if i == 0:
                first = env.command.clone()
            torch.testing.assert_close(env.command, first)
        local = env.command_generator.command
        torch.testing.assert_close(env.command[:, 0], -local[:, 1], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(env.command[:, 1], local[:, 0], atol=1e-6, rtol=1e-5)
        self.assertTrue((local[:, 2].abs() > 1).any())
        self.assertTrue((local[:, 0] < -0.5).any())
        self.assertTrue((local[:, 1].abs() > 0.5).any())
        self.assertTrue((local == 0).all(1).any())
        self.assertTrue(((env.command_remaining >= 8) & (env.command_remaining <= 12)).all())
        env.set_walk_velocity((0.8, 0))
        torch.testing.assert_close(local[0], torch.tensor([0.0, -0.8, 0.0]), atol=1e-6, rtol=1e-5)

    def test_walk_mirror_round_trip_with_different_running_scales(self):
        env = fixture(self.env_class, "walk")
        norm = load_file("walk_norm", "rsl_rl/rsl_rl/modules/normalizer.py").EmpiricalNormalization([321])
        norm(torch.randn(16, 321))
        norm.eval()
        env.walk_obs_normalizer = norm
        raw = torch.randn(4, 3, 107)
        raw[..., -4:] = 0
        obs, actions = norm(raw.flatten(1)), torch.randn(4, 31)
        mirror = self.motion.walk_symmetry
        x, a = mirror(env, obs, actions)
        self.assertEqual(tuple(x.shape), (8, 321))
        torch.testing.assert_close(a[4:, 2], actions[:, 9])
        torch.testing.assert_close(a[4:, 3], -actions[:, 10])
        torch.testing.assert_close(a[4:, 0], -actions[:, 0])
        torch.testing.assert_close(norm.inverse(x[4:]).view(4, 3, 107)[..., -6], -raw[..., -6])
        xx, aa = mirror(env, x[4:], a[4:])
        torch.testing.assert_close(xx[4:], obs)
        torch.testing.assert_close(aa[4:], actions)
        self.assertEqual(norm.count.item(), 16)

    def test_reference_reset_only_changes_selected_rows_and_body_joints(self):
        env = fixture(self.env_class, "walk")
        ids = torch.tensor([1, 3])
        body = torch.tensor([2, 3, 4, 5, 9, 10, 11, 12, *range(16, 31)])
        env._walk_body_ids = env._amp_joints = body
        env.robot.data.joint_pos_limits = env.robot.data.soft_joint_pos_limits
        env.cfg.walk.position_offset = (0.0, 0.0)
        env.cfg.walk.root_velocity = ((0.0, 0.0),) * 6
        env.scene.env_origins[ids, 2] = torch.tensor([1.0, 2.0])
        ref = torch.zeros(2, 71)
        ref[:, :2] = 40
        ref[:, 2], ref[:, 6] = 0.9, 1
        ref[:, 7:30], ref[:, 48:71] = 0.4, 0.7
        ref[:, 42:48] = torch.arange(6)
        env.walk_experts = NS(sample_reset=lambda n: ref)
        for p in (0.0, 1.0):
            env.cfg.walk.rsi_probability = p
            q, dq, root = torch.zeros(2, 31), torch.zeros(2, 31), torch.zeros(2, 13)
            root[:, 3] = 1
            env.filtered_lin_vel.fill_(1)
            env._prepare_robot_reset(ids, root, q, dq)
            torch.testing.assert_close(env.filtered_lin_vel[:, 0], torch.tensor([1.0, 0.0, 1.0, 0.0]))
            torch.testing.assert_close(root[:, :2], torch.zeros(2, 2))
            torch.testing.assert_close(root[:, 2], p * torch.tensor([1.95, 2.95]))
            torch.testing.assert_close(root[:, 7:], p * ref[:, 42:48])
            torch.testing.assert_close(q[:, body], p * ref[:, 7:30])
            torch.testing.assert_close(dq[:, body], p * ref[:, 48:71])
            self.assertFalse(q[:, [0, 1, 6, 7, 8, 13, 14, 15]].any())

    def test_tracking_termination_excludes_timeout_and_standing(self):
        env = fixture(self.env_class, "walk")
        env.command_generator.command[0] = 0
        env.contact.data.net_forces_w_history[:3, :, :, 2] = 10
        env.episode_length_buf[2] = env.max_episode_length
        state = env._geometry()
        state["fallen"] = torch.zeros(4, dtype=torch.bool)
        env.yaw_target[3] = 0.7
        for _ in range(26):
            env._advance_walk(state)
        env.soccer_state = state
        self.assertEqual(state["task_failure"].tolist(), [False, True, True, True])
        self.assertEqual(self.motion.walk_termination(env).tolist(), [False, True, False, True])
