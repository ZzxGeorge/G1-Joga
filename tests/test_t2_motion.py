"""CPU 轨迹回放测试，不启动 Isaac 或训练。"""

import math
import unittest
from types import SimpleNamespace

from test_joga_soccer import load_file, stage_value, torch
from test_t2_collection import build_classes, fixture, walk_tracking
from test_t2_dribble_stages import extract_class, make_config

if torch is not None:
    core = load_file("motion_core", "legged_lab/mdp/soccer.py")
    dribble = load_file("motion_rewards", "legged_lab/mdp/t2_dribble.py")
    norm = load_file("motion_normalization", "rsl_rl/rsl_rl/modules/normalizer.py")


class StageTest(unittest.TestCase):
    def test_stage_isolation_and_progression(self):
        c = make_config()
        self.assertEqual(c.curriculum.stage, "walk")
        for name, distance, dr, pushes in (
            ("walk", None, True, True),
            ("chase", 4, False, False),
            ("carry", 2.5, False, False),
            ("turn", 3, True, False),
            ("full", 5.5, True, True),
        ):
            c.apply_training_stage("touch")
            c.apply_training_stage(name)
            self.assertEqual(getattr(c.curriculum, name).lost_distance_m, distance)
            self.assertEqual(c.mask_ball_observations, name == "walk")
            self.assertEqual(c.domain_randomization, dr)
            self.assertEqual(c.domain_rand.push_interval_s[0] < 10, pushes)
            if name == "walk":
                self.assertEqual(c.reward.track_lin_vel_x_exp.weight, 3)
                self.assertEqual(c.reward.termination_penalty.weight, -1000)
                self.assertEqual(c.walk.commands.num_cases, 5)
                self.assertEqual(c.locomotion_amp.hidden_dims, (1024, 512, 256))
                self.assertFalse(hasattr(c.reward, "ball_in_zone"))
                continue
            self.assertIsNone(c.walk.commands)
            self.assertEqual(c.locomotion_amp.hidden_dims, (512, 256))
            self.assertEqual(c.reward.ball_velocity_match.weight, 0)
            self.assertEqual(c.reward.ball_in_zone.weight, 0)
            self.assertEqual(c.reward.fall.weight, -5)
            self.assertEqual(c.reward.joint_progress.weight, 3 if name in ("carry", "turn", "full") else 0)
            self.assertEqual(c.reward.robot_velocity_tracking.weight, 0)
            self.assertEqual(c.reward.first_valid_touch.weight, {"chase": 1, "carry": 0.3}.get(name, 0))
        c.apply_training_stage("legacy_full")
        self.assertEqual(c.reward.ball_velocity_match.weight, 2)
        self.assertEqual(c.reward.joint_progress.weight, 0)
        self.assertFalse(c.resample_after_reward)
        self.assertEqual(c.curriculum.walk.command_schedule, ())
        self.assertEqual(stage_value(c.curriculum.turn.command_schedule, 1500), (1.2, 60))
        self.assertEqual(stage_value(c.curriculum.turn.command_schedule, 3000), (1.2, 90))


@unittest.skipIf(torch is None, "PyTorch required")
class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.cfg = make_config()
        self.cfg.apply_training_stage("carry")

        class Base:
            def _zeros(self, *shape, dtype=torch.float):
                return torch.zeros(2, *shape, dtype=dtype)

            def _allocate_buffers(self):
                self.previous_ball_contact = self._zeros(dtype=torch.bool)

            def _update_events(self, state):
                self.soccer_state = state

        cls = extract_class(
            "legged_lab/envs/booster/t2_dribble_env.py",
            "T2DribbleEnv",
            dict(
                SoccerBaseEnv=Base,
                torch=torch,
                math=math,
                stage_value=stage_value,
                SoccerStepTracker=core.SoccerStepTracker,
                DribbleMotion=dribble.DribbleMotion,
                advance_dribble_exploration=dribble.advance_dribble_exploration,
            ),
        )
        self.env = env = cls()
        env.cfg, env.step_dt = self.cfg, 0.02
        env.num_actor_obs_per_step = 107
        env.cfg.robot = SimpleNamespace(history_length=3, terminate_torso_height_m=0.5)
        env.cfg.ball.radius_m, env.cfg.ball.ground_tolerance_m = 0.11, 0.04
        env._allocate_buffers()
        z = env._zeros
        root = torch.tensor([[0.0, 0.0, 1.0], [20.0, 0.0, 1.0]])
        ball = root + torch.tensor([0.5, 0.0, -0.89])
        env.robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=root))
        env.ball = SimpleNamespace(data=SimpleNamespace(root_pos_w=ball))
        env.scene = SimpleNamespace(env_origins=z(3))
        self.s = dict(
            command=torch.tensor([[0.6, 0.0, 0.0]] * 2),
            yaw=z(),
            base_pos_w=root,
            ball_pos_w=ball,
            base_vel_w=z(3),
            ball_vel_w=z(3),
            foot_pos_w=z(2, 3),
            foot_vel_w=z(2, 3),
            ground_contact=z(2).bool(),
            first_ground_contact=z(2).bool(),
            swing_peak=z(2),
            torso_gravity=torch.tensor([[0.0, 0.0, -1.0]] * 2),
            fallen=z().bool(),
            foot_ball_touch=z().bool(),
            nearest_foot_distance=z() + 0.4,
        )

    def advance(self, frames=1):
        s, e = self.s, self.env
        for _ in range(frames):
            s["ball_pos_yaw"] = s["ball_pos_w"] - s["base_pos_w"]
            e._update_events(s)
            e.previous_ball_contact[:] = s["foot_ball_touch"]

    def test_walk_prefers_moving_and_logs_without_a_ball(self):
        self.env = fixture(build_classes(core, dribble), "walk", 2)
        data = self.env.robot.data
        data.root_lin_vel_w.zero_()
        data.root_lin_vel_w[0, 0] = 0.6
        data.root_lin_vel_b.copy_(data.root_lin_vel_w)
        for _ in range(50):
            state = self.env._geometry()
            state["fallen"] = torch.zeros(2, dtype=torch.bool)
            self.env._update_events(state)
        score = walk_tracking(self.env)
        self.assertGreater(score[0] - score[1], 4)
        log = {}
        self.env.motion.log(log, torch.arange(2), torch.zeros(2, dtype=torch.bool))
        self.assertEqual(log["Locomotion/standstill_rate"].tolist(), [0, 1])
        self.assertNotIn("Dribble/controlled_distance", log)

    def test_chase_does_not_target_standing_at_a_stationary_near_ball(self):
        self.cfg.apply_training_stage("chase")
        self.env._allocate_buffers()
        self.s["base_vel_w"][0, 0] = 0.35
        self.advance()
        self.assertGreater(self.s["chase_velocity"][0], self.s["chase_velocity"][1])
        self.s["ball_vel_w"][:, 0] = 0.5
        self.advance()
        self.assertAlmostEqual(self.s["chase_target"][0, 0].item(), 0.56, places=5)

    def test_world_motion_and_distance_gate(self):
        s = self.s
        s["ball_vel_w"][:, 0] = 0.6
        s["base_vel_w"][0, 0] = 0.6
        self.advance(50)
        self.assertGreater(s["joint_progress"][0], 0.97)
        self.assertEqual(s["joint_progress"][1], 0)
        s["ball_pos_w"][0, 0] = 3
        self.advance()
        self.assertLess(s["controlled_velocity"][0], 0.001)
        self.assertEqual(s["controlled_velocity"][1], 1)
        self.assertAlmostEqual(s["chase_target"][0, 0].item(), 1.2, places=5)
        self.assertEqual(self.env._ball_is_lost(s).tolist(), [True, False])
        self.cfg.apply_training_stage("walk")
        self.assertFalse(self.env._ball_is_lost(s).any())
        self.cfg.apply_training_stage("carry")
        s["command"].zero_()
        s["ball_pos_w"][:] = s["base_pos_w"]
        self.advance()
        self.assertFalse(s["joint_progress"].any())
        for value in s.values():
            self.assertTrue(torch.isfinite(value).all())

    def test_independent_touches_and_follow_up(self):
        s = self.s
        s["foot_ball_touch"][:] = True
        self.advance(11)
        self.assertTrue(s["dribble_first_valid_touch"].all())
        self.advance(18)
        self.assertEqual(self.env.motion.buffers["count"].tolist(), [1, 1])
        s["foot_ball_touch"][:] = False
        self.advance(5)
        s["base_pos_w"][0, 0] += 0.2
        s["ball_pos_w"][0, 0] += 0.2
        s["foot_ball_touch"][:] = True
        self.advance(11)
        self.assertEqual(s["repeat_touch"].tolist(), [True, False])
        self.assertAlmostEqual((dribble.repeat_touch(self.env) * 0.02)[0].item(), 1)
        self.advance(10)
        self.assertFalse(s["repeat_touch"].any())
        log = {}
        self.env.motion.log(log, torch.arange(2), torch.zeros(2, dtype=torch.bool))
        self.assertEqual(log["Dribble/second_touch_rate"].tolist(), [1, 0])
        self.assertAlmostEqual(log["Dribble/post_touch_displacement"][0].item(), 0.2)
        self.assertNotIn("Dribble/recovery_time", log)
        self.env.motion.reset(torch.tensor([0]))
        self.assertEqual(self.env.motion.buffers["count"].tolist(), [0, 1])

    def test_repeat_requires_release_and_stable_confirmation(self):
        s = self.s
        s["foot_ball_touch"][:] = True
        self.advance(16)
        s["base_pos_w"][:, 0] += 0.3
        s["ball_pos_w"][:, 0] += 0.3
        s["foot_ball_touch"][:] = False
        self.advance(1)
        s["foot_ball_touch"][:] = True
        self.advance(12)
        self.assertEqual(self.env.motion.buffers["count"].tolist(), [1, 1])
        s["foot_ball_touch"][:] = False
        self.advance(6)
        s["foot_ball_touch"][:] = True
        self.advance(2)
        s["fallen"][0] = True
        s["ball_pos_w"][1, 2] = 0.4
        self.advance(11)
        self.assertEqual(self.env.motion.buffers["count"].tolist(), [1, 1])

    def test_step_requires_foot_and_body_displacement(self):
        s = self.s
        s["ground_contact"][:] = True
        self.advance()
        for side in (0, 1):
            s["first_ground_contact"].zero_()
            s["ground_contact"][:, side] = False
            self.advance(7)
            s["base_pos_w"][0, 0] += 0.08
            s["foot_pos_w"][:, side, 0] += 0.15
            s["swing_peak"][:, side] = 0.06
            s["ground_contact"][:, side] = True
            s["first_ground_contact"][:, side] = True
            self.advance()
            self.assertEqual(s["valid_step"].tolist(), [True, False])
            self.assertEqual(s["alternating_steps"].tolist(), [bool(side), False])

    def test_rolling_spawn_mixture(self):
        cfg = self.cfg.curriculum
        draw = torch.tensor([0.0, 0.39, 0.41, 0.64, 0.8])
        xy, v = dribble.sample_dribble_ball(
            cfg.chase, cfg, torch.ones(5, 2), torch.zeros(5, 3), draw, lambda bounds, n: torch.full((n,), bounds[0])
        )
        torch.testing.assert_close(xy[:, 0], torch.tensor([0.7, 0.7, 0.4, 0.4, 1.0]))
        torch.testing.assert_close(v[:, 0], torch.tensor([0.2, 0.2, 0.0, 0.0, 0.0]))
        self.assertFalse(v[:, 1:].any())

    def test_norm_handoff_and_export(self):
        cls = extract_class(
            "rsl_rl/rsl_rl/runners/soccer_on_policy_runner.py", "SoccerOnPolicyRunner", {"OnPolicyRunner": object}
        )
        r = cls.__new__(cls)
        r.env = self.env
        r.normalize_initial_observations = True
        r.obs_normalizer = norm.EmpiricalNormalization([321])
        r.privileged_obs_normalizer = norm.EmpiricalNormalization([342])
        for obj in (r.obs_normalizer, r.privileged_obs_normalizer):
            obj.std_floor = self.env.normalization_floor(obj._std)
            obj._var.fill_(0.0001)
            obj._std.fill_(0.01)
            obj.count.fill_(100000001)
        r._adapt_stage_statistics()
        for obj in (r.obs_normalizer, r.privileged_obs_normalizer):
            self.assertEqual(obj.count.item(), 1000000)
            self.assertAlmostEqual(obj._var[0, 0].item(), 0.0001)
            x = torch.zeros((4, obj._std.shape[-1]))
            x[:, 100] = 1
            y = obj(x)
            self.assertLess(y[0, 100].item(), 3)
            for offset in (0, 107, 214):
                self.assertAlmostEqual(obj._std[0, offset + 100].item(), 0.35)
                self.assertEqual(obj._std[0, offset + 106].item(), 0.5)
            if x.shape[1] == 342:
                self.assertTrue((obj._std[0, -6:] == 0.5).all())
            self.assertNotIn("std_floor", obj.state_dict())
            obj.eval()
            torch.testing.assert_close(torch.jit.script(obj)(x), obj(x))
