"""CPU checks for paper settings and numerically meaningful soccer behavior.

Run: python -m unittest discover -s tests -p 'test_joga*.py' -v
Tensor checks require PyTorch; paper/curriculum checks use only Python stdlib.
No Isaac Lab imports or fake simulator are used in these unit tests.
"""

import ast
import importlib.util
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def load_file(name, relative_path):
    module_spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def class_values(relative_path, class_name):
    """Read literal configuration values without importing Isaac Sim.

    This verifies the task cfg files themselves, rather than a second table of
    supposedly equivalent paper values. Simulator integration is checked by smoke_soccer.py.
    """
    tree = ast.parse((ROOT / relative_path).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    values = {}
    for item in node.body:
        if isinstance(item, ast.AnnAssign):
            name, value = item.target.id, item.value
        elif isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
            name, value = item.targets[0].id, item.value
        else:
            continue
        if isinstance(value, ast.Call):
            fields = {}
            for keyword in value.keywords:
                try:
                    fields[keyword.arg] = ast.literal_eval(keyword.value)
                except ValueError:
                    pass
            values[name] = fields
        else:
            try:
                values[name] = ast.literal_eval(value)
            except ValueError:
                pass
    return values


BASE = "legged_lab/envs/booster/soccer_base_cfg.py"
AGENT = class_values(BASE, "SoccerBaseAgentCfg")
ROBOT = class_values(BASE, "SoccerRobotCfg")
BALL = class_values(BASE, "SoccerBallCfg")
DOMAIN_RAND = class_values(BASE, "SoccerDomainRandCfg")
SKILLS = {"dribble": "Dribble", "pass": "Pass", "shoot": "Shoot", "receive": "Receive"}
CURRICULA = {}
COMMANDS = {}
REWARD_WEIGHTS = {}
for skill, title in SKILLS.items():
    path = f"legged_lab/envs/booster/t2_{skill}_cfg.py"
    CURRICULA[skill] = class_values(path, f"T2{title}CurriculumCfg")
    COMMANDS[skill] = class_values(path, f"T2{title}CommandsCfg")
    REWARD_WEIGHTS[skill] = {name: term["weight"] for name, term in class_values(path, f"T2{title}RewardCfg").items()}
stage_value = load_file("joga_test_curriculum", "legged_lab/utils/curriculum.py").stage_value
try:
    import torch
except ImportError:
    torch = None
if torch is not None and not hasattr(torch, "Tensor"):
    raise RuntimeError("Incomplete PyTorch installation; finish installing dependencies before running tests.")
if torch is not None:
    mdp = load_file("joga_test_mdp", "legged_lab/mdp/soccer.py")
    exploration = load_file("t2_dribble_test_mdp", "legged_lab/mdp/t2_dribble.py")
    envelope = load_file("joga_test_envelope", "legged_lab/assets/booster_t2/torque_envelope.py")


class PaperSettingsTest(unittest.TestCase):
    def test_table_iv(self):
        env = class_values("legged_lab/envs/booster/t2_dribble_cfg.py", "T2DribbleEnvCfg")
        self.assertEqual(env["scene"]["num_envs"], 16384)
        self.assertEqual(AGENT["num_steps_per_env"], 24)
        self.assertEqual((AGENT["algorithm"]["num_learning_epochs"], AGENT["algorithm"]["num_mini_batches"]), (5, 4))
        self.assertEqual(AGENT["algorithm"]["entropy_coef"], 0.01)
        self.assertTrue(AGENT["empirical_normalization"])
        self.assertEqual(env["sim"]["dt"] * env["sim"]["decimation"], 0.02)
        self.assertEqual(ROBOT["history_length"], 3)

    def test_all_dribble_boundaries(self):
        for iteration, expected in (
            (0, (7, 7)),
            (9999, (7, 7)),
            (10000, (5, 7)),
            (13999, (5, 7)),
            (14000, (3, 7)),
            (17999, (3, 7)),
            (18000, (2, 8)),
        ):
            with self.subTest(iteration=iteration):
                self.assertEqual(stage_value(CURRICULA["dribble"]["resampling_s"], iteration), expected)

    def test_strike_reward_boundaries(self):
        for skill in ("pass", "shoot"):
            for iteration, expected in ((0, 1.5), (399, 1.5), (400, 1.0), (1199, 1.0), (1200, 0.5)):
                self.assertEqual(stage_value(CURRICULA[skill]["zone_weight"], iteration), expected)

    def test_pass_does_not_acquire_shoot_speeds(self):
        self.assertEqual(stage_value(CURRICULA["pass"]["speed_m_s"], 20000), (3, 5))
        self.assertEqual(stage_value(CURRICULA["shoot"]["speed_m_s"], 13999), (5, 10))
        self.assertEqual(stage_value(CURRICULA["shoot"]["speed_m_s"], 14000), (6, 12))

    def test_receive_stages_are_independent(self):
        stages = CURRICULA["receive"]
        for iteration, expected in ((4999, 0), (5000, 0.35), (10000, 0.55), (15000, 0.70)):
            self.assertEqual(stage_value(stages["side_threshold"], iteration), expected)
        self.assertEqual(stage_value(stages["settle_s"], 20000), 2)
        self.assertEqual(stage_value(stages["distance_m"], 20000), (1.8, 5.0))
        self.assertEqual(stage_value(stages["speed_m_s"], 20000), (2.6, 5.5))
        self.assertEqual(stage_value(stages["bearing_deg"], 20000), 45)

    def test_invalid_curriculum(self):
        with self.assertRaises(ValueError):
            stage_value(CURRICULA["dribble"]["resampling_s"], -1)
        with self.assertRaises(ValueError):
            stage_value(((0, 1), (0, 2)), 0)

    def test_passing_shooting_reward_difference(self):
        self.assertEqual(REWARD_WEIGHTS["pass"], REWARD_WEIGHTS["shoot"])
        self.assertEqual(COMMANDS["pass"]["loft_penalty"], 0.2)
        self.assertEqual(COMMANDS["shoot"]["loft_penalty"], 0)

    def test_ball_shell_inertia_and_dr_units(self):
        self.assertAlmostEqual((2 / 3) * BALL["mass_kg"] * BALL["radius_m"] ** 2, 0.003468666666666667)
        self.assertEqual(DOMAIN_RAND["torso_com_offset_m"][2], (-0.03, 0.03))
        self.assertEqual(DOMAIN_RAND["ball_delay_mean_ms"], 60.0)
        self.assertEqual(DOMAIN_RAND["ball_delay_std_ms"], 20.0)

    def test_t2_model_and_observation_dimensions(self):
        root = ET.parse(ROOT / "legged_lab/assets/booster_t2/T2_v1p2_31dof.urdf").getroot()
        joints = tuple(j.get("name") for j in root.findall("joint") if j.get("type") == "revolute")
        self.assertEqual(ROBOT["control_joint_names"], joints)
        self.assertEqual(len(joints), 31)
        self.assertEqual(3 * (14 + 3 * len(joints)), 321)

    def test_each_task_has_its_own_base_subclass(self):
        for skill, title in SKILLS.items():
            tree = ast.parse((ROOT / f"legged_lab/envs/booster/t2_{skill}_env.py").read_text(encoding="utf-8"))
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
            self.assertEqual(cls.name, f"T2{title}Env")
            self.assertEqual([ast.unparse(base) for base in cls.bases], ["SoccerBaseEnv"])
            methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
            self.assertTrue({"_sample_commands", "_curriculum"} <= methods)

    def test_base_does_not_dispatch_by_skill(self):
        source = (ROOT / "legged_lab/envs/booster/soccer_base_env.py").read_text(encoding="utf-8")
        self.assertNotIn("cfg.skill", source)
        self.assertNotIn("make_soccer_cfgs", source)
        self.assertIn("self.reward_manager.compute(self.step_dt)", source)
        self.assertIn("self.max_episode_length_s = cfg.scene.max_episode_length_s", source)

    def test_registry_uses_four_distinct_task_classes(self):
        tree = ast.parse((ROOT / "legged_lab/envs/__init__.py").read_text(encoding="utf-8"))
        registered = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "register":
                registered[ast.literal_eval(node.args[0])] = ast.unparse(node.args[1])
        for skill, title in SKILLS.items():
            self.assertEqual(registered[f"t2_soccer_{skill}"], f"T2{title}Env")


@unittest.skipIf(torch is None, "PyTorch is not installed")
class BallObservationTest(unittest.TestCase):
    def test_zero_one_two_step_latency(self):
        history, held = torch.zeros(3, 3, 4), torch.zeros(3, 3)
        latency = torch.tensor([0, 1, 2])
        for step in range(1, 4):
            obs = mdp.delayed_ball_observation(
                history, torch.full((3, 3), float(step)), torch.ones(3, dtype=torch.bool), latency, held
            )
        torch.testing.assert_close(obs[:, 0], torch.tensor([3.0, 2.0, 1.0]))
        torch.testing.assert_close(obs[:, 3], torch.ones(3))

    def test_dropout_holds_position_but_updates_visibility(self):
        h, held, latency = torch.zeros(1, 3, 4), torch.zeros(1, 3), torch.zeros(1, dtype=torch.long)
        mdp.delayed_ball_observation(h, torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([True]), latency, held)
        obs = mdp.delayed_ball_observation(h, torch.tensor([[9.0, 9.0, 9.0]]), torch.tensor([False]), latency, held)
        torch.testing.assert_close(obs, torch.tensor([[1.0, 2.0, 3.0, 0.0]]))

    def test_reset_prevents_previous_episode_detection(self):
        h, held = torch.ones(1, 3, 4), torch.ones(1, 3)
        h.zero_()
        held.zero_()
        obs = mdp.delayed_ball_observation(h, torch.ones(1, 3) * 8, torch.tensor([True]), torch.tensor([2]), held)
        torch.testing.assert_close(obs, torch.zeros(1, 4))


@unittest.skipIf(torch is None, "PyTorch is not installed")
class SoccerRewardTest(unittest.TestCase):
    def setUp(self):
        n = 2

        def z(*shape):
            return torch.zeros(n, *shape)

        self.s = {
            "ball_pos_yaw": z(3),
            "ball_vel_w": z(3),
            "command": z(3),
            "base_vel_b": z(3),
            "base_ang_vel_b": z(3),
            "joint_pos_delta": z(31),
            "has_struck": z().bool(),
            "blind_steps": z().long(),
            "nearest_foot_distance": z() + 0.2,
            "foot_vel_w": z(2, 3),
            "foot_ball_touch": z().bool(),
            "first_ground_contact": z(2).bool(),
            "ground_contact": z(2).bool(),
            "nearest_foot_same_side": z().bool(),
            "touch_count": z().long(),
            "strike_window": z().bool(),
            "loft_penalty": 0.2,
            "side_touch_latched": z().bool(),
            "in_trap_zone": z().bool(),
            "settle_time": z(),
            "settle_target": 1.0,
            "first_ball_touch": z().bool(),
            "side_alignment": z(),
            "previous_ball_speed": z(),
            "torso_gravity": z(3),
            "foot_height": z(2),
            "base_gravity": z(3),
            "joint_limit_violation": z(31),
            "self_collision_count": z(),
            "arm_ball_contact_count": z(),
            "leg_ball_contact_count": z(),
            "feet_distance_xy": z() + 0.2,
            "swing_peak": z(2),
            "action": z(31),
            "previous_action": z(31),
            "torso_ang_vel_b": z(3),
            "angular_momentum": z(3),
            "ground_force": z(2, 3),
            "pelvis_height": z() + 0.8,
            "foot_above_ball": z(2).bool(),
            "contact_foot_x_up": z(),
            "ankle_pitch_delta": z(2),
            "arm_waist_delta": z(16),
            "neck_vel": z(2),
            "neck_acc": z(2),
            "dribble_approach_progress": z(),
            "dribble_first_valid_touch": z().bool(),
            "dribble_failed": z().bool(),
        }
        for key in (
            "robot_velocity_tracking",
            "robot_forward",
            "heading_alignment",
            "standstill",
            "valid_step",
            "alternating_steps",
            "chase_velocity",
            "control_zone",
            "controlled_velocity",
            "joint_progress",
            "repeat_touch",
            "loose_ball",
        ):
            self.s[key] = z()
        self.cfg = SimpleNamespace(pose_std_moving_rad=0.6, pose_std_standing_rad=0.3)

    def terms(self):
        env = SimpleNamespace(soccer_state=self.s, cfg=SimpleNamespace(robot=self.cfg), step_dt=0.02)
        names = set().union(*(weights.keys() for weights in REWARD_WEIGHTS.values()))
        return {name: getattr(mdp if hasattr(mdp, name) else exploration, name)(env) for name in names}

    def test_zero_command_and_ball_origin_are_finite(self):
        for name, value in self.terms().items():
            self.assertEqual(tuple(value.shape), (2,), name)
            self.assertTrue(torch.isfinite(value).all(), name)

    def test_every_paper_reward_is_implemented(self):
        for weights in REWARD_WEIGHTS.values():
            self.assertFalse(set(weights) - set(self.terms()))

    def test_velocity_tracking_prefers_matching_ball_motion(self):
        self.s["command"][:, 0] = 1
        self.s["ball_vel_w"][0, 0] = 1
        values = self.terms()["ball_velocity_match"]
        self.assertEqual(values[0], 1)
        self.assertLess(values[1], values[0])

    def test_strike_gates_and_loft_penalty(self):
        self.s["strike_window"][:] = True
        self.s["has_struck"][:] = True
        self.s["ball_vel_w"][:, 2] = 2
        passing = self.terms()
        self.assertTrue((passing["ball_in_strike_zone"] == 0).all())
        self.assertTrue((passing["stay_still_after_kick"] == 1).all())
        self.s["loft_penalty"] = 0
        self.assertTrue((self.terms()["ball_exit_velocity"] > passing["ball_exit_velocity"]).all())

    def test_first_touch_and_touch_decay(self):
        self.s["foot_ball_touch"][:] = True
        self.s["touch_count"][:] = torch.tensor([1, 2])
        self.s["previous_ball_speed"][:] = 2
        self.s["first_ball_touch"][0] = True
        self.s["side_alignment"][:] = 0.8
        terms = self.terms()
        torch.testing.assert_close(terms["touch_velocity_kill"], torch.tensor([2.0, 1.0]))
        torch.testing.assert_close(terms["side_foot_first_touch"], torch.tensor([0.8, 0.0]))

    def test_trap_requires_side_contact_and_zone(self):
        self.s["side_touch_latched"][:] = True
        self.s["in_trap_zone"][0] = True
        torch.testing.assert_close(self.terms()["ball_trapped"], torch.tensor([1.0, 0.0]))

    def test_no_movement_command_disables_locomotion_penalties(self):
        self.s["foot_vel_w"][:] = 1
        self.s["first_ground_contact"][:] = True
        self.s["ground_contact"][:] = True
        for name in ("foot_clearance", "foot_swing_height", "foot_slip", "soft_landing"):
            self.assertTrue((self.terms()[name] == 0).all(), name)

    def event_buffers(self):
        s = self.s
        return SimpleNamespace(
            previous_ball_contact=torch.zeros(2, dtype=torch.bool),
            touch_count=s["touch_count"],
            has_struck=s["has_struck"],
            strike_age=torch.zeros(2),
            side_touch_latched=s["side_touch_latched"],
            settle_time=s["settle_time"],
            swing_peak=s["swing_peak"],
            previous_ground=torch.zeros(2, 2, dtype=torch.bool),
            command=s["command"],
            previous_ball_speed=s["previous_ball_speed"],
            blind_steps=s["blind_steps"],
            action=s["action"],
            previous_action=s["previous_action"],
        )

    def test_sustained_touch_is_counted_once_and_window_expires(self):
        b = self.event_buffers()
        a = SimpleNamespace(strike_window_s=0.2)
        self.s["foot_ball_touch"][:] = True
        mdp.advance_soccer_events(self.s, b, a, {}, 0.02, 0)
        self.assertTrue(self.s["first_ball_touch"].all())
        b.previous_ball_contact[:] = True
        for _ in range(11):
            mdp.advance_soccer_events(self.s, b, a, {}, 0.02, 0)
        self.assertTrue((b.touch_count == 1).all())
        self.assertFalse(self.s["first_ball_touch"].any())
        self.assertFalse(self.s["strike_window"].any())

    def test_settle_resets_after_ball_leaves_zone(self):
        b = self.event_buffers()
        self.s["foot_ball_touch"][:] = True
        self.s["side_alignment"][:] = 0.8
        self.s["in_trap_zone"][:] = True
        a = SimpleNamespace(strike_window_s=0.2)
        mdp.advance_soccer_events(self.s, b, a, {"side_threshold": 0.7}, 0.02, 0)
        torch.testing.assert_close(b.settle_time, torch.tensor([0.02, 0.02]))
        self.s["in_trap_zone"][1] = False
        mdp.advance_soccer_events(self.s, b, a, {"side_threshold": 0.7}, 0.02, 0)
        torch.testing.assert_close(b.settle_time, torch.tensor([0.04, 0.0]))

    def test_first_landing_is_an_event(self):
        b = self.event_buffers()
        self.s["ground_contact"][:] = True
        a = SimpleNamespace(strike_window_s=0.2)
        mdp.advance_soccer_events(self.s, b, a, {}, 0.02, 0)
        self.assertTrue(self.s["first_ground_contact"].all())
        b.previous_ground[:] = True
        mdp.advance_soccer_events(self.s, b, a, {}, 0.02, 0)
        self.assertFalse(self.s["first_ground_contact"].any())


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TorqueEnvelopeTest(unittest.TestCase):
    def test_positive_motion_limits_drive_but_keeps_braking(self):
        lower, upper = envelope.torque_speed_bounds(
            torch.tensor([0.0, 5.0, 10.0, 15.0]), torch.full((4,), 10.0), torch.full((4,), 100.0)
        )
        torch.testing.assert_close(lower, torch.full((4,), -100.0))
        torch.testing.assert_close(upper, torch.tensor([100.0, 50.0, 0.0, 0.0]))

    def test_negative_motion_has_mirrored_envelope(self):
        lower, upper = envelope.torque_speed_bounds(
            torch.tensor([-5.0, -10.0, -15.0]), torch.full((3,), 10.0), torch.full((3,), 100.0)
        )
        torch.testing.assert_close(lower, torch.tensor([-50.0, 0.0, 0.0]))
        torch.testing.assert_close(upper, torch.full((3,), 100.0))


if __name__ == "__main__":
    unittest.main()
