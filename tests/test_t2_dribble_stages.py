"""T2 stage isolation, bounded exploration rewards and checkpoint handoff on CPU."""

import argparse
import ast
import copy
import functools
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from test_joga_soccer import ROOT, class_values, load_file, torch

CFG = "legged_lab/envs/booster/t2_dribble_cfg.py"
WALK = "legged_lab/envs/booster/t2_walk_cfg.py"
cli = load_file("dribble_stage_cli_test", "legged_lab/utils/cli_args.py")
if torch is not None:
    rewards = load_file("dribble_stage_rewards_test", "legged_lab/mdp/t2_dribble.py")


def extract_class(relative, name, namespace):
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.decorator_list = []
    exec(compile(ast.Module(body=[cls], type_ignores=[]), relative, "exec"), namespace)
    return namespace[name]


@functools.lru_cache(maxsize=1)
def walk_sources():
    """用真实 T2 步态参数构造无 Isaac 依赖的配置对象。"""
    tree = ast.parse((ROOT / WALK).read_text(encoding="utf-8"))
    classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}

    def value(node):
        if isinstance(node, ast.Call):
            return SimpleNamespace(**{k.arg: value(k.value) for k in node.keywords})
        if isinstance(node, ast.List):
            return [value(i) for i in node.elts]
        if isinstance(node, ast.Dict):
            return {value(k): value(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, (ast.Name, ast.Attribute)):
            return ast.unparse(node)
        return ast.literal_eval(node)

    def read(name):
        cfg = SimpleNamespace()
        for item in classes[name].body:
            if isinstance(item, (ast.AnnAssign, ast.Assign)):
                key = item.target.id if isinstance(item, ast.AnnAssign) else item.targets[0].id
                if key not in ("amp_motion_files", "min_normalized_std", "sim"):
                    setattr(cfg, key, value(item.value))
        return cfg

    env = read("T2WalkFlatEnvCfg")
    env.reward = read("T2RewardCfg")
    return env, read("T2WalkAgentCfg")


def make_config():
    """Evaluate literal stage values and the production apply method, without Isaac imports."""
    defaults = class_values(CFG, "T2DribbleStageCfg")
    curriculum = class_values(CFG, "T2DribbleCurriculumCfg")
    for name in ("walk", "chase", "carry", "turn", "full", "touch", "straight", "legacy_full"):
        curriculum[name] = SimpleNamespace(**(copy.deepcopy(defaults) | curriculum[name]))
    weights = class_values(CFG, "T2DribbleRewardCfg")

    def make_reward():
        return SimpleNamespace(**{name: SimpleNamespace(weight=term["weight"]) for name, term in weights.items()})

    tree = ast.parse((ROOT / CFG).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "T2DribbleEnvCfg")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "apply_training_stage")
    namespace = {
        "T2WalkFlatEnvCfg": lambda: copy.deepcopy(walk_sources()[0]),
        "T2WalkAgentCfg": lambda: copy.deepcopy(walk_sources()[1]),
        "T2LocomotionAmpCfg": lambda: SimpleNamespace(**class_values(CFG, "T2LocomotionAmpCfg")),
        "T2SoccerWalkCfg": lambda: SimpleNamespace(**class_values(CFG, "T2SoccerWalkCfg")),
        "mdp": SimpleNamespace(action_rate="soccer.action_rate"),
        "exploration": SimpleNamespace(walk_termination="dribble.walk_termination"),
        "SOCCER_TERRAINS_CFG": "original_generator",
        "SoccerDomainRandCfg": lambda: SimpleNamespace(push_interval_s=(1.0, 3.0)),
        "T2DribbleRewardCfg": make_reward,
    }
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "apply_walk_cfg")
    exec(compile(ast.Module(body=[helper, method], type_ignores=[]), CFG, "exec"), namespace)
    cfg = SimpleNamespace(
        curriculum=SimpleNamespace(**curriculum),
        ball=SimpleNamespace(),
        commands=SimpleNamespace(),
        scene=SimpleNamespace(),
        domain_rand=SimpleNamespace(),
    )
    cfg.apply_training_stage = lambda stage=None: namespace["apply_training_stage"](cfg, stage)
    cfg.apply_training_stage()
    return cfg


class DribbleStageConfigurationTest(unittest.TestCase):
    def test_three_stages_restore_parameters_without_leaking_touch_overrides(self):
        cfg = make_config()
        cfg.apply_training_stage("touch")
        self.assertEqual(cfg.curriculum.stage, "touch")
        self.assertEqual(cfg.scene.terrain_type, "plane")
        self.assertFalse(cfg.domain_randomization)
        self.assertEqual(cfg.reward.first_valid_touch.weight, 2.0)
        self.assertEqual(cfg.commands.standing_probability, 0)
        cfg.apply_training_stage("straight")
        self.assertTrue(cfg.domain_randomization)
        self.assertEqual(cfg.domain_rand.push_interval_s, (1e6, 1e6))
        self.assertEqual(cfg.reward.first_valid_touch.weight, 0.5)
        cfg.apply_training_stage("legacy_full")
        self.assertEqual(cfg.scene.terrain_generator, "original_generator")
        self.assertEqual(cfg.ball.initial_distance_range_m, (0.4, 1.0))
        self.assertEqual(cfg.commands.speed_range_m_s, (0.0, 2.0))
        self.assertEqual(cfg.scene.max_episode_length_s, 20)
        self.assertEqual(cfg.domain_rand.push_interval_s, (1.0, 3.0))
        self.assertTrue(cfg.observation_noise)
        self.assertEqual(cfg.reward.pose.weight, 1)
        self.assertEqual(cfg.reward.action_rate.weight, -0.1)
        self.assertEqual(cfg.reward.first_valid_touch.weight, 0)
        self.assertEqual(cfg.reward.approach_progress.weight, 0)
        self.assertEqual(cfg.reward.fall.weight, -5)
        self.assertEqual(cfg.curriculum.resampling_s[-1], (18000, (2.0, 8.0)))

    def test_cli_is_task_specific_and_uses_separate_stage_log_roots(self):
        parser = argparse.ArgumentParser()
        cli.add_t2_dribble_args(parser)
        args = parser.parse_args(["--dribble_stage", "straight"])
        agent = SimpleNamespace(experiment_name="old")
        cfg = make_config()
        cli.update_t2_dribble_cfg(cfg, args, agent)
        self.assertEqual(agent.experiment_name, "t2_soccer_dribble_straight")
        self.assertEqual(cfg.curriculum.stage, "straight")
        with self.assertRaisesRegex(ValueError, "only supported"):
            cli.update_t2_dribble_cfg(SimpleNamespace(), args)
        with self.assertRaises(ValueError):
            cfg.apply_training_stage("unknown")


@unittest.skipIf(torch is None, "PyTorch required")
class DribbleExplorationTest(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(
            max_touch_tilt_deg=35,
            touch_confirmation_s=0.2,
        )
        self.b = SimpleNamespace(
            dribble_best_distance=torch.ones(2),
            dribble_elapsed_s=torch.zeros(2),
            dribble_touch_time_s=torch.zeros(2),
            dribble_touch_age_s=torch.zeros(2),
            dribble_touch_pending=torch.zeros(2, dtype=torch.bool),
            dribble_touch_confirmed=torch.zeros(2, dtype=torch.bool),
            previous_ball_contact=torch.zeros(2, dtype=torch.bool),
        )
        self.s = {
            "torso_gravity": torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
            "dribble_safe_height": torch.ones(2, dtype=torch.bool),
            "dribble_failed": torch.zeros(2, dtype=torch.bool),
            "dribble_ground_ball": torch.ones(2, dtype=torch.bool),
            "nearest_foot_distance": torch.ones(2),
            "foot_ball_touch": torch.zeros(2, dtype=torch.bool),
        }

    def step(self, dt=0.02):
        rewards.advance_dribble_exploration(self.s, self.b, self.cfg, dt)
        self.b.previous_ball_contact[:] = self.s["foot_ball_touch"]
        return self.s["dribble_first_valid_touch"].clone()

    def test_back_and_forth_motion_cannot_repeatedly_earn_progress(self):
        total = torch.zeros(2)
        for distance in (0.8, 1.0, 0.8, 0.7):
            self.s["nearest_foot_distance"][:] = distance
            self.step()
            total += self.s["dribble_approach_progress"]
        torch.testing.assert_close(total, torch.full((2,), 0.3))
        self.s["dribble_safe_height"][0] = False
        self.s["nearest_foot_distance"][:] = 0.5
        self.step()
        torch.testing.assert_close(self.s["dribble_approach_progress"], torch.tensor([0.0, 0.2]))

    def test_touch_requires_confirmation_and_pays_once_after_release(self):
        self.s["foot_ball_touch"][0] = True
        self.assertFalse(self.step().any())
        self.s["foot_ball_touch"][:] = False
        for _ in range(9):
            self.assertFalse(self.step().any())
        self.assertEqual(self.step().tolist(), [True, False])
        self.s["foot_ball_touch"][0] = True
        for _ in range(15):
            self.assertFalse(self.step().any())
        self.assertTrue(self.b.dribble_touch_confirmed[0])

    def test_fall_during_confirmation_cancels_the_bonus(self):
        self.s["foot_ball_touch"][:] = True
        self.step()
        self.s["dribble_failed"][0] = True
        self.s["dribble_ground_ball"][1] = False
        for _ in range(15):
            self.assertFalse(self.step().any())
        self.assertFalse(self.b.dribble_touch_confirmed.any())

    def test_tilted_or_low_body_cannot_collect_a_first_touch(self):
        self.s["foot_ball_touch"][:] = True
        self.s["torso_gravity"][0] = torch.tensor([1.0, 0.0, 0.0])
        self.s["dribble_safe_height"][1] = False
        for _ in range(15):
            self.assertFalse(self.step().any())
        self.assertFalse(self.b.dribble_touch_pending.any())

    def test_event_bonus_and_fall_cost_do_not_shrink_with_policy_dt(self):
        for dt in (0.01, 0.02):
            env = SimpleNamespace(
                soccer_state={
                    "dribble_first_valid_touch": torch.tensor([True, False]),
                    "dribble_failed": torch.tensor([False, True]),
                    "dribble_approach_progress": torch.tensor([0.1, 0.0]),
                },
                step_dt=dt,
            )
            torch.testing.assert_close(rewards.first_valid_touch(env) * dt * 2, torch.tensor([2.0, 0.0]))
            torch.testing.assert_close(rewards.fall(env) * dt * -5, torch.tensor([0.0, -5.0]))
            torch.testing.assert_close(rewards.approach_progress(env) * dt * 6, torch.tensor([0.6, 0.0]))

    def test_reset_logs_before_clearing_and_does_not_reset_other_environments(self):
        class Base:
            def reset(self, ids):
                self.has_struck[ids] = False

        cls = extract_class(
            "legged_lab/envs/booster/t2_dribble_env.py",
            "T2DribbleEnv",
            {
                "SoccerBaseEnv": Base,
                "torch": torch,
            },
        )
        env = cls.__new__(cls)
        env.__dict__.update(self.b.__dict__)
        env.dribble_elapsed_s[:] = 1
        env.dribble_touch_confirmed[:] = True
        env.dribble_touch_time_s[:] = 0.2
        env.dribble_failed = torch.zeros(2, dtype=torch.bool)
        env.dribble_initial_in_fov = torch.ones(2, dtype=torch.bool)
        env.has_struck = torch.ones(2, dtype=torch.bool)
        env.cfg = SimpleNamespace(mask_ball_observations=False)
        env.soccer_state = {}
        env._ball_is_lost = lambda state: torch.zeros(2, dtype=torch.bool)
        env.gait = SimpleNamespace(reset=lambda ids: None)
        env.motion = SimpleNamespace(reset=lambda ids: None, log=lambda *args: None)
        env.max_episode_length_s = 8
        env.extras = {"log": {}}
        env._locomotion_only = False
        env.foot_ids = [0, 1]
        env.robot = SimpleNamespace(data=SimpleNamespace(body_pos_w=torch.zeros(2, 2, 3)))
        env.ball = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[0.9, 0.0, 0.0], [0.8, 0.0, 0.0]])))
        env._camera_ball = lambda: (None, torch.ones(2, dtype=torch.bool))
        env.reset(torch.tensor([0]))
        self.assertEqual(env.extras["log"]["Dribble/first_touch_rate"], 1)
        self.assertAlmostEqual(env.extras["log"]["Dribble/time_to_touch_capped_s"].item(), 0.2)
        self.assertFalse(env.dribble_touch_confirmed[0])
        self.assertTrue(env.dribble_touch_confirmed[1])
        self.assertAlmostEqual(env.dribble_best_distance[0].item(), 0.9)
        self.assertEqual(env.dribble_elapsed_s[1], 1)

    def test_late_episode_metrics_are_logged_with_per_episode_weighting(self):
        tree = ast.parse((ROOT / "rsl_rl/rsl_rl/runners/on_policy_runner.py").read_text(encoding="utf-8"))
        loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For) and ast.unparse(n.target) == "key")
        values = {}
        namespace = {
            "locs": {
                "ep_infos": [
                    {"Curriculum/dribble_stage": 0.0},
                    {"Dribble/first_touch_rate": torch.tensor([1.0, 0.0, 1.0])},
                    {"Dribble/first_touch_rate": torch.tensor([0.0])},
                ],
                "it": 0,
            },
            "torch": torch,
            "ep_string": "",
            "pad": 35,
            "self": SimpleNamespace(
                device="cpu",
                writer=SimpleNamespace(
                    add_scalar=lambda name, value, iteration: values.update({name: value.item()}),
                ),
            ),
        }
        exec(compile(ast.Module(body=[loop], type_ignores=[]), "on_policy_runner.py", "exec"), namespace)
        self.assertEqual(values["Dribble/first_touch_rate"], 0.5)


@unittest.skipIf(torch is None, "PyTorch required")
class DribbleCheckpointTest(unittest.TestCase):
    def make_runner(self, stage):
        class CheckpointIO:
            """Small real torch state I/O surface, without importing the simulator/PPO stack."""

            def save(self, path, infos):
                torch.save(
                    {
                        "infos": infos,
                        "weight": self.weight.clone(),
                        "norm": self.norm.clone(),
                        "optimizer": self.optimizer.clone(),
                        "iter": self.current_learning_iteration,
                    },
                    path,
                )

            def load(self, path, load_optimizer=True):
                data = torch.load(path, weights_only=False)
                self.weight, self.norm = data["weight"], data["norm"]
                if load_optimizer:
                    self.optimizer = data["optimizer"]
                self.current_learning_iteration = data["iter"]
                return data["infos"]

        cls = extract_class(
            "rsl_rl/rsl_rl/runners/soccer_on_policy_runner.py",
            "SoccerOnPolicyRunner",
            {
                "OnPolicyRunner": CheckpointIO,
            },
        )
        runner = cls.__new__(cls)
        runner.current_learning_iteration = 50
        runner.weight, runner.norm, runner.optimizer = (torch.tensor([v]) for v in (1.0, 2.0, 3.0))
        env = SimpleNamespace(
            cfg=SimpleNamespace(
                curriculum=SimpleNamespace(stage=stage),
                robot=SimpleNamespace(model_name="t2"),
                skill="dribble",
                perception_mode="dr",
            ),
            training_steps=1200,
            iteration=50,
            num_envs=2,
            device="cpu",
            pam=None,
            reset=lambda ids: None,
            _update_observations=lambda ids: None,
        )

        def set_iteration(iteration):
            env.training_steps, env.iteration = iteration * 24, iteration

        env.set_training_iteration = set_iteration
        runner.env = env
        return runner

    def test_new_stage_loads_policy_normalization_without_optimizer_or_clock(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            self.make_runner("touch").save(path)
            runner = self.make_runner("straight")
            runner.optimizer[:] = 99
            runner.weight[:] = 99
            runner.initialize_from(path)
            self.assertEqual(runner.weight.item(), 1)
            self.assertEqual(runner.norm.item(), 2)
            self.assertEqual(runner.optimizer.item(), 99)
            self.assertEqual(runner.current_learning_iteration, 0)
            self.assertEqual(runner.env.training_steps, 0)

    def test_wrong_stage_or_robot_is_rejected_before_mutating_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            source = self.make_runner("touch")
            source.save(path)
            target = self.make_runner("full")
            target.weight[:] = 99
            with self.assertRaisesRegex(ValueError, "Checkpoint stage"):
                target.load(path)
            self.assertEqual(target.weight.item(), 99)
            target.env.cfg.robot.model_name = "g1"
            with self.assertRaisesRegex(ValueError, "robot models"):
                target.initialize_from(path)
            self.assertEqual(target.weight.item(), 99)

    def test_same_stage_resume_retains_training_clock_and_optimizer(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            self.make_runner("touch").save(path)
            runner = self.make_runner("touch")
            runner.optimizer[:] = 99
            runner.load(path)
            self.assertEqual(runner.optimizer.item(), 3)
            self.assertEqual(runner.env.training_steps, 1200)
            self.assertEqual(runner.current_learning_iteration, 50)

    def test_original_full_is_playable_but_cannot_silently_resume_with_new_rewards(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.pt"
            self.make_runner("full").save(path)
            data = torch.load(path, weights_only=False)
            del data["infos"]["joga_dribble_version"]
            for pre_stage in (False, True):
                if pre_stage:
                    del data["infos"]["joga_dribble_stage"]
                torch.save(data, path)
                self.make_runner("full").load(path, load_optimizer=False)
                with self.assertRaisesRegex(ValueError, "legacy_full"):
                    self.make_runner("full").load(path)
                self.make_runner("legacy_full").load(path)
                self.make_runner("chase").initialize_from(path)


if __name__ == "__main__":
    unittest.main()
