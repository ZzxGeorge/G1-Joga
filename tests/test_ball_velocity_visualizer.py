"""CPU geometry and playback command tests; no viewport/PhysX validation."""

import ast
import unittest
from types import SimpleNamespace

from test_joga_soccer import ROOT, load_file, torch

if torch is not None:
    arrows = load_file("ball_velocity_arrows_test", "legged_lab/utils/ball_velocity_visualizer.py")


@unittest.skipIf(torch is None, "PyTorch required")
class BallVelocityArrowTest(unittest.TestCase):
    def test_world_directions_and_bottom_anchor_match_arrow_endpoints(self):
        ball = torch.tensor([[0.0, 0.0, 0.11], [12.0, 0.0, 0.21], [0.0, 12.0, 0.31], [12.0, 12.0, 0.41]])
        velocity = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        shaft, tip, quat, scale, visible = arrows.velocity_arrow_transforms(ball, velocity, 0.11)
        direction = torch.stack((1 - 2 * quat[:, 3] ** 2, 2 * quat[:, 0] * quat[:, 3], torch.zeros(4)), -1)
        torch.testing.assert_close(direction, velocity, atol=1e-6, rtol=1e-6)
        tail = shaft - direction * (0.4 * scale[:, :1])
        expected = ball + velocity * 0.135
        expected[:, 2] -= 0.07
        torch.testing.assert_close(tail, expected)
        torch.testing.assert_close(tip + direction * (0.1 * scale[:, :1]), tail + direction * 0.5)
        self.assertTrue(visible.all())

    def test_zero_vertical_only_and_slow_motion_are_hidden_without_nan(self):
        ball = torch.tensor([[1.0, 2.0, 0.11]]).repeat(3, 1)
        velocity = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0], [0.01, 0.0, 0.0]])
        original = ball.clone()
        *transforms, visible = arrows.velocity_arrow_transforms(ball, velocity, 0.11)
        self.assertFalse(visible.any())
        for tensor in transforms:
            self.assertTrue(torch.isfinite(tensor).all())
        torch.testing.assert_close(ball, original)

    def test_same_scale_for_both_velocities_and_high_speed_length_cap(self):
        ball = torch.zeros(3, 3)
        velocity = torch.tensor([[0.2, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        result = arrows.velocity_arrow_transforms(ball, velocity, 0.11)
        torch.testing.assert_close(result[3][:, 0], torch.tensor([0.1, 0.5, 1.5]))
        for length_scale in (0, -1):
            with self.assertRaises(ValueError):
                arrows.velocity_arrow_transforms(ball, velocity, 0.11, meters_per_mps=length_scale)

    def test_each_marker_pair_hides_and_reappears_for_independent_environment_subsets(self):
        class Marker:
            def set_visibility(self, value):
                self.visible = value

            def visualize(self, **kwargs):
                self.data = kwargs

        renderer = arrows.BallVelocityVisualizer.__new__(arrows.BallVelocityVisualizer)
        renderer.ball_radius, renderer.meters_per_mps = 0.11, 0.5
        renderer.markers = {name: [Marker(), Marker()] for name in ("command", "actual")}
        ball = torch.tensor([[0.0, 0.0, 0.11], [12.0, 0.0, 0.11]])
        commanded = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        actual = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        renderer.update(ball, commanded, actual)
        self.assertEqual(renderer.markers["command"][0].data["translations"].shape, (1, 3))
        self.assertGreater(renderer.markers["actual"][0].data["translations"][0, 0], 11)
        renderer.update(ball, torch.zeros_like(actual), torch.zeros_like(actual))
        self.assertFalse(any(marker.visible for pair in renderer.markers.values() for marker in pair))
        renderer.update(ball, actual, commanded)
        self.assertTrue(all(marker.visible for pair in renderer.markers.values() for marker in pair))
        self.assertGreater(renderer.markers["command"][0].data["translations"][0, 0], 11)

    def test_manual_command_overrides_reset_command_without_advancing_history(self):
        tree = ast.parse((ROOT / "legged_lab/scripts/play.py").read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_override_soccer_ball_command")
        namespace = {"torch": torch}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "play.py", "exec"), namespace)
        env = SimpleNamespace(
            device="cpu",
            num_actions=31,
            command=torch.zeros(2, 3),
            command_remaining=torch.zeros(2),
            actor_history=torch.zeros(2, 3, 107),
        )
        env.get_observations = lambda: (env.actor_obs, {})
        for _ in range(2):
            env.command[:, :2] = torch.randn(2, 2)  # The command sampler ran during a reset.
            obs = namespace["_override_soccer_ball_command"](env, [1.0, -0.5])
            torch.testing.assert_close(env.command, torch.tensor([[1.0, -0.5, 0.0]]).repeat(2, 1))
            torch.testing.assert_close(obs.reshape(2, 3, 107)[:, -1, 99:102], env.command)
            self.assertEqual(env.actor_history[:, :-1].count_nonzero(), 0)


if __name__ == "__main__":
    unittest.main()
