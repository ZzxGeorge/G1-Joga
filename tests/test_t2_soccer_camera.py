"""T2 kick 相机参数与足球视觉模型的 CPU 回归检查，无需 Isaac Lab。"""

import ast
import math
import unittest
from types import SimpleNamespace

from test_joga_soccer import BASE, DOMAIN_RAND, ROOT, class_values, load_file, torch

PERCEPTION = class_values(BASE, "SoccerPerceptionCfg")
if torch is not None:
    perception = load_file("t2_camera_test_functions", "legged_lab/mdp/soccer_perception.py")
    soccer = load_file("t2_camera_test_soccer", "legged_lab/mdp/soccer.py")


class T2CameraConfigurationTest(unittest.TestCase):
    def test_parameters_match_supplied_kick_configuration(self):
        source = ast.parse((ROOT / "t2_kick_cfg.py").read_text(encoding="utf-8"))
        params = None
        for node in ast.walk(source):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "BallDelayCfg":
                params = ast.literal_eval(next(k.value for k in node.keywords if k.arg == "params"))
                break
        self.assertIsNotNone(params)
        self.assertEqual(
            PERCEPTION["camera_offset_m"] + PERCEPTION["camera_orientation_wxyz"], params["camera_local_vec"]
        )
        self.assertEqual(PERCEPTION["camera_body_name"], "head_pitch_link")
        for ours, reference in (
            ("camera_horizontal_fov_deg", "camera_hfov_deg"),
            ("camera_vertical_fov_deg", "camera_vfov_deg"),
            ("vision_fps", "vision_fps"),
            ("ball_angle_noise_scale", "ball_angle_noise_scale"),
            ("camera_body_occlusion_x", "camera_body_occlusion_x"),
            ("camera_body_occlusion_detect_prob", "camera_body_occlusion_detect_prob"),
        ):
            self.assertEqual(PERCEPTION[ours], params[reference])
        self.assertEqual(DOMAIN_RAND["ball_delay_mean_ms"], params["mean_delay_ms"])
        self.assertEqual(DOMAIN_RAND["ball_delay_std_ms"], params["std_delay_ms"])
        self.assertEqual(DOMAIN_RAND["ball_delay_max_steps"], 19)

    def test_all_four_tasks_use_shared_t2_perception(self):
        for skill, title in (("dribble", "Dribble"), ("pass", "Pass"), ("shoot", "Shoot"), ("receive", "Receive")):
            values = class_values(f"legged_lab/envs/booster/t2_{skill}_cfg.py", f"T2{title}EnvCfg")
            self.assertEqual(values["perception"], {})
        self.assertNotIn("camera_pitch_down_rad", PERCEPTION)
        self.assertNotIn("ball_position_std_m", PERCEPTION)
        self.assertNotIn("camera_max_range_m", PERCEPTION)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class T2BallVisionTest(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(**PERCEPTION)

    def test_fov_uses_positive_z_and_not_positive_x(self):
        xyz = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
        result = perception.ball_in_camera_fov(xyz, 105.0, 94.0)
        self.assertEqual(result.tolist(), [True, False, False, True])

    def test_fov_half_angles(self):
        xyz = torch.tensor(
            [
                [math.tan(math.radians(52.4)), 0.0, 1.0],
                [math.tan(math.radians(52.6)), 0.0, 1.0],
                [0.0, math.tan(math.radians(46.9)), 1.0],
                [0.0, math.tan(math.radians(47.1)), 1.0],
            ]
        )
        self.assertEqual(perception.ball_in_camera_fov(xyz, 105.0, 94.0).tolist(), [True, False, True, False])

    def test_detection_probability_and_distance_floor(self):
        relative = torch.tensor([[1.0, 0.0, 0.0], [7.0, 0.0, 0.0], [7.5, 0.0, 0.0], [8.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
        probability, occluded = perception.ball_detection_probability(
            relative, torch.ones(5, dtype=torch.bool), self.cfg
        )
        torch.testing.assert_close(probability, torch.tensor([0.9, 0.9, 0.7875, 0.675, 0.675]))
        self.assertFalse(occluded.any())

    def test_occlusion_and_out_of_fov(self):
        relative = torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        probability, occluded = perception.ball_detection_probability(
            relative, torch.tensor([True, False, False, True]), self.cfg
        )
        torch.testing.assert_close(probability, torch.tensor([0.1, 0.0, 0.0, 0.9]))
        self.assertEqual(occluded.tolist(), [True, True, False, False])

    def test_angle_noise_matches_reference_formula(self):
        xy, height = torch.tensor([[1.0, 0.0]]), torch.tensor([1.0])
        noise = torch.tensor([[0.05, -0.05]])
        result = perception.add_t2_ball_angle_noise(xy, height, 0.05, angle_noise=noise)
        yaw = 0.05 / math.sin(math.pi / 4)
        distance = math.tan(math.pi / 4 - 0.05)
        torch.testing.assert_close(result, torch.tensor([[math.cos(yaw) * distance, math.sin(yaw) * distance]]))

    def test_zero_angle_noise_keeps_position(self):
        xy = torch.tensor([[1.0, 0.0], [0.2, 0.3], [-0.5, 0.2]])
        height = torch.ones(3)
        result = perception.add_t2_ball_angle_noise(xy, height, 0.05, angle_noise=torch.zeros(3, 2))
        torch.testing.assert_close(result, xy)

    def test_noise_near_origin_and_pitch_clamp_stays_finite(self):
        xy = torch.tensor([[0.0, 0.0], [100.0, 0.0]])
        result = perception.add_t2_ball_angle_noise(
            xy, torch.zeros(2), 0.05, angle_noise=torch.tensor([[0.05, -0.05], [0.05, 0.05]])
        )
        self.assertTrue(torch.isfinite(result).all())

    def test_delay_is_three_control_steps_at_zero_std(self):
        delay = perception.sample_ball_delay_steps(8, 0.02, 60.0, 0.0, 19, "cpu")
        torch.testing.assert_close(delay, torch.full((8,), 3, dtype=torch.long))

    def test_delay_distribution_and_clipping(self):
        torch.manual_seed(123)
        delay = perception.sample_ball_delay_steps(50000, 0.02, 60.0, 20.0, 19, "cpu")
        self.assertLess(abs(delay.float().mean().item() - 3), 0.03)
        self.assertLess(abs(delay.float().std().item() - 1), 0.08)
        clipped = perception.sample_ball_delay_steps(2, 0.02, 10000.0, 0.0, 19, "cpu")
        self.assertEqual(clipped.tolist(), [19, 19])

    def test_twenty_frame_buffer_delays_position_and_visibility(self):
        history, held = torch.zeros(1, 20, 4), torch.zeros(1, 3)
        for step in range(1, 5):
            obs = soccer.delayed_ball_observation(
                history, torch.full((1, 3), float(step)), torch.tensor([True]), torch.tensor([3]), held
            )
            if step < 4:
                torch.testing.assert_close(obs, torch.zeros(1, 4))
        torch.testing.assert_close(obs, torch.tensor([[1.0, 1.0, 1.0, 1.0]]))

    def test_between_camera_frames_repeats_last_packet(self):
        history, held = torch.zeros(1, 20, 4), torch.zeros(1, 3)
        delay = torch.zeros(1, dtype=torch.long)
        soccer.delayed_ball_observation(
            history, torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([True]), delay, held, torch.tensor([True])
        )
        obs = soccer.delayed_ball_observation(
            history, torch.tensor([[9.0, 9.0, 9.0]]), torch.tensor([False]), delay, held, torch.tensor([False])
        )
        torch.testing.assert_close(obs, torch.tensor([[1.0, 2.0, 3.0, 1.0]]))

    def test_long_delay_reset_does_not_leak_old_episode(self):
        history, held = torch.ones(1, 20, 4), torch.ones(1, 3)
        history.zero_()
        held.zero_()
        obs = soccer.delayed_ball_observation(history, torch.ones(1, 3), torch.tensor([True]), torch.tensor([19]), held)
        torch.testing.assert_close(obs, torch.zeros(1, 4))


if __name__ == "__main__":
    unittest.main()
