"""仅用 NumPy 和本地 URDF 校验可视化坐标校正。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_joga_soccer import ROOT, load_file

motion = load_file("t2_motion_csv", "legged_lab/scripts/dataset/t2_motion_csv.py")
axes = load_file("t2_motion_axes", "legged_lab/scripts/dataset/t2_motion_axes.py")
SOURCE = ROOT / "legged_lab/envs/booster/datasets/motphys_t2"


class MotionAxisTest(unittest.TestCase):
    def test_world_rotation_and_quaternion_continuity(self):
        # 先绕 Z 轴偏航 90°，再绕世界 X 轴转 90°，相邻帧交替使用 q 和 -q。
        data = np.zeros((5, 38))
        data[:, 2] = np.linspace(4, 1, len(data))
        data[:, 3:7] = [0.5, -0.5, 0.5, 0.5]
        data[1::2, 3:7] *= -1
        fixed = axes.correct_axes(data)
        np.testing.assert_allclose(fixed[:, 1], data[:, 2] - 4)
        expected = np.tile([0, 0, np.sqrt(0.5), np.sqrt(0.5)], (5, 1))
        np.testing.assert_allclose(fixed[:, 3:7], expected, atol=1e-9)
        np.testing.assert_allclose(axes.sole_height(fixed), 0, atol=1e-9)
        self.assertIsNone(axes.correct_axes(fixed))

    def test_skip_upright_jumps_and_short_horizontal_poses(self):
        data = np.zeros((2, 38))
        data[:, 6] = 1
        data[:, 2] = [0.9, 2.1]
        self.assertIsNone(axes.correct_axes(data))
        data[:, 3:7] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        data[:, 2] = [0.9, 0.95]
        self.assertIsNone(axes.correct_axes(data))
        data[:, 3:7] = 0
        with self.assertRaisesRegex(ValueError, "unit xyzw"):
            axes.correct_axes(data)

    @unittest.skipUnless(SOURCE.is_dir(), "motphys_t2 data not installed")
    def test_sidestep_free_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "original.csv", Path(tmp) / "fixed.csv"
            motion.export_body_csv(SOURCE / "run_to_sidestep_L90_free_forward.csv", source, urdf31=True)
            before = source.read_bytes()
            self.assertIsNotNone(axes.export_visualization(source, target))
            self.assertEqual(before, source.read_bytes())
            old = np.loadtxt(source, delimiter=",")
            new = np.loadtxt(target, delimiter=",")
            np.testing.assert_array_equal(old[:, 7:], new[:, 7:])
            np.testing.assert_allclose(np.diff(new[:, 1]), np.diff(old[:, 2]), atol=1e-8)
            self.assertGreater(old[0, 2], 3.0)
            self.assertTrue(np.all((0.7 < new[:, 2]) & (new[:, 2] < 1.1)))
            floor = axes.sole_height(new)
            self.assertGreaterEqual(floor.min(), -1e-7)
            self.assertGreater(floor.max(), 0.01)

            motion.export_body_csv(SOURCE / "run_to_sidestep_stop_L90.csv", source, urdf31=True)
            self.assertIsNone(axes.export_visualization(source, target))
            self.assertEqual(source.read_bytes(), target.read_bytes())
            with self.assertRaisesRegex(ValueError, "separate"):
                axes.export_visualization(source, source)
