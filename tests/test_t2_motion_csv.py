"""核对 T2 数据列、关节顺序和动作转换接口，不依赖图形界面。"""

import csv
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_joga_soccer import BASE, ROOT, class_values, load_file, torch

motion = load_file("t2_motion_csv", "legged_lab/scripts/dataset/t2_motion_csv.py")
SOURCE = ROOT / "legged_lab/envs/booster/datasets/motphys_t2"
ASSETS = ROOT / "legged_lab/assets/booster_t2"


class T2MotionCsvTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "motion.csv"

    def write(self, width):
        rows = np.arange(2 * width).reshape(2, width)
        np.savetxt(self.path, rows, delimiter=",", fmt="%d")
        return rows

    def test_urdf_csv_xml_and_policy_agree(self):
        urdf = ET.parse(ASSETS / "T2_v1p2_31dof.urdf")
        xml = ET.parse(ASSETS / "T2_v1p2_31dof.xml")
        source = [
            j.get("name") for j in urdf.iter("joint") if j.get("type") == "revolute" and "wrist" not in j.get("name")
        ]
        body = [j.get("name") for j in xml.find("worldbody").iter("joint") if j.get("type") != "free"]
        cfg = class_values(BASE, "SoccerRobotCfg")
        self.assertEqual(source[:2], list(cfg["neck_joint_names"]))
        self.assertEqual(source[2:], body)
        self.assertEqual(len(body), 23)
        self.assertEqual(
            body, [j for j in cfg["control_joint_names"] if j not in cfg["neck_joint_names"] and "wrist" not in j]
        )

    def test_three_input_layouts_and_mujoco_quaternion(self):
        for width, offset in ((32, 9), (30, 7), (83, 7)):
            raw = self.write(width)
            xyz, wxyz, joints = motion.load_csv_motion(self.path)
            np.testing.assert_array_equal(xyz, raw[:, :3])
            np.testing.assert_array_equal(wxyz, raw[:, [6, 3, 4, 5]])
            np.testing.assert_array_equal(joints, raw[:, offset : offset + 23])
            self.assertEqual(joints.dtype, np.float32)

    def test_invalid_data_or_same_path_does_not_replace_source(self):
        self.write(32)
        original = self.path.read_bytes()
        with self.assertRaises(ValueError):
            motion.export_body_csv(self.path, self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.write(30)
        with self.assertRaisesRegex(ValueError, "with_head"):
            motion.load_csv_motion(self.path, with_head=True)
        for width in (29, 31, 33, 37, 39):
            self.write(width)
            with self.assertRaises(ValueError):
                motion.load_csv_motion(self.path)
        self.path.write_text(",".join(["0"] * 31 + ["nan"]))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            motion.load_csv_motion(self.path)

    def test_urdf31_keeps_head_inserts_both_wrists_and_preserves_right_leg(self):
        raw = self.write(32)
        target = self.path.with_name("urdf.csv")
        motion.export_body_csv(self.path, target, urdf31=True)
        data = np.loadtxt(target, delimiter=",")
        self.assertEqual(data.shape, (2, 38))
        np.testing.assert_array_equal(data[:, :13], raw[:, :13])
        np.testing.assert_array_equal(data[:, 13:16], 0)
        np.testing.assert_array_equal(data[:, 16:20], raw[:, 13:17])
        np.testing.assert_array_equal(data[:, 20:23], 0)
        np.testing.assert_array_equal(data[:, 23:], raw[:, 17:])
        np.testing.assert_array_equal(motion.load_csv_motion(target)[2], raw[:, 9:32])
        self.write(30)
        with self.assertRaisesRegex(ValueError, "original 32-column"):
            motion.export_body_csv(self.path, target, urdf31=True)

    @unittest.skipUnless(SOURCE.is_dir(), "motphys_t2 data not installed")
    def test_all_motphys_files_round_trip_without_precision_loss(self):
        paths = sorted(SOURCE.glob("*.csv"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                with path.open(encoding="utf-8-sig") as f:
                    raw = list(csv.reader(f))
                self.assertEqual(motion.export_body_csv(path, self.path), len(raw))
                with self.path.open() as f:
                    self.assertEqual(list(csv.reader(f)), [row[:7] + row[9:32] for row in raw])
                for original, copy in zip(motion.load_csv_motion(path), motion.load_csv_motion(self.path)):
                    np.testing.assert_array_equal(original, copy)

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_txt_column_order_with_stubbed_mujoco_kinematics(self):
        # 固定末端与根姿态，只核对进入 MuJoCo 的列和写出的关节位置、速度顺序。
        data = SimpleNamespace(
            qpos=np.zeros(30),
            sensor=lambda name: SimpleNamespace(data=np.array([1, 0, 0, 0])),
            site=lambda name: SimpleNamespace(xpos=np.zeros(3)),
        )
        mj = SimpleNamespace(
            MjData=lambda m: data,
            mj_resetData=lambda m, d: None,
            mj_forward=lambda m, d: None,
            viewer=SimpleNamespace(),
        )
        with patch.dict(sys.modules, {"mujoco": mj, "mujoco.viewer": mj.viewer}):
            converter = load_file("test_t2_txt_writer", "legged_lab/scripts/dataset/csv_to_txt.py")
        raw = self.write(32)
        raw[1] += np.arange(32)
        np.savetxt(self.path, raw, delimiter=",", fmt="%d")
        out = converter.convert_csv_to_txt(self.path, object())
        frames = np.array(json.loads(Path(out).read_text())["Frames"])
        self.assertEqual(frames.shape, (2, 83))
        np.testing.assert_array_equal(data.qpos[3:7], raw[-1, [6, 3, 4, 5]])
        np.testing.assert_array_equal(frames[:, 7:30], raw[:, 9:32])
        np.testing.assert_array_equal(frames[:, 48:71], np.repeat((np.diff(raw[:, 9:32], axis=0) * 50), 2, axis=0))
