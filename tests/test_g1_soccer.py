"""G1 model/config/control checks on CPU; these do not claim PhysX validation."""

import ast
import copy
import hashlib
import json
import math
import re
import struct
import unittest
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import torch
from test_joga_soccer import ROOT, class_values, load_file

ASSET = ROOT / "legged_lab/assets/unitree_g1"
SPEC = load_file("g1_test_robot_spec", "legged_lab/assets/unitree_g1/robot_spec.py")
BASE = "legged_lab/envs/booster/soccer_base_cfg.py"
G1_CFG = "legged_lab/envs/unitree/g1_soccer_cfg.py"
SOCCER = load_file("g1_test_soccer_rewards", "legged_lab/mdp/soccer.py")


def extract_base_method(name, namespace=None):
    tree = ast.parse((ROOT / "legged_lab/envs/booster/soccer_base_env.py").read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SoccerBaseEnv")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {"torch": torch, **(namespace or {})}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "soccer_base_env.py", "exec"), namespace)
    return namespace[name]


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)


def forward_kinematics(root):
    transforms = {"pelvis": np.eye(4)}
    remaining = list(root.findall("joint"))
    while remaining:
        progress = False
        for joint in remaining[:]:
            parent = joint.find("parent").get("link")
            if parent not in transforms:
                continue
            origin = joint.find("origin")
            xyz = [float(x) for x in origin.get("xyz", "0 0 0").split()] if origin is not None else [0] * 3
            rpy = [float(x) for x in origin.get("rpy", "0 0 0").split()] if origin is not None else [0] * 3
            transform = np.eye(4)
            transform[:3, :3] = rotation([0, 0, 1], rpy[2]) @ rotation([0, 1, 0], rpy[1]) @ rotation([1, 0, 0], rpy[0])
            transform[:3, 3] = xyz
            if joint.get("type") == "revolute":
                transform[:3, :3] = transform[:3, :3] @ rotation(
                    [float(x) for x in joint.find("axis").get("xyz").split()],
                    SPEC.DEFAULT_JOINT_POS[joint.get("name")],
                )
            transforms[joint.find("child").get("link")] = transforms[parent] @ transform
            remaining.remove(joint)
            progress = True
        if not progress:
            raise AssertionError("Disconnected or cyclic model tree")
    return transforms


class G1AssetTest(unittest.TestCase):
    def setUp(self):
        self.original = ET.parse(ASSET / "g1_29dof_rev_1_0.urdf").getroot()
        self.soccer = ET.parse(ASSET / "g1_29dof_rev_1_0_soccer.urdf").getroot()

    def test_original_model_and_every_mesh_match_recorded_sha256(self):
        manifest = json.loads((ASSET / "asset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            manifest["sha256"]["g1_29dof_rev_1_0.urdf"],
            "c0ae739c640c3e2c00d1bdd8810b5d6e59601487bd1a3995859f9543269ee5c8",
        )
        for relative, expected in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((ASSET / relative).read_bytes()).hexdigest(), expected, relative)
        self.assertIn("Redistribution", (ASSET / "LICENSE").read_text(encoding="utf-8"))

    def test_training_variant_changes_only_the_two_foot_colliders(self):
        trees = [copy.deepcopy(self.original), copy.deepcopy(self.soccer)]
        for tree in trees:
            for link in tree.findall("link"):
                if link.get("name") in ("left_ankle_roll_link", "right_ankle_roll_link"):
                    for collision in list(link.findall("collision")):
                        link.remove(collision)
            for node in tree.iter():
                if node.text is not None and not node.text.strip():
                    node.text = None
                if node.tail is not None and not node.tail.strip():
                    node.tail = None
        self.assertEqual(ET.tostring(trees[0]), ET.tostring(trees[1]))
        for side in ("left", "right"):
            link = next(link for link in self.soccer.findall("link") if link.get("name") == f"{side}_ankle_roll_link")
            self.assertEqual(len(link.findall("collision")), 1)
            self.assertEqual(link.find("collision/geometry/mesh").attrib, link.find("visual/geometry/mesh").attrib)

    def test_action_order_covers_exactly_the_29_movable_urdf_joints(self):
        names = [j.get("name") for j in self.original.findall("joint") if j.get("type") == "revolute"]
        self.assertEqual(tuple(names), SPEC.CONTROL_JOINT_NAMES)
        self.assertEqual(len(names), 29)
        self.assertFalse(any("neck" in name or "head" in name for name in names))

    def test_each_motor_has_one_group_with_the_exact_urdf_limits(self):
        for joint in self.original.findall("joint"):
            if joint.get("type") != "revolute":
                continue
            name = joint.get("name")
            matches = [
                spec
                for spec in SPEC.MOTOR_GROUPS.values()
                if any(re.fullmatch(expression, name) for expression in spec[0])
            ]
            self.assertEqual(len(matches), 1, name)
            limit = joint.find("limit")
            self.assertEqual(matches[0][1], float(limit.get("effort")), name)
            self.assertEqual(matches[0][2], float(limit.get("velocity")), name)
            self.assertLessEqual(float(limit.get("lower")), SPEC.DEFAULT_JOINT_POS[name])
            self.assertGreaterEqual(float(limit.get("upper")), SPEC.DEFAULT_JOINT_POS[name])

    def test_collision_map_matches_the_fixed_joint_merged_model(self):
        parent = {j.find("child").get("link"): j for j in self.original.findall("joint")}
        owners = set()
        for link in self.original.findall("link"):
            if not link.findall("collision"):
                continue
            name = link.get("name")
            while (
                name in parent and parent[name].get("type") == "fixed" and parent[name].get("dont_collapse") != "true"
            ):
                name = parent[name].find("parent").get("link")
            owners.add(name)
        self.assertEqual(set(SPEC.COLLISION_BODY_NAMES), owners)
        self.assertEqual(len(SPEC.COLLISION_BODY_NAMES), len(owners))
        cfg = class_values(G1_CFG, "G1SoccerRobotCfg")
        for name in cfg["termination_body_names"] + (cfg["torso_body_name"], cfg["pelvis_body_name"]):
            self.assertIn(name, owners)

    def test_default_pose_has_flat_feet_and_positive_spawn_clearance(self):
        transforms = forward_kinematics(self.soccer)
        for side in ("left", "right"):
            frame = transforms[f"{side}_ankle_roll_link"]
            np.testing.assert_allclose(frame[:3, 2], [0, 0, 1], atol=1e-7)
            data = (ASSET / f"meshes/{side}_ankle_roll_link.STL").read_bytes()
            count = struct.unpack_from("<I", data, 80)[0]
            vertices = np.array([struct.unpack_from("<9f", data, 84 + i * 50 + 12) for i in range(count)]).reshape(
                -1, 3
            )
            world = vertices @ frame[:3, :3].T + frame[:3, 3] + [0, 0, 0.80]
            self.assertGreater(world[:, 2].min(), 0.0)
            self.assertLess(world[:, 2].min(), 0.04)
            offset = class_values(G1_CFG, "G1SoccerRobotCfg")["foot_surface_offset_m"]
            self.assertAlmostEqual(-vertices[:, 2].min(), offset, places=7)

    def test_camera_mount_uses_urdf_d435_joint_and_declared_optical_axis(self):
        cfg = class_values(G1_CFG, "G1SoccerPerceptionCfg")
        joint = next(j for j in self.original.findall("joint") if j.get("name") == "d435_joint")
        origin = joint.find("origin")
        np.testing.assert_allclose(cfg["camera_offset_m"], [float(x) for x in origin.get("xyz").split()])
        self.assertEqual(cfg["camera_body_name"], joint.find("parent").get("link"))
        w, x, y, z = cfg["camera_orientation_wxyz"]
        optical_forward = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        pitch = float(origin.get("rpy").split()[1])
        np.testing.assert_allclose(optical_forward, [math.cos(pitch), 0, -math.sin(pitch)], atol=1e-9)


class G1IntegrationTest(unittest.TestCase):
    def test_empty_neck_never_asks_robot_to_resolve_missing_joints(self):
        def find_joints(names, preserve_order):
            self.assertTrue(preserve_order)
            self.assertTrue(names)
            return list(range(len(names))), names

        env = SimpleNamespace(robot=SimpleNamespace(find_joints=find_joints))
        resolve = extract_base_method("_ordered_joint_ids")
        self.assertEqual(resolve(env, ()), [])
        self.assertEqual(resolve(env, ("waist_pitch_joint",)), [0])
        vel = torch.empty(3, 0)
        torch.testing.assert_close(
            SOCCER.neck_rate(SimpleNamespace(soccer_state={"neck_vel": vel, "neck_acc": vel})), torch.zeros(3)
        )

    def test_buffer_allocation_accepts_zero_neck_and_29_actions(self):
        cfg = SimpleNamespace(
            robot=SimpleNamespace(history_length=3),
            domain_rand=SimpleNamespace(ball_delay_max_steps=19),
            perception=SimpleNamespace(camera_offset_m=(0.0, 0.0, 0.0), camera_orientation_wxyz=(1.0, 0.0, 0.0, 0.0)),
        )
        env = SimpleNamespace(
            cfg=cfg, num_envs=2, num_actions=29, num_actor_obs_per_step=101, neck_ids=[], device="cpu"
        )
        env._zeros = lambda *shape, dtype=torch.float: torch.zeros(2, *shape, dtype=dtype)
        extract_base_method("_allocate_buffers")(env)
        self.assertEqual(env.previous_neck_vel.shape, (2, 0))
        self.assertEqual(env.actor_history.flatten(1).shape, (2, 303))
        self.assertEqual(env.actor_history.flatten(1).shape[1] + 21, 324)

    def test_g1_rejects_t2_pam_before_creating_any_simulator(self):
        cfg = SimpleNamespace(perception_mode="pam", robot=SimpleNamespace(pam_supported=False, model_name="g1"))
        with self.assertRaisesRegex(ValueError, "T2 PAM checkpoints cannot be reused"):
            extract_base_method("__init__")(SimpleNamespace(), cfg)

    def test_each_skill_has_its_own_config_and_curriculum(self):
        tree = ast.parse((ROOT / "legged_lab/envs/__init__.py").read_text(encoding="utf-8"))
        registered = [
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "register"
        ]
        for skill, title in (("dribble", "Dribble"), ("pass", "Pass"), ("shoot", "Shoot"), ("receive", "Receive")):
            self.assertIn(f"g1_soccer_{skill}", registered)
            path = f"legged_lab/envs/unitree/g1_{skill}_cfg.py"
            g1 = class_values(path, f"G1{title}CurriculumCfg")
            t2 = class_values(f"legged_lab/envs/booster/t2_{skill}_cfg.py", f"T2{title}CurriculumCfg")
            self.assertEqual(g1, t2)
            self.assertEqual(class_values(path, f"G1{title}EnvCfg")["skill"], skill)
            source = (ROOT / path).read_text(encoding="utf-8")
            self.assertIn(f"class G1{title}EnvCfg(G1SoccerBaseEnvCfg)", source)
            self.assertNotIn("T2_CFG", source)
        self.assertEqual(class_values(G1_CFG, "G1SoccerDomainRandCfg")["ball_delay_mean_ms"], 0.0)

    def test_t2_default_robot_bindings_and_actuator_override_are_preserved(self):
        cfg = class_values(BASE, "SoccerRobotCfg")
        self.assertEqual(cfg["torso_body_name"], "trunk")
        self.assertEqual(cfg["pelvis_body_name"], "waist_yaw_link")
        self.assertEqual(cfg["neck_joint_names"], ("aa_head_yaw_joint", "head_pitch_joint"))
        self.assertEqual(len(cfg["control_joint_names"]), 31)
        self.assertTrue(cfg["pam_supported"])
        self.assertIsNone(class_values(G1_CFG, "G1SoccerRobotCfg")["soccer_actuator_class"])


class G1ActuatorTest(unittest.TestCase):
    def make_actuator(self):
        class DelayedBase:
            def compute(self, action, joint_pos, joint_vel):
                return action  # Unit-test boundary: no simulated dynamics or delay buffers.

        tree = ast.parse((ASSET / "soccer_actuator.py").read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "G1SoccerPDActuator")
        namespace = {"torch": torch, "DelayedPDActuator": DelayedBase}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "soccer_actuator.py", "exec"), namespace)
        actuator = namespace["G1SoccerPDActuator"]()
        actuator.effort_limit = torch.tensor([[35.0, 88.0, 139.0]])
        actuator.velocity_limit = torch.tensor([[30.0, 32.0, 20.0]])
        actuator.stiffness = torch.tensor([[40.0, 100.0, 150.0]])
        actuator.damping = torch.tensor([[2.0, 3.0, 4.0]])
        return actuator

    def test_target_clipping_respects_g1_limits_with_velocity_and_feedforward(self):
        actuator = self.make_actuator()
        velocity = actuator.velocity_limit * torch.tensor([[0.8, -0.8, 1.2]])
        pos = torch.tensor([[0.2, -0.3, 0.4]])
        action = SimpleNamespace(
            joint_positions=pos + 20, joint_velocities=torch.ones_like(pos), joint_efforts=torch.full_like(pos, 3.0)
        )
        result = actuator.compute(action, pos, velocity)
        torque = actuator.stiffness * (result.joint_positions - pos)
        torque += actuator.damping * (result.joint_velocities - velocity) + result.joint_efforts
        lower, upper = actuator._bounds(velocity)
        self.assertTrue((torque <= upper + 1e-4).all())
        self.assertTrue((torque >= lower - 1e-4).all())

    def test_final_effort_clipping_uses_current_velocity_and_retains_braking(self):
        actuator = self.make_actuator()
        actuator._measured_velocity = actuator.velocity_limit.clone()
        torch.testing.assert_close(actuator._clip_effort(torch.ones(1, 3) * 999), torch.zeros(1, 3))
        torch.testing.assert_close(actuator._clip_effort(torch.ones(1, 3) * -999), -actuator.effort_limit)


if __name__ == "__main__":
    unittest.main()
