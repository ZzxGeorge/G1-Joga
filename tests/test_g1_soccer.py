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
VISION = load_file("g1_test_geometric_vision", "legged_lab/mdp/soccer_perception.py")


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


def forward_kinematics(root, positions=None):
    positions = SPEC.DEFAULT_JOINT_POS if positions is None else positions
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
                    positions[joint.get("name")],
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
        self.assertEqual(tuple(names), SPEC.BODY_JOINT_NAMES)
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

    def test_camera_mount_uses_the_authors_neck_camera_joint(self):
        cfg = class_values(G1_CFG, "G1SoccerPerceptionCfg")
        neck = ET.parse(ASSET / "joga_neck/joga_neck_kinematics.urdf").getroot()
        joint = next(j for j in neck.findall("joint") if j.get("name") == "camera_joint")
        origin = joint.find("origin")
        np.testing.assert_allclose(cfg["camera_offset_m"], [float(x) for x in origin.get("xyz").split()])
        self.assertEqual(cfg["camera_body_name"], "neck_" + joint.find("parent").get("link"))
        w, x, y, z = cfg["camera_orientation_wxyz"]
        optical_forward = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        roll, pitch, yaw = map(float, origin.get("rpy").split())
        expected = rotation([0, 0, 1], yaw) @ rotation([0, 1, 0], pitch) @ rotation([1, 0, 0], roll)
        np.testing.assert_allclose(optical_forward, expected[:, 2], atol=1e-9)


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

    def test_buffer_allocation_accepts_joga_31_joints_and_two_neck_axes(self):
        cfg = SimpleNamespace(
            robot=SimpleNamespace(history_length=3),
            domain_rand=SimpleNamespace(ball_delay_max_steps=19),
            perception=SimpleNamespace(camera_offset_m=(0.0, 0.0, 0.0), camera_orientation_wxyz=(1.0, 0.0, 0.0, 0.0)),
        )
        env = SimpleNamespace(
            cfg=cfg, num_envs=2, num_actions=31, num_actor_obs_per_step=107, neck_ids=[15, 16], device="cpu"
        )
        env._zeros = lambda *shape, dtype=torch.float: torch.zeros(2, *shape, dtype=dtype)
        extract_base_method("_allocate_buffers")(env)
        self.assertEqual(env.previous_neck_vel.shape, (2, 2))
        self.assertEqual(env.actor_history.flatten(1).shape, (2, 321))
        self.assertEqual(env.actor_history.flatten(1).shape[1] + 21, 342)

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
            # T2 dribble now has its own exploration stages; G1 keeps the paper schedule.
            if skill == "dribble":
                self.assertEqual(g1["resampling_s"], t2["resampling_s"])
                self.assertNotIn("stage", g1)
            else:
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


class JogaActiveVisionTest(unittest.TestCase):
    def setUp(self):
        self.model = ET.parse(ASSET / "g1_31dof_joga.urdf").getroot()
        self.reference = json.loads((ASSET / "joga_reference.json").read_text(encoding="utf-8"))
        self.camera = SimpleNamespace(**class_values(G1_CFG, "G1SoccerPerceptionCfg"))

    def test_31_joint_model_matches_released_order_and_keeps_neck_mass(self):
        names = [j.get("name") for j in self.model.findall("joint") if j.get("type") == "revolute"]
        self.assertEqual(names, self.reference["joint_names"])
        self.assertEqual(tuple(names), SPEC.CONTROL_JOINT_NAMES)
        source = ET.parse(ASSET / "joga_neck/joga_neck_kinematics.urdf").getroot()
        for link in source.findall("link"):
            actual = self.model.find(f"link[@name='neck_{link.get('name')}']")
            self.assertIsNotNone(actual)
            self.assertEqual(ET.tostring(actual.find("inertial")), ET.tostring(link.find("inertial")))
            self.assertFalse(actual.findall("visual"))
        manifest = json.loads((ASSET / "joga_model_manifest.json").read_text(encoding="utf-8"))
        for relative, expected in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((ASSET / relative).read_bytes()).hexdigest(), expected)

    def test_positive_yaw_looks_left_and_positive_pitch_looks_down(self):
        zero = {**SPEC.DEFAULT_JOINT_POS, "neck_revolute_1": 0.0, "neck_revolute_2": 0.0}
        yaw = {**zero, "neck_revolute_1": 0.4}
        pitch = {**zero, "neck_revolute_2": 0.4}
        frames = [forward_kinematics(self.model, pose)["neck_camera_frame"] for pose in (zero, yaw, pitch)]
        direction = [frame[:3, 0] for frame in frames]  # Paper +X forward.
        self.assertAlmostEqual(
            math.atan2(direction[1][1], direction[1][0]) - math.atan2(direction[0][1], direction[0][0]), 0.4, places=3
        )
        self.assertLess(direction[2][2], direction[0][2] - 0.3)
        self.assertGreater(np.linalg.norm(frames[1][:3, 3] - frames[0][:3, 3]), 0.005)

    def test_pinhole_intrinsics_and_mount_match_published_reference(self):
        for attribute, key in (
            ("camera_fx", "fx"),
            ("camera_fy", "fy"),
            ("camera_cx", "cx"),
            ("camera_cy", "cy"),
            ("camera_image_width", "width"),
            ("camera_image_height", "height"),
        ):
            self.assertEqual(getattr(self.camera, attribute), self.reference["intrinsics"][key])
        self.assertEqual(self.camera.camera_model, "joga_pinhole")
        # Independent identity: zero-neck camera origin comes from the published mount + URDF chain.
        zero = {**SPEC.DEFAULT_JOINT_POS, "neck_revolute_1": 0.0, "neck_revolute_2": 0.0}
        frames = forward_kinematics(self.model, zero)
        torso_to_camera = np.linalg.inv(frames["torso_link"]) @ frames["neck_camera_frame"]
        np.testing.assert_allclose(torso_to_camera[:3, 3], [0.094157, -0.00289124, 0.43168513], atol=1e-7)

    def test_projection_uses_x_forward_and_accepts_partial_ball_at_image_edge(self):
        edge_y = (self.camera.camera_cx + 5) * 2 / self.camera.camera_fx
        points = torch.tensor([[2, 0, 0], [-2, 0, 0], [0, 0, 2], [2, 4, 0], [2, 0, 4], [2, edge_y, 0]])
        visible = VISION.joga_ball_in_image(points, 0.11, self.camera)
        self.assertEqual(visible.tolist(), [True, False, False, False, False, True])

    def test_delay_is_uniform_zero_one_two_steps_and_fixed_across_resets(self):
        count = 512
        dr = SimpleNamespace(
            ball_delay_resample_on_reset=False, ball_delay_distribution="discrete_uniform", ball_delay_max_steps=2
        )
        env = SimpleNamespace(
            cfg=SimpleNamespace(domain_randomization=True, perception_mode="dr", domain_rand=dr),
            device="cpu",
            ball_delay_steps=torch.zeros(count, dtype=torch.long),
            _ball_delay_initialized=torch.zeros(count, dtype=torch.bool),
        )
        sample = extract_base_method("_sample_visual_delay")
        torch.manual_seed(0)
        sample(env, torch.arange(count))
        self.assertEqual(set(env.ball_delay_steps.tolist()), {0, 1, 2})
        before = env.ball_delay_steps.clone()
        torch.manual_seed(1)
        sample(env, torch.arange(0, count, 2))
        torch.testing.assert_close(before, env.ball_delay_steps)

    def test_neck_fitted_gains_delay_and_receiving_reward_are_enabled(self):
        for i, key in enumerate(("neck_yaw", "neck_pitch")):
            group = SPEC.MOTOR_GROUPS[key]
            self.assertAlmostEqual(group[3], self.reference["neck_kp"][i])
            self.assertAlmostEqual(group[4], self.reference["neck_kd"][i])
            self.assertAlmostEqual(group[5], self.reference["neck_armature"][i])
            self.assertEqual(group[1:3], (0.93, 8.48))
        reward = class_values("legged_lab/envs/unitree/g1_receive_cfg.py", "G1ReceiveRewardCfg")
        self.assertEqual(reward["neck_rate"]["weight"], -0.005)
        scene = (ROOT / "legged_lab/utils/env_utils/soccer_scene.py").read_text(encoding="utf-8")
        self.assertNotIn("CameraCfg", scene)

    def test_t2_still_resamples_its_normal_delay_on_reset(self):
        calls = []

        def normal(count, dt, mean, std, maximum, device):
            calls.append(count)
            return torch.full((count,), len(calls), dtype=torch.long)

        dr = SimpleNamespace(
            ball_delay_resample_on_reset=True,
            ball_delay_distribution="normal",
            ball_delay_mean_ms=60,
            ball_delay_std_ms=20,
            ball_delay_max_steps=19,
        )
        env = SimpleNamespace(
            cfg=SimpleNamespace(domain_randomization=True, perception_mode="dr", domain_rand=dr),
            device="cpu",
            step_dt=0.02,
            ball_delay_steps=torch.zeros(4, dtype=torch.long),
            _ball_delay_initialized=torch.zeros(4, dtype=torch.bool),
        )
        sample = extract_base_method("_sample_visual_delay", {"sample_ball_delay_steps": normal})
        sample(env, torch.arange(4))
        sample(env, torch.tensor([1, 3]))
        self.assertEqual(env.ball_delay_steps.tolist(), [1, 2, 1, 2])


if __name__ == "__main__":
    unittest.main()
