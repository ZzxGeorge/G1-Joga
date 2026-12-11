"""Contact filter cardinality and terrain-only foot timing, without Isaac Sim."""

import ast
import fnmatch
import unittest
from types import SimpleNamespace

from test_joga_soccer import ROOT, load_file, torch

filters = load_file("soccer_contact_filter_test", "legged_lab/utils/contact_filters.py")
if torch is not None:
    soccer = load_file("soccer_ground_time_test", "legged_lab/mdp/soccer.py")
try:
    from pxr import Usd, UsdGeom, UsdPhysics
except ImportError:
    HAS_USD = False
else:
    HAS_USD = True


class SoccerContactFilterTest(unittest.TestCase):
    def test_each_target_matches_one_body_per_cloned_environment(self):
        root = "/World/envs/env_0"
        names = ("trunk", "left_foot", "right_foot", "fixed_child")
        bodies = [f"{root}/Robot/{name}" for name in names]
        patterns = filters.self_contact_filter_patterns(bodies, bodies[1], root, "/World/envs/env_.*")
        self.assertEqual(len(patterns), 3)
        all_paths = [f"/World/envs/env_{env}/Robot/{name}" for env in range(4) for name in names]
        for pattern in patterns:
            matches = [p for p in all_paths if fnmatch.fnmatchcase(p, pattern.replace(".*", "*"))]
            self.assertEqual(len(matches), 4)
            self.assertFalse(any(p.endswith("/left_foot") for p in matches))
        old_matches = [p for p in all_paths if fnmatch.fnmatchcase(p, "/World/envs/env_*/Robot/*")]
        self.assertEqual(len(old_matches), 16)

    def test_deduplicates_targets_and_rejects_unrelated_environment(self):
        root = "/World/envs/env_0"
        a, b = root + "/Robot/a", root + "/Robot/b"
        self.assertEqual(
            filters.self_contact_filter_patterns([a, b, b], a, root, "/World/envs/env_.*"),
            ["/World/envs/env_.*/Robot/b"],
        )
        with self.assertRaisesRegex(ValueError, "source environment"):
            filters.self_contact_filter_patterns([a, "/World/envs/env_1/Robot/b"], a, root, "unused")

    def test_rejects_missing_source_and_empty_target_set(self):
        with self.assertRaisesRegex(ValueError, "not a rigid body"):
            filters.self_contact_filter_patterns(["/env/a"], "/env/b", "/env", "/env_.*")
        with self.assertRaisesRegex(ValueError, "other robot body"):
            filters.self_contact_filter_patterns(["/env/a"], "/env/a", "/env", "/env_.*")


@unittest.skipIf(torch is None, "PyTorch is not installed")
class SoccerGroundContactTest(unittest.TestCase):
    def test_air_time_is_tracked_independently_per_foot_and_environment(self):
        air = torch.zeros(2, 2)
        force = torch.zeros(2, 2, 3)
        force[0, 0, 2], force[1, 1, 2] = 20.0, 30.0
        for _ in range(4):
            soccer.advance_ground_air_time(air, force, 0.005, 1.0)
        torch.testing.assert_close(air, torch.tensor([[0.0, 0.02], [0.02, 0.0]]))
        force.zero_()
        soccer.advance_ground_air_time(air, force, 0.005, 1.0)
        torch.testing.assert_close(air, torch.tensor([[0.005, 0.025], [0.025, 0.005]]))

    def test_force_below_contact_threshold_does_not_reset_flight(self):
        air = torch.full((1, 2), 0.1)
        force = torch.tensor([[[0.0, 0.0, 0.5], [0.0, 0.0, 2.0]]])
        soccer.advance_ground_air_time(air, force, 0.005, 1.0)
        torch.testing.assert_close(air, torch.tensor([[0.105, 0.0]]))

    def test_ground_force_aggregation_preserves_world_vectors_and_foot_order(self):
        tree = ast.parse((ROOT / "legged_lab/envs/booster/soccer_base_env.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SoccerBaseEnv")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_ground_forces")
        namespace = {"torch": torch}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "soccer_base_env.py", "exec"), namespace)
        left = torch.tensor([[[[1.0, 0.0, 2.0], [-1.0, 0.0, 3.0]]], [[[0.0, 1.0, 4.0], [0.0, -1.0, 6.0]]]])
        right = 2 * left
        env = SimpleNamespace(
            ground_sensors=[
                SimpleNamespace(data=SimpleNamespace(force_matrix_w=left)),
                SimpleNamespace(data=SimpleNamespace(force_matrix_w=right)),
            ]
        )
        actual = namespace["_ground_forces"](env)
        expected = torch.tensor([[[0.0, 0.0, 5.0], [0.0, 0.0, 10.0]], [[0.0, 0.0, 10.0], [0.0, 0.0, 20.0]]])
        torch.testing.assert_close(actual, expected)


@unittest.skipUnless(HAS_USD, "Loadable USD Python bindings are required for scene-path discovery tests")
class SoccerUsdContactBindingTest(unittest.TestCase):
    def make_scene(self, with_collision=True):
        stage = Usd.Stage.CreateInMemory()
        env = "/World/envs/env_0"
        for name in ("trunk", "left_ankle_roll_link", "right_ankle_roll_link"):
            prim = UsdGeom.Xform.Define(stage, f"{env}/Robot/{name}").GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            collision = UsdGeom.Mesh.Define(stage, f"{env}/Robot/{name}/collision").GetPrim()
            UsdPhysics.CollisionAPI.Apply(collision)
        empty = UsdGeom.Xform.Define(stage, f"{env}/Robot/link_without_collision").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(empty)
        UsdGeom.Xform.Define(stage, f"{env}/Robot/joints")
        UsdGeom.Xform.Define(stage, "/World/ground/terrain")
        if with_collision:
            mesh = UsdGeom.Mesh.Define(stage, "/World/ground/terrain/mesh").GetPrim()
            UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(True)
        sensors = {
            name: SimpleNamespace(is_initialized=False, cfg=SimpleNamespace(filter_prim_paths_expr=[]))
            for name in ("left_ground_contact", "right_ground_contact", "self_contact_0")
        }
        scene = SimpleNamespace(stage=stage, env_prim_paths=[env], env_regex_ns="/World/envs/env_.*", sensors=sensors)
        tree = ast.parse((ROOT / "legged_lab/utils/env_utils/soccer_scene.py").read_text(encoding="utf-8"))
        function = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "configure_soccer_contact_filters"
        )
        namespace = {
            "Usd": Usd,
            "UsdPhysics": UsdPhysics,
            "self_contact_filter_patterns": filters.self_contact_filter_patterns,
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), "soccer_scene.py", "exec"), namespace)
        return scene, namespace["configure_soccer_contact_filters"]

    def test_discovers_real_collision_mesh_and_only_rigid_body_targets(self):
        scene, configure = self.make_scene()
        configure(scene, SimpleNamespace(self_contact_sensors=True, collision_body_names=["trunk"]))
        for side in ("left", "right"):
            self.assertEqual(
                scene.sensors[f"{side}_ground_contact"].cfg.filter_prim_paths_expr, ["/World/ground/terrain/mesh"]
            )
        self.assertEqual(
            scene.sensors["self_contact_0"].cfg.filter_prim_paths_expr,
            ["/World/envs/env_.*/Robot/left_ankle_roll_link", "/World/envs/env_.*/Robot/right_ankle_roll_link"],
        )

    def test_missing_terrain_collision_is_rejected_before_physics_start(self):
        scene, configure = self.make_scene(with_collision=False)
        with self.assertRaisesRegex(RuntimeError, "No terrain collision"):
            configure(scene, SimpleNamespace(self_contact_sensors=True, collision_body_names=["trunk"]))


@unittest.skipUnless(HAS_USD, "Loadable USD Python bindings are required for physical exclusion tests")
class SoccerPhysicalCollisionFilterTest(unittest.TestCase):
    def make_robot(self):
        stage = Usd.Stage.CreateInMemory()
        root = "/World/envs/env_0/Robot"
        for name in ("knee", "foot", "other"):
            body = UsdGeom.Xform.Define(stage, f"{root}/{name}").GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(body)
        return stage, root

    def test_exclusions_remap_into_each_cloned_environment(self):
        stage, root = self.make_robot()
        filters.apply_self_collision_exclusions(stage, root, [("knee", "foot")])
        for i in range(1, 4):
            clone = UsdGeom.Xform.Define(stage, f"/World/envs/env_{i}").GetPrim()
            clone.GetInherits().AddInherit("/World/envs/env_0")
        for i in range(4):
            path = f"/World/envs/env_{i}/Robot"
            knee = stage.GetPrimAtPath(path + "/knee")
            actual = UsdPhysics.FilteredPairsAPI(knee).GetFilteredPairsRel().GetTargets()
            self.assertEqual([str(p) for p in actual], [path + "/foot"])
            self.assertFalse(stage.GetPrimAtPath(path + "/other").HasAPI(UsdPhysics.FilteredPairsAPI))
            self.assertFalse(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.FilteredPairsAPI))

    def test_existing_exclusions_are_preserved_and_repeated_calls_are_idempotent(self):
        stage, root = self.make_robot()
        knee = stage.GetPrimAtPath(root + "/knee")
        UsdPhysics.FilteredPairsAPI.Apply(knee).CreateFilteredPairsRel().AddTarget(root + "/other")
        for _ in range(2):
            filters.apply_self_collision_exclusions(stage, root, [("knee", "foot")])
        actual = UsdPhysics.FilteredPairsAPI(knee).GetFilteredPairsRel().GetTargets()
        self.assertEqual({str(p) for p in actual}, {root + "/other", root + "/foot"})
        self.assertEqual(len(actual), 2)

    def test_invalid_pairs_fail_before_any_stage_mutation(self):
        for pair in (("knee", "missing"), ("knee", "knee"), ("knee", "../Ball")):
            stage, root = self.make_robot()
            before = stage.GetRootLayer().ExportToString()
            with self.assertRaises(ValueError):
                filters.apply_self_collision_exclusions(stage, root, [("knee", "foot"), pair])
            self.assertEqual(before, stage.GetRootLayer().ExportToString())

    def test_g1_spawn_restores_all_author_pairs_before_returning_source_robot(self):
        spec = load_file("g1_collision_spec_test", "legged_lab/assets/unitree_g1/robot_spec.py")
        stage = Usd.Stage.CreateInMemory()
        path = "/World/envs/env_0/Robot"
        root = UsdGeom.Xform.Define(stage, path).GetPrim()
        for name in spec.COLLISION_BODY_NAMES:
            UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, path + "/" + name).GetPrim())
        tree = ast.parse((ROOT / "legged_lab/assets/unitree_g1/g1.py").read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "spawn_g1_soccer")
        function.decorator_list = []  # Exercise the callback before Isaac Lab's clone decorator runs.
        namespace = {
            "sim_utils": SimpleNamespace(spawn_from_urdf=lambda *args, **kwargs: root),
            "apply_self_collision_exclusions": filters.apply_self_collision_exclusions,
            "SELF_COLLISION_EXCLUDED_BODY_PAIRS": spec.SELF_COLLISION_EXCLUDED_BODY_PAIRS,
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), "g1.py", "exec"), namespace)
        self.assertEqual(namespace["spawn_g1_soccer"](path, SimpleNamespace()), root)
        for first, second in spec.SELF_COLLISION_EXCLUDED_BODY_PAIRS:
            body = stage.GetPrimAtPath(path + "/" + first)
            self.assertIn(
                path + "/" + second, map(str, UsdPhysics.FilteredPairsAPI(body).GetFilteredPairsRel().GetTargets())
            )
        self.assertIn(("left_knee_link", "left_ankle_roll_link"), spec.SELF_COLLISION_EXCLUDED_BODY_PAIRS)
        self.assertIn(("right_knee_link", "right_ankle_roll_link"), spec.SELF_COLLISION_EXCLUDED_BODY_PAIRS)
        asset = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "G1_SOCCER_CFG")
        spawn = next(kw.value for kw in asset.value.keywords if kw.arg == "spawn")
        self.assertEqual(next(kw.value.id for kw in spawn.keywords if kw.arg == "func"), "spawn_g1_soccer")


if __name__ == "__main__":
    unittest.main()
