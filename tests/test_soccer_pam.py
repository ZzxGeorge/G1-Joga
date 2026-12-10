"""PAM mathematical/data/integration checks on CPU; no real hardware data is used."""

import ast
import json
import math
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from legged_lab.perception.pam import (
    FEATURE_LAYOUT,
    FrozenPam,
    PamCalibration,
    PerceptionAlignmentModel,
    backproject_box,
    box_residual,
    build_context,
    pam_loss,
    project_box,
    save_pam,
)
from legged_lab.perception.pam_data import load_dataset, nearest_timestamps, prepare_dataset, split_sequences
from legged_lab.perception.pam_mocap import mocap_local_points, smooth_orientation
from legged_lab.perception.pam_training import evaluate_pam, fit_pam

ROOT = Path(__file__).resolve().parents[1]


def calibration():
    # Deliberately artificial image intrinsics for unit tests, NOT a T2 calibration.
    fields = json.loads((ROOT / "configs/pam/t2_camera.template.json").read_text(encoding="utf-8"))
    fields.update(
        image_width=640,
        image_height=480,
        fx=250.0,
        fy=240.0,
        cx=320.0,
        cy=240.0,
        u_sign=-1,
        v_sign=1,
        stream_id="synthetic_test",
    )
    return PamCalibration(**fields)


def raw_sequence(n=64, seed=0):
    rng = np.random.default_rng(seed)
    times = np.arange(n) * 0.02
    p = np.column_stack((rng.uniform(-0.3, 0.3, n), rng.uniform(-0.1, 0.1, n), rng.uniform(1, 3, n))).astype(np.float32)
    ideal = project_box(torch.from_numpy(p), calibration()).numpy()
    ideal[:, :2] += np.array([3.0, -2.0]) + rng.normal(0, 0.5, (n, 2))
    ideal[:, 2:] += rng.normal(0, 0.01, (n, 2))
    size = np.exp(ideal[:, 2:])
    boxes = np.concatenate((ideal[:, :2] - size / 2, ideal[:, :2] + size / 2), -1)
    detected = rng.random(n) < 0.7
    boxes[~detected] = np.nan
    return dict(
        detector_timestamp_s=times,
        mocap_timestamp_s=times + 0.002,
        robot_timestamp_s=times - 0.001,
        ball_camera_pos=p,
        ball_base_pos=p + np.array([0.2, 0.0, -0.5], dtype=np.float32),
        base_ang_vel=rng.normal(0, 0.1, (n, 3)).astype(np.float32),
        neck_joint_vel=np.zeros((n, 2), np.float32),
        waist_joint_vel=np.zeros((n, 3), np.float32),
        projected_gravity=np.tile([0.0, 0.0, -1.0], (n, 1)).astype(np.float32),
        bbox_xyxy=boxes.astype(np.float32),
        detected=detected,
        orientation_smoothing_ms=np.array(80.0),
    )


class PamGeometryTest(unittest.TestCase):
    def test_template_is_incomplete_and_cannot_silently_supply_g1_intrinsics(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            PamCalibration.load(ROOT / "configs/pam/t2_camera.template.json")

    def test_projection_roundtrip_for_both_axis_signs(self):
        point = torch.tensor([[0.2, -0.3, 2.0], [-0.4, 0.2, 4.0]])
        for u in (-1, 1):
            for v in (-1, 1):
                c = replace(calibration(), u_sign=u, v_sign=v)
                self.assertTrue(torch.allclose(backproject_box(project_box(point, c), c), point, atol=1e-6))

    def test_width_error_changes_depth_and_height_is_not_depth_source(self):
        c = calibration()
        box = project_box(torch.tensor([[0.0, 0.0, 2.0]]), c)
        box[:, 2] += math.log(2)
        box[:, 3] += 9.0
        self.assertAlmostEqual(backproject_box(box, c)[0, 2].item(), 1.0, places=5)

    def test_box_residual_targets_center_and_log_sizes(self):
        c = calibration()
        p = torch.tensor([[0.0, 0.0, 2.0]])
        b = project_box(p, c)
        wh = b[:, 2:].exp()
        xyxy = torch.cat((b[:, :2] - wh / 2 + 3, b[:, :2] + wh / 2 + 3), -1)
        residual = box_residual(xyxy, p, c)
        self.assertTrue(torch.allclose(residual, torch.tensor([[3.0, 3.0, 0.0, 0.0]]), atol=1e-6))
        with self.assertRaises(ValueError):
            box_residual(torch.zeros(1, 4), p, c)

    def test_t2_feature_order_and_dimensions(self):
        parts = [torch.full((2, width), float(i)) for i, width in enumerate((3, 3, 2, 3, 3, 3))]
        context = build_context(*parts)
        self.assertEqual(context.shape, (2, 17))
        self.assertEqual(context[0].tolist(), [0.0] * 3 + [1.0] * 3 + [2.0] * 2 + [3.0] * 3 + [4.0] * 3 + [5.0] * 3)
        with self.assertRaises(ValueError):
            build_context(*parts[:3], torch.zeros(2, 2), *parts[4:])

    def test_camera_match_allows_quaternion_sign_but_rejects_wrong_hardware(self):
        c = calibration()
        perception = SimpleNamespace(**asdict(c))
        perception.camera_orientation_wxyz = tuple(-x for x in c.camera_orientation_wxyz)
        c.check_environment(perception, 0.11)
        perception.camera_offset_m = (0.0, 0.0, 0.0)
        with self.assertRaisesRegex(ValueError, "extrinsics"):
            c.check_environment(perception, 0.11)

    def test_invalid_calibration(self):
        for field, value in (("fx", 0.0), ("u_sign", 0), ("rectified", False), ("image_width", 1.5)):
            with self.assertRaises(ValueError):
                replace(calibration(), **{field: value})


class PamLossTest(unittest.TestCase):
    def test_visible_nll_uses_all_frames_as_denominator_and_bce_includes_misses(self):
        mu = torch.zeros(2, 4, requires_grad=True)
        residual = torch.tensor([[2.0] * 4, [float("nan")] * 4])
        total, gaussian, bce = pam_loss(mu, torch.ones(2, 4), torch.zeros(2), residual, torch.tensor([True, False]))
        self.assertAlmostEqual(gaussian.item(), 4.0)
        self.assertAlmostEqual(bce.item(), math.log(2), places=6)
        total.backward()
        self.assertTrue(torch.isfinite(mu.grad).all())
        self.assertEqual(mu.grad[1].abs().sum().item(), 0.0)

    def test_all_miss_batch_handles_nan_boxes(self):
        model = PerceptionAlignmentModel((8,), 0.0)
        loss, gaussian, _ = pam_loss(
            *model(torch.zeros(5, 17)), torch.full((5, 4), float("nan")), torch.zeros(5, dtype=torch.bool)
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(gaussian.item(), 0.0)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))


class PamDataTest(unittest.TestCase):
    def test_alignment_boundary_and_missing_timestamp(self):
        index, matched, error = nearest_timestamps(np.array([0.0, 0.02, 0.06]), np.array([0.008, 0.02]))
        self.assertEqual(index.tolist(), [0, 1, 1])
        self.assertEqual(matched.tolist(), [True, True, False])
        self.assertAlmostEqual(error[-1], 0.04)

    def test_sequence_split_prevents_frame_leakage(self):
        groups = np.repeat(["a", "b", "c", "d"], 5)
        train, val = split_sequences(groups)
        self.assertFalse(set(groups[train.numpy()]) & set(groups[val.numpy()]))
        with self.assertRaises(ValueError):
            split_sequences(np.array(["a"] * 20))

    def test_prepare_preserves_misses_and_rejects_calibration_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            raw = raw_sequence()
            np.savez(path / "capture.npz", **raw)
            report = prepare_dataset([path / "capture.npz"], path / "paired.npz", calibration(), "synthetic_test")
            data = load_dataset(path / "paired.npz", calibration())
            self.assertEqual(report["kept_frames"], len(raw["detected"]))
            self.assertEqual(data["detected"].tolist(), raw["detected"].tolist())
            self.assertTrue(torch.isnan(data["residual"][~data["detected"]]).all())
            with self.assertRaisesRegex(ValueError, "calibration differ"):
                load_dataset(path / "paired.npz", replace(calibration(), fx=251.0))

    def test_prepare_drops_unmatched_and_outside_fov(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            raw = raw_sequence(10)
            raw["ball_camera_pos"][0, 2] = -1
            raw["detector_timestamp_s"][-1] += 1
            np.savez(path / "capture.npz", **raw)
            report = prepare_dataset([path / "capture.npz"], path / "paired.npz", calibration(), "synthetic_test")
            self.assertEqual(
                (report["unmatched_frames"], report["outside_fov_frames"], report["kept_frames"]), (1, 1, 8)
            )

    def test_orientation_smoothing_unwraps_sign_and_marker_offset_applies(self):
        times = np.arange(5) * 0.02
        q = np.tile([1.0, 0.0, 0.0, 0.0], (5, 1))
        q[1::2] *= -1
        self.assertTrue(np.allclose(smooth_orientation(times, q), np.tile([1.0, 0.0, 0.0, 0.0], (5, 1))))
        raw = {"mocap_timestamp_s": times, "ball_center_pos_w": np.tile([1.0, 0.0, 2.0], (5, 1))}
        for marker, target in (("camera", "optical"), ("base", "root")):
            raw.update(
                {
                    f"{marker}_marker_pos_w": np.zeros((5, 3)),
                    f"{marker}_marker_quat_w": q,
                    f"{marker}_marker_to_{target}_pos": np.array([0.1, 0.0, 0.0]),
                    f"{marker}_marker_to_{target}_quat": np.array([1.0, 0.0, 0.0, 0.0]),
                }
            )
        self.assertTrue(np.allclose(mocap_local_points(raw)["ball_camera_pos"], np.tile([0.9, 0.0, 2.0], (5, 1))))
        # Optical +Z points along world +X after a +90 degree marker-to-optical Y rotation.
        raw["ball_center_pos_w"] = np.tile([1.1, 0.0, 0.0], (5, 1))
        raw["camera_marker_to_optical_quat"] = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])
        self.assertTrue(
            np.allclose(mocap_local_points(raw)["ball_camera_pos"], np.tile([0.0, 0.0, 1.0], (5, 1)), atol=1e-6)
        )


class PamFittingRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fitting_checkpoint_and_sequence_validation_on_synthetic_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            sources = []
            for i in range(4):
                source = path / f"sequence_{i}.npz"
                np.savez(source, **raw_sequence(96, i))
                sources.append(source)
            c = calibration()
            prepare_dataset(sources, path / "paired.npz", c, "synthetic_test")
            data = load_dataset(path / "paired.npz", c)
            result = fit_pam(
                data, c, path / "pam.pt", epochs=8, batch_size=64, hidden_dims=(16, 16), dropout=0.0, seed=42
            )
            self.assertTrue(math.isfinite(result["best_validation"]["joint_nll"]))
            self.assertLess(
                result["best_validation"]["joint_nll"], result["settings"]["initial_validation"]["joint_nll"]
            )
            with self.assertRaisesRegex(ValueError, "Synthetic test"):
                FrozenPam(path / "pam.pt")
            runtime = FrozenPam(path / "pam.pt", allow_synthetic=True)
            self.assertFalse(runtime.model.training)
            self.assertTrue(all(not p.requires_grad for p in runtime.model.parameters()))
            metrics = evaluate_pam(runtime.model, data)
            self.assertEqual(metrics["frames"], 384)
            self.assertLess(metrics["residual_rmse"][0], 1.5)
            self.assertFalse(set(runtime.training["train_sequences"]) & set(runtime.training["validation_sequences"]))
            val_ids = torch.from_numpy(
                np.flatnonzero(np.isin(data["groups"], runtime.training["validation_sequences"]))
            )
            replay = evaluate_pam(runtime.model, data, val_ids)
            self.assertAlmostEqual(replay["joint_nll"], result["best_validation"]["joint_nll"], places=5)

    def test_sampling_distribution_fov_and_frozen_checkpoint_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pam.pt"
            model = PerceptionAlignmentModel((4,), 0.0)
            for parameter in model.parameters():
                parameter.data.zero_()
            model.residual_std.copy_(torch.tensor([1.0, 1.0, 0.02, 0.02]))
            model.network[-1].bias.data[8] = math.log(0.7 / 0.3)
            save_pam(path, model, calibration(), provenance="synthetic_test", training={"test_fixture": True})
            runtime = FrozenPam(path, allow_synthetic=True)
            context = torch.zeros(20000, 17)
            context[:, 2] = 2.0
            mask = torch.ones(20000, dtype=torch.bool)
            observed, visible, diagnostic = runtime.sample(context, mask)
            self.assertLess(abs(visible.float().mean().item() - 0.7), 0.02)
            recovered = project_box(observed, calibration()) - project_box(context[:, :3], calibration())
            self.assertLess(abs(recovered[:, 0].mean().item()), 0.04)
            self.assertLess(abs(recovered[:, 0].std().item() - 1.0), 0.04)
            self.assertTrue(torch.allclose(diagnostic["detection_probability"], torch.full((20000,), 0.7)))
            observed, visible, diagnostic = runtime.sample(context, ~mask)
            self.assertFalse(visible.any())
            self.assertEqual(diagnostic["detection_probability"].sum().item(), 0.0)
            self.assertTrue(torch.isfinite(observed).all())
            payload = torch.load(path, weights_only=True)
            payload["feature_layout"] = FEATURE_LAYOUT[::-1]
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "feature order"):
                FrozenPam(path, allow_synthetic=True)

    def test_environment_pam_branch_uses_learned_visibility_and_shared_delay_hold(self):
        # Exercise the actual observation method, isolated from Isaac Lab scene construction.
        tree = ast.parse((ROOT / "legged_lab/envs/booster/soccer_base_env.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SoccerBaseEnv")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_observe_ball")
        from test_joga_soccer import load_file

        dr = load_file("pam_test_dr", "legged_lab/mdp/soccer_perception.py")
        soccer = load_file("pam_test_delay", "legged_lab/mdp/soccer.py")
        namespace = dict(
            torch=torch,
            build_context=build_context,
            euler_xyz_from_quat=lambda q: (q[:, 0] * 0,) * 3,
            quat_from_euler_xyz=lambda *xyz: None,
            quat_apply_inverse=lambda q, v: v,
            ball_detection_probability=dr.ball_detection_probability,
            delayed_ball_observation=soccer.delayed_ball_observation,
        )
        exec(compile(ast.Module(body=[method], type_ignores=[]), "soccer_base_env.py", "exec"), namespace)
        with tempfile.TemporaryDirectory() as folder:
            model = PerceptionAlignmentModel((4,), 0.0)
            for p in model.parameters():
                p.data.zero_()
            model.network[-1].bias.data[8] = 100.0  # Certain learned detection, even behind robot yaw.
            model.residual_std.fill_(1e-6)
            path = Path(folder) / "pam.pt"
            save_pam(path, model, calibration(), provenance="synthetic_test", training={})
            data = SimpleNamespace(
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                root_pos_w=torch.zeros(1, 3),
                root_ang_vel_b=torch.zeros(1, 3),
                joint_vel=torch.zeros(1, 5),
                projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
            )
            from test_t2_soccer_camera import PERCEPTION

            env = SimpleNamespace(
                robot=SimpleNamespace(data=data),
                ball=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[-1.0, 0.0, 0.0]]))),
                cfg=SimpleNamespace(
                    perception=SimpleNamespace(**PERCEPTION), perception_mode="pam", observation_noise=False
                ),
                pam=FrozenPam(path, allow_synthetic=True),
                num_envs=1,
                device="cpu",
                step_dt=0.02,
                neck_ids=[0, 1],
                waist_ids=[2, 3, 4],
                _vision_phase=torch.zeros(1),
                ball_history=torch.zeros(1, 2, 4),
                held_ball=torch.zeros(1, 3),
                ball_delay_steps=torch.ones(1, dtype=torch.long),
                ball_delay_ms=torch.tensor([20.0]),
                extras={},
            )
            observe = namespace["_observe_ball"]
            xyz = torch.tensor([[0.0, 0.0, 2.0]])
            first, _ = observe(env, xyz, torch.tensor([True]))
            self.assertEqual(first[0, 3], 0.0)  # one step latency
            second, clean_visible = observe(env, xyz, torch.tensor([True]))
            self.assertEqual(second[0, 3], 1.0)
            self.assertTrue(clean_visible.item())  # baseline robot-x occlusion must not gate PAM
            observe(env, xyz, torch.tensor([False]))
            missed, _ = observe(env, xyz, torch.tensor([False]))
            self.assertEqual(missed[0, 3], 0.0)
            self.assertTrue(torch.allclose(missed[0, :3], second[0, :3], atol=1e-4))


if __name__ == "__main__":
    unittest.main()
