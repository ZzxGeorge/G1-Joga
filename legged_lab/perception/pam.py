"""Joga II-A: conditional box-residual Gaussian and Bernoulli detection model.

T2 uses camera +Z forward, unlike the paper's +X-forward camera frame.
All pixel quantities refer to the *processed, rectified detector image*.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

NECK_JOINTS = ("aa_head_yaw_joint", "head_pitch_joint")
WAIST_JOINTS = ("waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint")
FEATURE_LAYOUT = [
    "ball_camera_xyz:3",
    "base_angular_velocity_body:3",
    "neck_yaw_pitch_velocity:2",
    "waist_pitch_roll_yaw_velocity:3",
    "projected_gravity_body:3",
    "ball_base_xyz:3",
]
FEATURE_DIM = 17
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class PamCalibration:
    image_width: int
    image_height: int
    fx: float
    fy: float
    cx: float
    cy: float
    u_sign: int
    v_sign: int
    rectified: bool
    stream_id: str
    camera_body_name: str
    camera_offset_m: tuple
    camera_orientation_wxyz: tuple
    camera_horizontal_fov_deg: float
    camera_vertical_fov_deg: float
    ball_radius_m: float

    def __post_init__(self):
        if any(v is None for v in asdict(self).values()):
            raise ValueError("Incomplete PAM calibration: fill actual T2 detector intrinsics and axis signs.")
        values = (
            self.fx,
            self.fy,
            self.cx,
            self.cy,
            self.ball_radius_m,
            *self.camera_offset_m,
            *self.camera_orientation_wxyz,
            self.camera_horizontal_fov_deg,
            self.camera_vertical_fov_deg,
        )
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Calibration must contain finite numbers.")
        if (
            type(self.image_width) is not int
            or type(self.image_height) is not int
            or min(self.image_width, self.image_height) <= 0
        ):
            raise ValueError("Detector image dimensions must be positive integers.")
        if min(self.fx, self.fy, self.ball_radius_m) <= 0 or self.u_sign not in (-1, 1) or self.v_sign not in (-1, 1):
            raise ValueError("Positive focal lengths/radius and explicit +/-1 pixel axis signs are required.")
        if self.rectified is not True or not self.stream_id or not self.camera_body_name:
            raise ValueError("Use a named rectified detector stream and camera body.")
        if len(self.camera_offset_m) != 3 or len(self.camera_orientation_wxyz) != 4:
            raise ValueError("Camera extrinsics require xyz and wxyz.")
        if sum(x * x for x in self.camera_orientation_wxyz) < 1e-12:
            raise ValueError("Camera quaternion cannot be zero.")
        if not all(0 < fov < 180 for fov in (self.camera_horizontal_fov_deg, self.camera_vertical_fov_deg)):
            raise ValueError("Camera FOV must lie between 0 and 180 degrees.")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def check_environment(self, perception, radius):
        """Fail before simulation if an artifact belongs to another camera or ball."""
        for name in ("camera_body_name", "camera_horizontal_fov_deg", "camera_vertical_fov_deg"):
            if getattr(self, name) != getattr(perception, name):
                raise ValueError(f"PAM/environment mismatch: {name}")
        a = torch.tensor(self.camera_offset_m, dtype=torch.float64)
        b = torch.tensor(perception.camera_offset_m, dtype=torch.float64)
        q = F.normalize(torch.tensor(self.camera_orientation_wxyz, dtype=torch.float64), dim=0)
        r = F.normalize(torch.tensor(perception.camera_orientation_wxyz, dtype=torch.float64), dim=0)
        if not torch.allclose(a, b, atol=1e-7, rtol=0) or abs(float(q @ r)) < 1 - 1e-7:
            raise ValueError("PAM/environment camera extrinsics differ; refit with the intended calibration.")
        if not math.isclose(self.ball_radius_m, radius, abs_tol=1e-7, rel_tol=0):
            raise ValueError("PAM/environment ball radii differ.")


def build_context(ball_camera, base_omega, neck_velocity, waist_velocity, gravity, ball_base):
    """Eq. (4), with T2's two neck and three waist joints in declared order."""
    parts = (ball_camera, base_omega, neck_velocity, waist_velocity, gravity, ball_base)
    for part, width in zip(parts, (3, 3, 2, 3, 3, 3)):
        if part.ndim != 2 or part.shape != (ball_camera.shape[0], width):
            raise ValueError("PAM context requires Nx(3,3,2,3,3,3) tensors.")
    return torch.cat(parts, -1)


def project_box(point, calibration):
    """Eq. (1) in T2 camera axes: (u,v,log width,log height). +Z must be positive."""
    c = calibration
    x, y, z = point.unbind(-1)
    return torch.stack(
        (
            c.cx + c.u_sign * c.fx * x / z,
            c.cy + c.v_sign * c.fy * y / z,
            torch.log(2 * c.fx * c.ball_radius_m / z),
            torch.log(2 * c.fy * c.ball_radius_m / z),
        ),
        -1,
    )


def backproject_box(box, calibration):
    """Eq. (2): depth is recovered from width, not height or a depth sensor."""
    c = calibration
    u, v, log_width, _ = box.unbind(-1)
    z = (2 * c.fx * c.ball_radius_m) * torch.exp(-log_width)
    return torch.stack(((u - c.cx) * z / (c.u_sign * c.fx), (v - c.cy) * z / (c.v_sign * c.fy), z), -1)


def box_residual(bbox_xyxy, point, calibration):
    width_height = bbox_xyxy[:, 2:] - bbox_xyxy[:, :2]
    if not torch.isfinite(bbox_xyxy).all() or (width_height <= 0).any():
        raise ValueError("Detected bounding boxes must be finite xyxy with positive width/height.")
    measured = torch.cat(((bbox_xyxy[:, :2] + bbox_xyxy[:, 2:]) / 2, width_height.log()), -1)
    return measured - project_box(point, calibration)


class PerceptionAlignmentModel(nn.Module):
    """Engineering defaults for widths/dropout; the paper does not specify them."""

    def __init__(self, hidden_dims=(128, 128), dropout=0.1):
        super().__init__()
        if not hidden_dims or any(type(w) is not int or w <= 0 for w in hidden_dims) or not 0 <= dropout < 1:
            raise ValueError("PAM needs positive hidden widths and dropout in [0,1).")
        self.hidden_dims, self.dropout = tuple(hidden_dims), dropout
        layers, width = [], FEATURE_DIM
        for next_width in hidden_dims:
            layers.extend((nn.Linear(width, next_width), nn.ELU(), nn.Dropout(dropout)))
            width = next_width
        layers.append(nn.Linear(width, 9))
        self.network = nn.Sequential(*layers)
        for name, size, value in (
            ("context_mean", 17, 0.0),
            ("context_std", 17, 1.0),
            ("residual_mean", 4, 0.0),
            ("residual_std", 4, 1.0),
        ):
            self.register_buffer(name, torch.full((size,), value))

    @torch.no_grad()
    def fit_normalizers(self, context, residual, detected):
        if not detected.any():
            raise ValueError("PAM training needs at least one detected frame.")
        self.context_mean.copy_(context.mean(0))
        self.context_std.copy_(context.std(0, unbiased=False).clamp_min(1e-3))
        visible = residual[detected]
        self.residual_mean.copy_(visible.mean(0))
        self.residual_std.copy_(visible.std(0, unbiased=False).clamp_min(1e-3))

    def forward(self, context):
        output = self.network((context - self.context_mean) / self.context_std)
        mu = output[:, :4] * self.residual_std + self.residual_mean
        sigma = output[:, 4:8].clamp(-7, 3).exp() * self.residual_std
        return mu, sigma, output[:, 8]


def pam_loss(mu, sigma, visibility_logits, residual, detected, visibility_weight=1.0):
    """Eq. (6), excluding the Gaussian constant. Both terms divide by *all* N.

    Index detected frames before arithmetic: miss boxes may contain NaNs.
    """
    visible = detected.bool()
    gaussian = (0.5 * ((residual[visible] - mu[visible]) / sigma[visible]).square() + sigma[visible].log()).sum() / len(
        detected
    )
    bce = F.binary_cross_entropy_with_logits(visibility_logits, detected.float())
    return gaussian + visibility_weight * bce, gaussian, bce


def save_pam(path, model, calibration, *, provenance, training):
    if provenance not in ("hardware", "sim_target", "synthetic_test"):
        raise ValueError("Declare the origin of the paired detection data.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "trained": True,
            "feature_layout": FEATURE_LAYOUT,
            "hidden_dims": list(model.hidden_dims),
            "dropout": model.dropout,
            "state_dict": model.state_dict(),
            "calibration": asdict(calibration),
            "calibration_sha256": calibration.digest,
            "provenance": provenance,
            "training": training,
        },
        path,
    )


class FrozenPam:
    """A fitted, frozen observation model, excluded from PPO and actor export."""

    def __init__(self, checkpoint, device="cpu", allow_synthetic=False):
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        if (
            payload.get("schema_version") != SCHEMA_VERSION
            or payload.get("trained") is not True
            or payload.get("feature_layout") != FEATURE_LAYOUT
        ):
            raise ValueError("Unsupported or untrained PAM checkpoint / T2 feature order.")
        provenance = payload.get("provenance")
        if provenance not in ("hardware", "sim_target", "synthetic_test"):
            raise ValueError("PAM checkpoint lacks data provenance.")
        if provenance == "synthetic_test" and not allow_synthetic:
            raise ValueError(
                "Synthetic test PAM is not a fitted T2 hardware model; enable explicitly only for smoke tests."
            )
        self.calibration = PamCalibration(**payload["calibration"])
        if payload.get("calibration_sha256") != self.calibration.digest:
            raise ValueError("PAM calibration digest mismatch.")
        self.model = PerceptionAlignmentModel(payload["hidden_dims"], payload["dropout"]).to(device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        if any(not torch.isfinite(t).all() for t in self.model.state_dict().values()):
            raise ValueError("PAM checkpoint has non-finite parameters.")
        if (self.model.context_std <= 0).any() or (self.model.residual_std <= 0).any():
            raise ValueError("PAM normalizer scales must be positive.")
        self.model.eval().requires_grad_(False)
        self.metadata = {
            "checkpoint": str(Path(checkpoint).resolve()),
            "provenance": provenance,
            "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            "calibration_sha256": self.calibration.digest,
        }
        self.training = payload["training"]

    @torch.inference_mode()
    def sample(self, context, in_fov):
        # Skip invalid/behind-camera geometry; no baseline dropout or body-occlusion gate.
        point = context[:, :3]
        valid = in_fov & torch.isfinite(context).all(-1) & (point[:, 2] > 0)
        observed, probability = torch.zeros_like(point), torch.zeros_like(point[:, 0])
        detected = torch.zeros_like(valid)
        mu_all, sigma_all = torch.zeros_like(context[:, :4]), torch.zeros_like(context[:, :4])
        ids = valid.nonzero().flatten()
        if len(ids):
            mu, sigma, logits = self.model(context[ids])
            probability[ids] = logits.sigmoid()
            box = project_box(point[ids], self.calibration) + mu + sigma * torch.randn_like(mu)
            result = backproject_box(box, self.calibration)
            finite = torch.isfinite(result).all(-1) & (result[:, 2] > 0)
            detected[ids] = (torch.rand_like(logits) < probability[ids]) & finite
            observed[ids] = torch.where(finite[:, None], result, 0.0)
            mu_all[ids], sigma_all[ids] = mu, sigma
        return (
            observed,
            detected,
            {"detection_probability": probability, "pam_mu": mu_all, "pam_sigma": sigma_all},
        )
