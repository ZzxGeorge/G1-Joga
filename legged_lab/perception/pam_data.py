"""Paired detector / MoCap / proprioception data for Joga PAM, without Isaac Lab."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from .pam import FEATURE_DIM, box_residual, build_context
from .pam_mocap import mocap_local_points

CONTEXT_FIELDS = {
    "ball_camera_pos": 3,
    "base_ang_vel": 3,
    "neck_joint_vel": 2,
    "waist_joint_vel": 3,
    "projected_gravity": 3,
    "ball_base_pos": 3,
}
PAIR_TOLERANCE_S = 0.008  # Joga Appendix D.4, common synchronized clock.


def nearest_timestamps(query, reference, tolerance_s=PAIR_TOLERANCE_S):
    """Nearest aligned sample; exact 8 ms matches are accepted."""
    if tolerance_s < 0 or not np.isfinite(tolerance_s):
        raise ValueError("Timestamp tolerance must be finite and nonnegative.")
    for stamps in (query, reference):
        if stamps.ndim != 1 or not len(stamps) or not np.isfinite(stamps).all() or (np.diff(stamps) < 0).any():
            raise ValueError("Timestamps must be nonempty, finite and sorted in a common clock.")
    right = np.searchsorted(reference, query).clip(0, len(reference) - 1)
    left = (right - 1).clip(0, len(reference) - 1)
    index = np.where(abs(query - reference[left]) <= abs(query - reference[right]), left, right)
    error = abs(query - reference[index])
    return index, error <= tolerance_s + 1e-12, error


def prepare_dataset(inputs, output, calibration, provenance):
    """One input file per independent capture sequence. Keep negative detections."""
    if provenance not in ("hardware", "sim_target", "synthetic_test"):
        raise ValueError("Explicit dataset provenance is required.")
    if len({Path(p).stem for p in inputs}) != len(inputs):
        raise ValueError("Input file stems must be unique sequence identifiers.")
    chunks = []
    report = {
        "input_frames": 0,
        "unmatched_frames": 0,
        "outside_fov_frames": 0,
        "kept_frames": 0,
        "source_sha256": {},
    }
    for path in inputs:
        report["source_sha256"][str(path)] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as raw:
            times = raw["detector_timestamp_s"].astype(np.float64)
            mocap_times = raw["mocap_timestamp_s"].astype(np.float64)
            robot_times = raw["robot_timestamp_s"].astype(np.float64)
            mi, matched_mocap, me = nearest_timestamps(times, mocap_times)
            ri, matched_robot, re = nearest_timestamps(times, robot_times)
            matched = matched_mocap & matched_robot
            if "ball_camera_pos" in raw:
                if "orientation_smoothing_ms" not in raw or not np.isclose(
                    float(raw["orientation_smoothing_ms"].item()), 80.0
                ):
                    raise ValueError("Preprocessed MoCap must declare orientation_smoothing_ms=80 (Appendix D.4).")
                local_points = raw
            else:
                local_points = mocap_local_points(raw)
            chunk = {}
            for name, width in CONTEXT_FIELDS.items():
                source_index, source_count = (
                    (mi, len(mocap_times)) if name in ("ball_camera_pos", "ball_base_pos") else (ri, len(robot_times))
                )
                source = local_points if name in ("ball_camera_pos", "ball_base_pos") else raw
                value = source[name].astype(np.float32)
                if value.shape != (source_count, width) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid raw state field: {name}")
                chunk[name] = value[source_index]
            p = chunk["ball_camera_pos"]
            h = np.degrees(np.arctan2(p[:, 0], p[:, 2]))
            v = np.degrees(np.arctan2(p[:, 1], p[:, 2]))
            fov = (
                (p[:, 2] > 0)
                & (abs(h) < calibration.camera_horizontal_fov_deg / 2)
                & (abs(v) < calibration.camera_vertical_fov_deg / 2)
            )
            keep = matched & fov
            detected = raw["detected"]
            bbox = raw["bbox_xyxy"].astype(np.float32)
            if detected.shape != times.shape or not np.isin(detected, [0, 1]).all() or bbox.shape != (len(times), 4):
                raise ValueError("Each detector frame needs a 0/1 detection label and an xyxy box (NaN on misses).")
            chunk.update(
                detected=detected.astype(bool),
                bbox_xyxy=bbox,
                sequence_id=np.full(len(times), Path(path).stem),
                detector_timestamp_s=times,
                mocap_timestamp_s=mocap_times[mi],
                robot_timestamp_s=robot_times[ri],
            )
            chunks.append({k: value[keep] for k, value in chunk.items()})
            report["input_frames"] += len(times)
            report["unmatched_frames"] += int((~matched).sum())
            report["outside_fov_frames"] += int((matched & ~fov).sum())
            report["kept_frames"] += int(keep.sum())
    if not chunks or not report["kept_frames"]:
        raise ValueError("No synchronized, in-FOV detector frames remain.")
    combined = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    combined.update(provenance=np.array(provenance), calibration_sha256=np.array(calibration.digest))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Validate before writing an artifact, including detected boxes.
    _validate_arrays(combined, calibration)
    with output.open("wb") as stream:
        np.savez_compressed(stream, **combined)
    return report


def _validate_arrays(data, calibration):
    if str(data["calibration_sha256"].item()) != calibration.digest:
        raise ValueError("Paired data and calibration differ.")
    provenance = str(data["provenance"].item())
    if provenance not in ("hardware", "sim_target", "synthetic_test"):
        raise ValueError("Paired data must declare its provenance.")
    n = len(data["detected"])
    if not n or data["detected"].shape != (n,) or not np.isin(data["detected"], [0, 1]).all():
        raise ValueError("Invalid detected labels.")
    tensors = []
    for name, width in CONTEXT_FIELDS.items():
        value = np.asarray(data[name], dtype=np.float32)
        if value.shape != (n, width) or not np.isfinite(value).all():
            raise ValueError(f"Invalid paired field {name}; expected ({n},{width}) finite values.")
        tensors.append(torch.from_numpy(value.copy()))
    context = build_context(*tensors)
    p = context[:, :3]
    inside = (
        (p[:, 2] > 0)
        & (torch.atan2(p[:, 0], p[:, 2]).abs() < np.radians(calibration.camera_horizontal_fov_deg / 2))
        & (torch.atan2(p[:, 1], p[:, 2]).abs() < np.radians(calibration.camera_vertical_fov_deg / 2))
    )
    if not inside.all():
        raise ValueError("Paired data must be restricted to geometric FOV; FOV gating remains outside PAM.")
    for name in ("detector_timestamp_s", "mocap_timestamp_s", "robot_timestamp_s"):
        if data[name].shape != (n,) or not np.isfinite(data[name]).all():
            raise ValueError("Every paired frame requires finite, synchronized timestamps.")
    for name in ("mocap_timestamp_s", "robot_timestamp_s"):
        if (abs(data[name] - data["detector_timestamp_s"]) > PAIR_TOLERANCE_S + 1e-12).any():
            raise ValueError("Pairing error exceeds the paper's 8 ms limit.")
    groups = data["sequence_id"]
    if groups.shape != (n,) or groups.dtype.kind not in "USiu" or (groups.astype(str) == "").any():
        raise ValueError("Each frame needs a nonempty sequence identifier.")
    if data["bbox_xyxy"].shape != (n, 4):
        raise ValueError("Invalid paired bounding boxes.")
    detected = torch.from_numpy(data["detected"].astype(bool).copy())
    residual = torch.full((n, 4), float("nan"))
    boxes = torch.from_numpy(data["bbox_xyxy"].astype(np.float32).copy())
    residual[detected] = box_residual(boxes[detected], p[detected], calibration)
    return context, residual, detected, groups.astype(str), provenance


def load_dataset(path, calibration):
    with np.load(path, allow_pickle=False) as arrays:
        context, residual, detected, groups, provenance = _validate_arrays(arrays, calibration)
    if context.shape[1] != FEATURE_DIM:
        raise ValueError("Unexpected T2 context layout.")
    return {
        "context": context,
        "residual": residual,
        "detected": detected,
        "groups": groups,
        "provenance": provenance,
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    }


def split_sequences(groups, validation_fraction=0.2, seed=42):
    """Never split neighboring frames from one sequence across training/validation."""
    unique = np.unique(groups)
    if len(unique) < 2 or not 0 < validation_fraction < 1:
        raise ValueError("PAM requires at least two independent sequences and a validation fraction in (0,1).")
    unique = np.random.default_rng(seed).permutation(unique)
    count = min(len(unique) - 1, max(1, round(len(unique) * validation_fraction)))
    validation = np.isin(groups, unique[:count])
    return torch.from_numpy(np.flatnonzero(~validation)), torch.from_numpy(np.flatnonzero(validation))
