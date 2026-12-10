"""Offline fitting/evaluation. No policy optimizer or simulator is involved."""

from pathlib import Path

import torch

from .pam import PerceptionAlignmentModel, pam_loss, save_pam
from .pam_data import split_sequences


@torch.inference_mode()
def evaluate_pam(model, data, indices=None, visibility_weight=1.0, batch_size=4096):
    model.eval()
    device = next(model.parameters()).device
    indices = torch.arange(len(data["context"])) if indices is None else indices
    if not len(indices):
        raise ValueError("Evaluation requires frames.")
    gaussian, bce, brier, probability_sum, visible_count = 0.0, 0.0, 0.0, 0.0, 0
    error_sum, square_sum, sigma_sum = torch.zeros(4), torch.zeros(4), torch.zeros(4)
    for ids in indices.split(batch_size):
        x, r, s = (data[key][ids].to(device) for key in ("context", "residual", "detected"))
        mu, sigma, logits = model(x)
        _, gnll, detection_bce = pam_loss(mu, sigma, logits, r, s, visibility_weight)
        gaussian += float(gnll) * len(ids)
        bce += float(detection_bce) * len(ids)
        probability_sum += float(logits.sigmoid().sum())
        brier += float((logits.sigmoid() - s.float()).square().sum())
        error = (mu[s] - r[s]).cpu()
        error_sum += error.sum(0)
        square_sum += error.square().sum(0)
        sigma_sum += sigma[s].cpu().sum(0)
        visible_count += int(s.sum())
    n = len(indices)
    return {
        "frames": n,
        "visible_frames": visible_count,
        "joint_nll": (gaussian + visibility_weight * bce) / n,
        "gaussian_nll_per_frame": gaussian / n,
        "detection_bce": bce / n,
        "detection_brier": brier / n,
        "detected_rate": visible_count / n,
        "mean_detection_probability": probability_sum / n,
        "residual_bias": (error_sum / visible_count).tolist() if visible_count else None,
        "residual_rmse": (square_sum / visible_count).sqrt().tolist() if visible_count else None,
        "predicted_sigma_mean": (sigma_sum / visible_count).tolist() if visible_count else None,
    }


def fit_pam(
    data,
    calibration,
    output,
    *,
    epochs=100,
    batch_size=1024,
    learning_rate=1e-3,
    weight_decay=1e-4,
    hidden_dims=(128, 128),
    dropout=0.1,
    visibility_weight=1.0,
    validation_fraction=0.2,
    seed=42,
    device="cpu",
    progress=None
):
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0 or weight_decay < 0 or visibility_weight <= 0:
        raise ValueError("Invalid PAM optimization settings.")
    torch.manual_seed(seed)
    train, validation = split_sequences(data["groups"], validation_fraction, seed)
    if not data["detected"][validation].any():
        raise ValueError("Validation sequences need detected frames to assess the box residual model.")
    model = PerceptionAlignmentModel(hidden_dims, dropout).to(device)
    model.fit_normalizers(*(data[k][train].to(device) for k in ("context", "residual", "detected")))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    initial_validation = evaluate_pam(model, data, validation, visibility_weight)
    settings = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "visibility_weight": visibility_weight,
        "validation_fraction": validation_fraction,
        "seed": seed,
        "dataset_sha256": data["sha256"],
        "initial_validation": initial_validation,
        "train_sequences": sorted(set(data["groups"][train.numpy()].tolist())),
        "validation_sequences": sorted(set(data["groups"][validation.numpy()].tolist())),
    }
    best, best_metrics = float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        order = train[torch.randperm(len(train))]
        for ids in order.split(batch_size):
            x, r, s = (data[k][ids].to(device) for k in ("context", "residual", "detected"))
            loss, _, _ = pam_loss(*model(x), r, s, visibility_weight)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite PAM training loss; check paired targets and calibration.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
        metrics = evaluate_pam(model, data, validation, visibility_weight)
        if not torch.isfinite(torch.tensor(metrics["joint_nll"])):
            raise ValueError("Non-finite PAM validation loss.")
        if metrics["joint_nll"] < best:
            best, best_metrics = metrics["joint_nll"], metrics
            save_pam(
                output,
                model,
                calibration,
                provenance=data["provenance"],
                training={**settings, "best_epoch": epoch, "validation": metrics},
            )
        if progress is not None:
            progress(epoch, metrics)
    return {
        "checkpoint": str(Path(output).resolve()),
        "provenance": data["provenance"],
        "calibration_sha256": calibration.digest,
        "settings": settings,
        "best_validation": best_metrics,
    }
