"""Evaluate a frozen PAM on external sequences, or reproduce its validation split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from legged_lab.perception.pam import FrozenPam
from legged_lab.perception.pam_data import load_dataset
from legged_lab.perception.pam_training import evaluate_pam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("external", "validation"), default="external")
    parser.add_argument("--allow_synthetic", action="store_true", help="Only for pipeline smoke tests.")
    args = parser.parse_args()
    pam = FrozenPam(args.checkpoint, args.device, args.allow_synthetic)
    data = load_dataset(args.data, pam.calibration)
    training = pam.training
    if args.split == "validation":
        if training["dataset_sha256"] != data["sha256"]:
            raise ValueError("Validation replay requires the original dataset hash.")
        indices = torch.from_numpy(np.flatnonzero(np.isin(data["groups"], training["validation_sequences"])))
    else:
        used = set(training["train_sequences"] + training["validation_sequences"])
        if used & set(data["groups"]):
            raise ValueError("External evaluation sequences overlap fitting/validation; use new sequence IDs/data.")
        indices = None
    metrics = evaluate_pam(pam.model, data, indices, training["visibility_weight"])
    result = {
        "split": args.split,
        "model": pam.metadata,
        "data_sha256": data["sha256"],
        "data_provenance": data["provenance"],
        "metrics": metrics,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
