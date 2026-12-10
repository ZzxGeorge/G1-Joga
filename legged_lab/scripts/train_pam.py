"""Fit Joga PAM offline on paired T2 data; save the best sequence-held-out model."""

import argparse
import json
from pathlib import Path

from legged_lab.perception.pam import PamCalibration
from legged_lab.perception.pam_data import load_dataset
from legged_lab.perception.pam_training import fit_pam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[128, 128])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--visibility_weight", type=float, default=1.0)
    parser.add_argument("--validation_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = vars(parser.parse_args())
    calibration = PamCalibration.load(args.pop("calibration"))
    data = load_dataset(args.pop("data"), calibration)
    result = fit_pam(
        data,
        calibration,
        **args,
        progress=lambda epoch, metrics: print(f"epoch={epoch} val_nll={metrics['joint_nll']:.5f}"),
    )
    Path(args["output"] + ".metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
