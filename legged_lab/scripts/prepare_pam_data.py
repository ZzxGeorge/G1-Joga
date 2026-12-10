"""Pair raw T2 detection/MoCap/state streams (<=8 ms) into a PAM NPZ dataset.

Run from repository root: python -m legged_lab.scripts.prepare_pam_data --help
"""

import argparse
import json
from pathlib import Path

from legged_lab.perception.pam import PamCalibration
from legged_lab.perception.pam_data import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="One raw NPZ per independent capture sequence.")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--provenance", required=True, choices=("hardware", "sim_target", "synthetic_test"))
    args = parser.parse_args()
    report = prepare_dataset(args.inputs, args.output, PamCalibration.load(args.calibration), args.provenance)
    Path(args.output + ".report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
