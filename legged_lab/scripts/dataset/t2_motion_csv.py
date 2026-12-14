"""将 motphys_t2 另存为 URDF 的 31 关节可视化 CSV 或 MuJoCo / AMP 的 23 关节 CSV。"""

import argparse
import csv
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

URDF_PATH = Path(__file__).resolve().parents[2] / "assets/booster_t2/T2_v1p2_31dof.urdf"


@lru_cache(maxsize=1)
def urdf_columns():
    """按 URDF 的运动关节声明顺序建立映射，None 代表没有实测值的手腕。"""
    joints = [
        j.attrib["name"]
        for j in ET.parse(URDF_PATH).getroot().findall("joint")
        if j.get("type") in ("revolute", "continuous")
    ]
    source = ["aa_head_yaw_joint", "head_pitch_joint"]
    for side in ("left", "right"):
        source.extend(
            f"{side}_{axis}_joint" for axis in ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw")
        )
    source.extend(f"waist_{axis}_joint" for axis in ("pitch", "roll", "yaw"))
    for side in ("left", "right"):
        source.extend(
            f"{side}_{axis}_joint"
            for axis in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")
        )
    wrists = {f"{side}_wrist_{axis}_joint" for side in ("left", "right") for axis in ("pitch", "yaw", "roll")}
    if len(joints) != 31 or set(joints) != set(source) | wrists:
        raise ValueError(f"Unexpected T2 joint names in {URDF_PATH}")
    source_index = {name: i for i, name in enumerate(source, start=7)}
    return tuple(source_index.get(name) for name in joints)


def _read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.reader(stream) if row]
    if not rows:
        raise ValueError(f"{path}: empty motion file.")
    width = len(rows[0])
    # 83 列为 extract_csv_data.py 导出的 AMP 完整帧，前 30 列与旧 CSV 一致。
    if width not in (30, 32, 38, 83) or any(len(row) != width for row in rows):
        raise ValueError(f"{path}: expected a consistent T2 layout of 30, 32, 38 or 83 columns.")
    if not np.isfinite(np.asarray(rows, dtype=np.float64)).all():
        raise ValueError(f"{path}: motion contains non-finite values.")
    return rows


def read_body_rows(path, with_head=False):
    """保留原始数值文本，只选根位姿和身体关节，不改帧序、符号和单位。"""
    rows = _read_rows(path)
    width = len(rows[0])
    if with_head and width not in (32, 38):
        raise ValueError(f"{path}: --with_head expects 32 or 38 columns, found {width}.")
    if width == 38:
        mapping = urdf_columns()
        body = [7 + mapping.index(i) for i in range(9, 32)]
        return [row[:7] + [row[i] for i in body] for row in rows]
    # motphys_t2 在根位姿后保留头部 yaw / pitch；双臂、腰、双腿已按 XML 排列。
    start = 9 if width == 32 else 7
    return [row[:7] + row[start : start + 23] for row in rows]


def load_csv_motion(path, with_head=False):
    """MuJoCo qpos 用 wxyz。文件和 AMP 输出均为 xyzw。"""
    data = np.asarray(read_body_rows(path, with_head), dtype=np.float32)
    return data[:, :3], data[:, [6, 3, 4, 5]], data[:, 7:30]


def export_body_csv(source, destination, *, urdf31=False):
    """将带头部的原始 CSV 另存为 30 或 38 列，绝不写回源文件。"""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or (destination.exists() and source.samefile(destination)):
        raise ValueError("Choose a separate output directory for the exported CSV.")
    if urdf31:
        rows = _read_rows(source)
        if len(rows[0]) != 32:
            raise ValueError(f"{source}: URDF export requires the original 32-column motphys_t2 CSV.")
        mapping = urdf_columns()
        rows = [row[:7] + ["0.000000" if i is None else row[i] for i in mapping] for row in rows]
    else:
        rows = read_body_rows(source, with_head=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=Path("legged_lab/envs/booster/datasets/motphys_t2"))
    parser.add_argument("--urdf31", action="store_true", help="Keep head motion and insert six neutral wrist angles.")
    parser.add_argument("--output_dir", type=Path)
    args = parser.parse_args()
    dof = 31 if args.urdf31 else 23
    output = args.output_dir or Path(f"outputs/motphys_t2_{dof}dof")
    files = sorted(args.input_dir.glob("*.csv"))
    if not files:
        parser.error(f"No CSV files found in {args.input_dir}")
    total = sum(export_body_csv(path, output / path.name, urdf31=args.urdf31) for path in files)
    print(f"{len(files)} files, {total} frames, {7+dof} columns -> {output}")
