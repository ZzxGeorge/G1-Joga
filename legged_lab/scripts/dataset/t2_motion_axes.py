"""检查 38 列 T2 可视化 CSV，仅在新目录校正误用世界系 -Y 向上的动作。"""

import argparse
import csv
import shutil
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

if __package__:
    from .t2_motion_csv import URDF_PATH, urdf_columns
else:
    from t2_motion_csv import URDF_PATH, urdf_columns


def _vector(node, key):
    return np.fromstring(node.get(key), sep=" ")


@lru_cache(maxsize=1)
def _foot_model():
    """从本仓库 31 关节模型提取腰腿运动链和双脚可视网格，单位为米。"""
    urdf_columns()  # 校验运动关节集合，与 38 列导出器保持一致。
    root = ET.parse(URDF_PATH).getroot()
    joints = [j for j in root.findall("joint") if j.get("type") in ("revolute", "continuous")]
    chain = []
    for col, joint in enumerate(joints, 7):
        if not any(part in joint.get("name") for part in ("waist", "hip", "knee", "ankle")):
            continue
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        origin = joint.find("origin")
        chain.append(
            (parent, child, col, _vector(origin, "xyz"), _vector(origin, "rpy"), _vector(joint.find("axis"), "xyz"))
        )

    # 二进制 STL 的每个三角形占 50 字节，双脚网格在对应 link 下无偏移。
    triangle = np.dtype([("normal", "<3f4"), ("vertices", "<9f4"), ("attr", "<u2")])
    meshes = {}
    for side in ("left", "right"):
        link = f"{side}_ankle_roll_link"
        visual = root.find(f"./link[@name='{link}']/visual")
        origin = visual.find("origin")
        if np.any(_vector(origin, "xyz")) or np.any(_vector(origin, "rpy")):
            raise ValueError(f"Unexpected visual offset for {link}")
        path = URDF_PATH.parent / visual.find("geometry/mesh").get("filename")
        vertices = np.fromfile(path, dtype=triangle, offset=84)["vertices"].reshape(-1, 3)
        meshes[link] = np.unique(vertices, axis=0)
    return chain, meshes


def _rotate_row(row, axis, angle):
    """只传播世界系高度对应的旋转矩阵第三行，按 Rodrigues 公式右乘关节旋转。"""
    c, s = np.cos(angle), np.sin(angle)
    return row * c + np.cross(row, axis) * s + (row @ axis)[:, None] * axis * (1 - c)


def sole_height(data):
    """每帧双脚可视网格最低点的世界系 Z 坐标。"""
    chain, meshes = _foot_model()
    x, y, z, w = data[:, 3:7].T
    row = np.column_stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))
    frames = {"trunk": (data[:, 2], row)}
    for parent, child, col, xyz, rpy, axis in chain:
        height, row = frames[parent]
        height = height + row @ xyz
        # URDF 的固定旋转为 Rz(yaw) Ry(pitch) Rx(roll)。
        for i in (2, 1, 0):
            if rpy[i]:
                row = _rotate_row(row, np.eye(3)[i], rpy[i])
        frames[child] = height, _rotate_row(row, axis, data[:, col : col + 1])
    lowest = np.full(len(data), np.inf)
    for link, vertices in meshes.items():
        height, row = frames[link]
        lowest = np.minimum(lowest, height + (row @ vertices.T).min(axis=1))
    return lowest


def correct_axes(data):
    """仅处理躯干上轴、平移幅度同时符合 -Y 向上的片段。返回新数组或 None。"""
    if data.ndim != 2 or data.shape[1] != 38 or not len(data) or not np.isfinite(data).all():
        raise ValueError("Expected finite 38-column T2 motion data")
    q = data[:, 3:7]
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    if np.any(abs(norms - 1) > 1e-3):
        raise ValueError("Expected unit xyzw quaternions")
    x, y, z, w = (q / norms).T
    up_y = 2 * (y * z - x * w)
    if np.mean(up_y) >= -0.85 or np.ptp(data[:, 2]) <= 1.0 or np.ptp(data[:, 1]) >= 0.35:
        return None

    # 绕世界 X 轴转 -90°。位置和姿态必须同步旋转，原 Z 方向的位移改为水平 Y。
    fixed = data.astype(np.float64, copy=True)
    fixed[:, 1] = data[:, 2] - data[0, 2]
    fixed[:, 2] = -data[:, 1]
    quat = np.column_stack((x - w, y + z, z - y, w + x)) / np.sqrt(2)
    # q 与 -q 表示同一旋转，连续取同一半球以免查看器插值绕远路。
    flip = np.sum(quat[1:] * quat[:-1], axis=1) < 0
    quat[1:] *= np.cumprod(np.where(flip, -1, 1))[:, None]
    fixed[:, 3:7] = quat

    # 原 -Y 没有可靠的绝对地面零点。用局部中位数估计支撑面，保留短时腾空。
    ground = sole_height(fixed)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(ground, 10, mode="edge"), 21)
    fixed[:, 2] -= np.minimum(ground, np.median(windows, axis=1))
    return fixed


def export_visualization(source, output):
    """正常文件逐字节复制。校正文件仅替换前 7 列，原始关节文本保持不变。"""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise ValueError("Choose a separate output path")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.reader(stream) if row]
    data = np.asarray(rows, dtype=np.float64)
    fixed = correct_axes(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    if fixed is None:
        shutil.copyfile(source, output)
        return None
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for row, pose in zip(rows, fixed[:, :7]):
            writer.writerow([f"{v:.9f}" for v in pose] + row[7:])
    return (source.name, len(rows), data[:, 2].min(), data[:, 2].max(), fixed[:, 2].min(), fixed[:, 2].max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=Path("outputs/motphys_t2_31dof"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/motphys_t2_31dof_fixed"))
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*.csv"))
    if not files:
        parser.error("No CSV files found. Run t2_motion_csv.py --urdf31 first.")
    if args.output_dir.resolve() == args.input_dir.resolve():
        parser.error("Choose a separate output directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir.with_name(args.output_dir.name + "_report.csv")
    with report.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "frames", "old_z_min_m", "old_z_max_m", "new_z_min_m", "new_z_max_m"])
        count = 0
        for path in files:
            result = export_visualization(path, args.output_dir / path.name)
            if result:
                writer.writerow(result)
                count += 1
    print(f"Corrected {count}/{len(files)} files -> {args.output_dir}, report -> {report}")
