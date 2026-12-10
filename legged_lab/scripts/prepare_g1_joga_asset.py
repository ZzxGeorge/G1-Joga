"""Attach the author's Joga neck kinematics/inertia to the local G1 soccer model.

No Camera sensor or camera/neck visual meshes are added. The author's camera
frame is represented by a fixed transform, read relative to the tilt body after
fixed-joint merging. Original G1 and 29-DoF soccer assets are preserved.
"""

import copy
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path


def quaternion_to_rpy(quaternion):
    norm = math.sqrt(sum(x * x for x in quaternion))
    w, x, y, z = [x / norm for x in quaternion]
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1, min(1, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def prepare_joga_asset(asset_dir):
    asset_dir = Path(asset_dir)
    base = asset_dir / "g1_29dof_rev_1_0_soccer.urdf"
    neck = asset_dir / "joga_neck/joga_neck_kinematics.urdf"
    reference_path = asset_dir / "joga_reference.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    root = ET.parse(base).getroot()
    neck_root = ET.parse(neck).getroot()
    insertion = list(root).index(next(j for j in root.findall("joint") if j.get("name") == "left_shoulder_pitch_joint"))
    for link in neck_root.findall("link"):
        link = copy.deepcopy(link)
        link.set("name", "neck_" + link.get("name"))
        if link.findall("visual") or link.findall("collision"):
            raise ValueError("The requested geometric-camera neck must not require camera meshes/colliders.")
        root.append(link)
    mount = ET.SubElement(root, "joint", name="neck_mount_joint", type="fixed")
    ET.SubElement(mount, "parent", link="torso_link")
    ET.SubElement(mount, "child", link="neck_root")
    ET.SubElement(
        mount,
        "origin",
        xyz=" ".join(map(str, reference["neck_mount_pos"])),
        rpy=" ".join(map(str, quaternion_to_rpy(reference["neck_mount_quat_wxyz"]))),
    )
    for joint in neck_root.findall("joint"):
        joint = copy.deepcopy(joint)
        joint.set("name", "neck_" + joint.get("name"))
        for tag in ("parent", "child"):
            joint.find(tag).set("link", "neck_" + joint.find(tag).get("link"))
        if joint.get("type") == "revolute":
            root.insert(insertion, joint)
            insertion += 1
        else:
            root.append(joint)
    actual = [j.get("name") for j in root.findall("joint") if j.get("type") == "revolute"]
    if actual != reference["joint_names"]:
        raise ValueError("Generated model does not follow the author's 31-joint order.")
    ET.indent(root, space="  ")
    output = asset_dir / "g1_31dof_joga.urdf"
    attribution = (
        b'<?xml version="1.0" encoding="utf-8"?>\n'
        b"<!-- G1 body: Unitree BSD-3-Clause. Neck kinematics/inertias derived from\n"
        b" mfpeticco/joga-neck by Martin Peticco / Joga authors, CC BY 4.0.\n"
        b" Modified: attached to G1; neck/camera visuals omitted. See joga_neck/LICENSE\n"
        b" and README.md for attribution, source revision and changes. -->\n"
    )
    output.write_bytes(attribution + ET.tostring(root, encoding="utf-8", xml_declaration=False))
    files = [base, neck, reference_path, output, asset_dir / "joga_neck/LICENSE"]
    manifest = {
        "description": (
            "Original G1 body + soccer foot hulls + attributed Joga neck kinematics and inertias; no rendered camera."
        ),
        "neck_source": reference["neck_repository"],
        "neck_commit": reference["neck_commit"],
        "sha256": {p.relative_to(asset_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    (asset_dir / "joga_model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(prepare_joga_asset(Path(__file__).resolve().parents[1] / "assets/unitree_g1"))
