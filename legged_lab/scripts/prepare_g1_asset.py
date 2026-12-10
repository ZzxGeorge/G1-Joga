"""Copy a supplied G1 rev 1.0 model and generate its soccer foot colliders.

Original URDF/meshes remain unchanged. Only the generated soccer URDF replaces
the four tiny sole spheres on each foot with that foot's visual mesh collider.
Isaac Lab imports these two colliders as convex hulls. No Isaac Sim is required
to run this preparation script.
"""

import argparse
import copy
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path


def prepare_asset(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    local_manifest = destination / "asset_manifest.json"
    existing = json.loads(local_manifest.read_text(encoding="utf-8")) if local_manifest.is_file() else None
    original = source.read_bytes()
    tree = ET.ElementTree(ET.fromstring(original))
    root = tree.getroot()
    joints = [j for j in root.findall("joint") if j.get("type") not in ("fixed", "floating")]
    if source.name != "g1_29dof_rev_1_0.urdf" or len(joints) != 29:
        raise ValueError("Use the supplied g1_29dof_rev_1_0.urdf with 29 actuated joints.")
    destination.mkdir(parents=True, exist_ok=True)

    def write_checked(relative, data):
        target = (destination / relative).resolve()
        if not target.is_relative_to(destination):
            raise ValueError("Asset paths must stay inside the destination directory.")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite a different asset: {target}")
        if not target.exists():
            target.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    hashes = {source.name: write_checked(source.name, original)}
    for name in sorted({m.get("filename") for m in root.findall(".//mesh")}):
        path = (source.parent / name).resolve()
        if not path.is_relative_to(source.parent):
            raise ValueError("Mesh paths must stay inside the source model directory.")
        hashes[name] = write_checked(name, path.read_bytes())
    for side in ("left", "right"):
        link = next(link for link in root.findall("link") if link.get("name") == f"{side}_ankle_roll_link")
        for collision in list(link.findall("collision")):
            link.remove(collision)
        visual = link.find("visual")
        if visual is None or visual.find("geometry/mesh") is None:
            raise ValueError("Expected a mesh visual on each G1 foot.")
        collision = ET.SubElement(link, "collision")
        if visual.find("origin") is not None:
            collision.append(copy.deepcopy(visual.find("origin")))
        collision.append(copy.deepcopy(visual.find("geometry")))
    soccer = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    hashes["g1_29dof_rev_1_0_soccer.urdf"] = write_checked("g1_29dof_rev_1_0_soccer.urdf", soccer)
    license_path = source.parent / "LICENSE"
    if not license_path.is_file():
        license_path = source.parent.parent.parent / "LICENSE"
    if not license_path.is_file():
        raise ValueError("Keep the source unitree_ros LICENSE alongside the imported model.")
    hashes["LICENSE"] = write_checked("LICENSE", license_path.read_bytes())
    if source.parent == destination and existing:
        # Rebuilding from the vendored original must retain the upstream model's
        # provenance, rather than assigning this project's current Git commit.
        if existing["sha256"].get(source.name) != hashlib.sha256(original).hexdigest():
            raise ValueError("Vendored original does not match the recorded upstream SHA256.")
        source_commit = existing["source_commit"]
    else:
        version = subprocess.run(["git", "-C", str(source.parent), "rev-parse", "HEAD"], capture_output=True, text=True)
        source_commit = version.stdout.strip() if version.returncode == 0 else None
    manifest = {
        "source_repository": "https://github.com/unitreerobotics/unitree_ros",
        "source_commit": source_commit,
        "source_urdf": "robots/g1_description/g1_29dof_rev_1_0.urdf",
        "modifications": "Only foot collisions in the soccer variant: sole spheres -> visual mesh convex hulls.",
        "sha256": hashes,
    }
    write_checked("asset_manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    return manifest


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=repo / "legged_lab/assets/unitree_g1/g1_29dof_rev_1_0.urdf")
    parser.add_argument("--destination", type=Path, default=repo / "legged_lab/assets/unitree_g1")
    args = parser.parse_args()
    manifest = prepare_asset(args.source, args.destination)
    print(f"Prepared G1 model: {len(manifest['sha256'])} asset files; original URDF retained unchanged.")
