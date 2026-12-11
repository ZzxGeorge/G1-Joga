"""Explicit per-body contact filters for cloned robot environments."""

from collections.abc import Sequence


def apply_self_collision_exclusions(stage, robot_path: str, body_pairs: Sequence[tuple[str, str]]) -> None:
    """Author physical body-pair exclusions before cloning/physics replication.

    Unlike contact-sensor filters, these relationships change collision response.
    USD remaps their targets when the robot/environment is cloned. Existing
    exclusions are preserved; ground, ball and other body pairs remain enabled.
    """
    from pxr import UsdPhysics

    resolved = []
    for first, second in body_pairs:
        if first == second or any(not name or "/" in name for name in (first, second)):
            raise ValueError(f"Expected two distinct robot body names: {(first, second)}")
        bodies = [stage.GetPrimAtPath(f"{robot_path}/{name}") for name in (first, second)]
        for body, name in zip(bodies, (first, second)):
            if not body.IsValid() or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f"Collision exclusion body is not a rigid body: {robot_path}/{name}")
        resolved.append(bodies)
    # Validate every pair before changing the stage.
    for first, second in resolved:
        UsdPhysics.FilteredPairsAPI.Apply(first).CreateFilteredPairsRel().AddTarget(second.GetPath())


def self_contact_filter_patterns(
    body_paths: Sequence[str], source_path: str, env_path: str, env_regex_ns: str
) -> list[str]:
    """Each expression must identify one target per environment, excluding the source."""
    paths = sorted(set(body_paths))
    if source_path not in paths:
        raise ValueError(f"Self-contact source is not a rigid body: {source_path}")
    if any(not path.startswith(env_path + "/") for path in paths):
        raise ValueError("Self-contact targets must belong to the source environment.")
    targets = [env_regex_ns + path[len(env_path) :] for path in paths if path != source_path]
    if not targets:
        raise ValueError("Self-contact sensing needs at least one other robot body.")
    return targets
