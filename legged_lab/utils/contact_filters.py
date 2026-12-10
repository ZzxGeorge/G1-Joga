"""Explicit per-body contact filters for cloned robot environments."""

from collections.abc import Sequence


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
