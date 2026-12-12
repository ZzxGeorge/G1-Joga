"""Playback-only ball velocity arrows, built from local non-physical shapes.

Green = commanded world XY velocity; blue = measured world XY velocity.
No simulator imports until the visualizer is constructed, so geometry is CPU-testable.
"""

import torch


def velocity_arrow_transforms(
    ball_pos_w,
    velocity_w,
    ball_radius,
    *,
    meters_per_mps=0.5,
    max_length_m=1.5,
    min_speed_m_s=0.03,
    height_offset_m=0.04,
    thickness=1.0,
):
    """Resolve a +X unit arrow (80% shaft, 20% tip) into world-space transforms.

    Tail starts just outside the ball silhouette, near its bottom. Zero/near-zero
    XY speeds are masked rather than displayed with an arbitrary direction.
    Vertical velocity and the robot's orientation do not affect these arrows.
    """
    if meters_per_mps <= 0 or max_length_m <= 0 or min_speed_m_s < 0:
        raise ValueError("Arrow length scales must be positive; minimum speed must be nonnegative.")
    xy = velocity_w[:, :2]
    speed = xy.norm(dim=-1)
    direction = xy / speed[:, None].clamp_min(1e-8)
    length = (speed * meters_per_mps).clamp_max(max_length_m)
    tail = ball_pos_w.clone()
    tail[:, :2] += direction * (ball_radius + 0.025)
    tail[:, 2] += height_offset_m - ball_radius
    shaft_pos, tip_pos = tail.clone(), tail.clone()
    shaft_pos[:, :2] += direction * (0.4 * length[:, None])
    tip_pos[:, :2] += direction * (0.9 * length[:, None])
    yaw = torch.atan2(xy[:, 1], xy[:, 0])
    orientations = ball_pos_w.new_zeros((len(ball_pos_w), 4))
    orientations[:, 0] = torch.cos(yaw / 2)
    orientations[:, 3] = torch.sin(yaw / 2)
    scales = ball_pos_w.new_full((len(ball_pos_w), 3), thickness)
    scales[:, 0] = length
    visible = (speed >= min_speed_m_s) & (speed > 0)
    return shaft_pos, tip_pos, orientations, scales, visible


class BallVelocityVisualizer:
    """Four instanced local primitives: shaft/tip for command and actual velocity."""

    def __init__(self, ball_radius, meters_per_mps=0.5):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        if meters_per_mps <= 0:
            raise ValueError("--ball_arrow_scale must be positive.")
        self.ball_radius = ball_radius
        self.meters_per_mps = meters_per_mps
        self.markers = {}
        for name, color in (("command", (0.0, 1.0, 0.0)), ("actual", (0.05, 0.35, 1.0))):
            material = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.6)
            pair = []
            for part, shape in (
                ("shaft", sim_utils.CylinderCfg(radius=0.014, height=0.8, axis="X", visual_material=material)),
                ("tip", sim_utils.ConeCfg(radius=0.03, height=0.2, axis="X", visual_material=material)),
            ):
                marker = VisualizationMarkers(
                    VisualizationMarkersCfg(prim_path=f"/Visuals/BallVelocity/{name}/{part}", markers={part: shape})
                )
                marker.set_visibility(False)
                pair.append(marker)
            self.markers[name] = pair
        print(
            "[INFO] Ball arrows: GREEN=command, BLUE=actual world XY velocity; "
            f"{meters_per_mps:g} m per 1 m/s, capped at 1.5 m; hidden below 0.03 m/s.",
            flush=True,
        )

    def update(self, ball_pos_w, command_w, ball_velocity_w):
        # Slightly different height/thickness keeps aligned arrows distinguishable.
        for name, velocity, height, thickness in (
            ("command", command_w, 0.04, 1.0),
            ("actual", ball_velocity_w, 0.075, 0.65),
        ):
            shaft_pos, tip_pos, orientations, scales, visible = velocity_arrow_transforms(
                ball_pos_w,
                velocity,
                self.ball_radius,
                meters_per_mps=self.meters_per_mps,
                height_offset_m=height,
                thickness=thickness,
            )
            show = bool(visible.any())
            for marker, positions in zip(self.markers[name], (shaft_pos, tip_pos)):
                marker.set_visibility(show)
                if show:
                    marker.visualize(
                        translations=positions[visible], orientations=orientations[visible], scales=scales[visible]
                    )
