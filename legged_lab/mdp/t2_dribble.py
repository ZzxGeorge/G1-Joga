"""T2 dribble exploration rewards; engineering additions, not Joga Table V.

The helper advances once per policy step. RewardManager multiplies by step_dt,
so distance progress and discrete events are returned as rates.
"""

import math

import torch


def advance_dribble_exploration(state, buffers, cfg, dt):
    b, s = buffers, state
    b.dribble_elapsed_s += dt
    safe = (
        (-s["torso_gravity"][:, 2] >= math.cos(math.radians(cfg.max_touch_tilt_deg)))
        & s["dribble_safe_height"]
        & ~s["dribble_failed"]
    )
    ground_ball = s["dribble_ground_ball"]
    # Budget is bounded by the initial distance. Retreating/reapproaching earns nothing.
    distance = s["nearest_foot_distance"]
    progress = (b.dribble_best_distance - distance).clamp_min(0)
    s["dribble_approach_progress"] = progress * safe * ~b.dribble_touch_confirmed * ~b.dribble_touch_pending
    b.dribble_best_distance[:] = torch.minimum(b.dribble_best_distance, distance)
    new_contact = s["foot_ball_touch"] & ~b.previous_ball_contact
    start = new_contact & safe & ground_ball & ~b.dribble_touch_confirmed & ~b.dribble_touch_pending
    b.dribble_touch_time_s[start] = b.dribble_elapsed_s[start]
    b.dribble_touch_pending[:] = (b.dribble_touch_pending | start) & safe & ground_ball
    b.dribble_touch_age_s[:] = torch.where(b.dribble_touch_pending & ~start, b.dribble_touch_age_s + dt, 0.0)
    confirmed = b.dribble_touch_pending & (b.dribble_touch_age_s >= cfg.touch_confirmation_s - 1e-6)
    s["dribble_first_valid_touch"] = confirmed & ~b.dribble_touch_confirmed
    b.dribble_touch_confirmed |= confirmed
    b.dribble_touch_pending &= ~confirmed


def approach_progress(env):
    """Reward only new best progress towards either foot, before the first touch."""
    return env.soccer_state["dribble_approach_progress"] / env.step_dt


def first_valid_touch(env):
    """One bonus per episode, after the post-contact stability confirmation."""
    return env.soccer_state["dribble_first_valid_touch"].float() / env.step_dt


def fall(env):
    """Per-terminal-event cost; matches the environment's fall definition."""
    return env.soccer_state["dribble_failed"].float() / env.step_dt
