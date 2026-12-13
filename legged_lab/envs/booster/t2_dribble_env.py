"""运球：按目标球速持续控制足球，并逐步提高转向命令的频率。"""

import math

import torch
from isaaclab.utils.math import euler_xyz_from_quat

from legged_lab.envs.booster.soccer_base_env import SoccerBaseEnv
from legged_lab.mdp.soccer import SoccerStepTracker
from legged_lab.mdp.t2_dribble import (
    DribbleMotion,
    advance_dribble_exploration,
    sample_dribble_ball,
)
from legged_lab.utils.curriculum import stage_value


class T2DribbleEnv(SoccerBaseEnv):
    @property
    def stage_cfg(self):
        return getattr(self.cfg.curriculum, self.cfg.curriculum.stage)

    def normalization_floor(self, reference):
        """给三帧命令、航向角和球观测设置尺度下限，防止无球训练后输入突变。"""
        floor = torch.zeros_like(reference)
        n = self.cfg.robot.history_length * self.num_actor_obs_per_step
        history = floor[..., :n].reshape(-1, self.num_actor_obs_per_step)
        history[:, -8:-5] = self.cfg.curriculum.command_std_floor
        history[:, -5] = 0.5
        history[:, -4:] = self.cfg.curriculum.ball_std_floor
        if floor.shape[-1] > n:
            floor[..., -6:] = self.cfg.curriculum.ball_std_floor
        return floor

    def _curriculum(self):
        stage = self.stage_cfg
        return {"resampling_s": stage.resampling_s or stage_value(self.cfg.curriculum.resampling_s, self.iteration)}

    def _sample_initial_ball_state(self, env_ids):
        xy, velocity = super()._sample_initial_ball_state(env_ids)
        stage = self.stage_cfg
        if not stage.rolling_probability and not stage.near_probability:
            return xy, velocity
        draw = torch.rand(len(env_ids), device=self.device)
        return sample_dribble_ball(stage, self.cfg.curriculum, xy, velocity, draw, self._uniform)

    def _ball_is_lost(self, state):
        limit = self.stage_cfg.lost_distance_m
        if limit is None:
            return self._zeros(dtype=torch.bool)
        return state["ball_distance"] > limit

    def _allocate_buffers(self):
        super()._allocate_buffers()
        self.dribble_best_distance = self._zeros()
        self.dribble_elapsed_s = self._zeros()
        self.dribble_touch_age_s = self._zeros()
        self.dribble_touch_time_s = self._zeros()
        self.dribble_touch_pending = self._zeros(dtype=torch.bool)
        self.dribble_touch_confirmed = self._zeros(dtype=torch.bool)
        self.dribble_failed = self._zeros(dtype=torch.bool)
        self.dribble_initial_in_fov = self._zeros(dtype=torch.bool)
        self.gait = SoccerStepTracker(self._zeros)
        self.motion = DribbleMotion(self._zeros, self.cfg.curriculum, self.step_dt)

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return
        completed = env_ids[self.dribble_elapsed_s[env_ids] > 0]
        if len(completed):
            log = self.extras.setdefault("log", {})
            lost = self._ball_is_lost(self.soccer_state)[completed]
            self.motion.log(log, completed, lost)
            log["Locomotion/fall_rate"] = self.dribble_failed[completed].float()
        if len(completed) and not self.cfg.mask_ball_observations:
            confirmed = self.dribble_touch_confirmed[completed]
            self.extras.setdefault("log", {}).update(
                {
                    "Dribble/first_touch_rate": confirmed.float(),
                    "Dribble/raw_foot_touch_rate": self.has_struck[completed].float(),
                    "Dribble/time_to_touch_capped_s": torch.where(
                        confirmed, self.dribble_touch_time_s[completed], self.max_episode_length_s
                    ),
                    "Dribble/fall_before_touch_rate": (self.dribble_failed[completed] & ~confirmed).float(),
                    "Dribble/fall_rate": self.dribble_failed[completed].float(),
                    "Dribble/initial_ball_in_fov_rate": self.dribble_initial_in_fov[completed].float(),
                }
            )
            if confirmed.any():
                self.extras["log"]["Dribble/time_to_first_touch_success_s"] = self.dribble_touch_time_s[completed][
                    confirmed
                ].clone()
        super().reset(env_ids)
        self.gait.reset(env_ids)
        self.motion.reset(env_ids)
        for name in (
            "dribble_elapsed_s",
            "dribble_touch_age_s",
            "dribble_touch_time_s",
            "dribble_touch_pending",
            "dribble_touch_confirmed",
            "dribble_failed",
        ):
            getattr(self, name)[env_ids] = 0
        self.dribble_best_distance[env_ids] = self._geometry()["nearest_foot_distance"][env_ids]
        self.dribble_initial_in_fov[env_ids] = self._camera_ball()[1][env_ids]

    def _update_events(self, state):
        super()._update_events(state)
        root_height = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        failed = state["fallen"]
        self.dribble_failed[:] = failed
        state["dribble_failed"] = failed
        state["dribble_safe_height"] = root_height > (
            self.cfg.robot.terminate_torso_height_m + self.cfg.curriculum.touch_root_height_margin_m
        )
        state["dribble_ground_ball"] = self.ball.data.root_pos_w[:, 2] < (
            self.scene.env_origins[:, 2] + self.cfg.ball.radius_m + self.cfg.ball.ground_tolerance_m
        )
        advance_dribble_exploration(state, self, self.cfg.curriculum, self.step_dt)
        self.motion.advance(state, self)

    def _apply_task_curriculum(self):
        stages = ("walk", "chase", "carry", "turn", "full", "touch", "straight", "legacy_full")
        self.extras["log"]["Curriculum/dribble_stage"] = stages.index(self.cfg.curriculum.stage)
        if self.stage_cfg.command_schedule:
            speed, angle = stage_value(self.stage_cfg.command_schedule, self.iteration)
            self.extras["log"]["Curriculum/speed_limit"] = speed
            self.extras["log"]["Curriculum/heading_deg"] = angle

    def _sample_commands(self, env_ids):
        if len(env_ids) == 0:
            return
        commands = self.cfg.commands
        speeds, headings = commands.speed_range_m_s, commands.heading_range_rad
        if self.stage_cfg.command_schedule:
            upper, angle = stage_value(self.stage_cfg.command_schedule, self.iteration)
            speeds = (speeds[0], upper)
            headings = (-math.radians(angle), math.radians(angle))
        speed = self._uniform(speeds, len(env_ids))
        standing = torch.rand(len(env_ids), device=self.device) < commands.standing_probability
        speed[standing] = 0
        yaw = euler_xyz_from_quat(self.robot.data.root_quat_w[env_ids])[2]
        direction = yaw + self._uniform(headings, len(env_ids))
        self._set_velocity_commands(env_ids, speed, direction, self._curriculum()["resampling_s"])
