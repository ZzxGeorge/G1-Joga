"""运球：按目标球速持续控制足球，并逐步提高转向命令的频率。"""

import torch
from isaaclab.utils.math import euler_xyz_from_quat

from legged_lab.envs.booster.soccer_base_env import SoccerBaseEnv
from legged_lab.mdp.t2_dribble import advance_dribble_exploration
from legged_lab.utils.curriculum import stage_value


class T2DribbleEnv(SoccerBaseEnv):
    def _curriculum(self):
        stage = getattr(self.cfg.curriculum, self.cfg.curriculum.stage)
        return {"resampling_s": stage.resampling_s or stage_value(self.cfg.curriculum.resampling_s, self.iteration)}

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

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return
        completed = env_ids[self.dribble_elapsed_s[env_ids] > 0]
        if len(completed):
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
        contact = self.contact.data.net_forces_w_history[:, :, self.termination_ids].norm(dim=-1)
        failed = (root_height < self.cfg.robot.terminate_torso_height_m) | (contact.flatten(1).amax(-1) > 1)
        self.dribble_failed[:] = failed
        state["dribble_failed"] = failed
        state["dribble_safe_height"] = root_height > (
            self.cfg.robot.terminate_torso_height_m + self.cfg.curriculum.touch_root_height_margin_m
        )
        state["dribble_ground_ball"] = self.ball.data.root_pos_w[:, 2] < (
            self.scene.env_origins[:, 2] + self.cfg.ball.radius_m + self.cfg.ball.ground_tolerance_m
        )
        advance_dribble_exploration(state, self, self.cfg.curriculum, self.step_dt)

    def _apply_task_curriculum(self):
        self.extras["log"]["Curriculum/dribble_stage"] = ("touch", "straight", "full").index(self.cfg.curriculum.stage)

    def _sample_commands(self, env_ids):
        if len(env_ids) == 0:
            return
        commands = self.cfg.commands
        speed = self._uniform(commands.speed_range_m_s, len(env_ids))
        standing = torch.rand(len(env_ids), device=self.device) < commands.standing_probability
        speed[standing] = 0
        yaw = euler_xyz_from_quat(self.robot.data.root_quat_w[env_ids])[2]
        direction = yaw + self._uniform(commands.heading_range_rad, len(env_ids))
        self._set_velocity_commands(env_ids, speed, direction, self._curriculum()["resampling_s"])
