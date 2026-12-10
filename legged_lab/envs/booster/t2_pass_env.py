"""传球：单次触球达到目标速度，随后站稳，并惩罚球的腾空。"""

from isaaclab.utils.math import euler_xyz_from_quat

from legged_lab.envs.booster.soccer_base_env import SoccerBaseEnv
from legged_lab.utils.curriculum import stage_value


class T2PassEnv(SoccerBaseEnv):
    def _curriculum(self):
        cfg = self.cfg.curriculum
        return {
            "zone_weight": stage_value(cfg.zone_weight, self.iteration),
            "speed": stage_value(cfg.speed_m_s, self.iteration),
        }

    def _sample_commands(self, env_ids):
        if len(env_ids) == 0:
            return
        speed = self._uniform(self._curriculum()["speed"], len(env_ids))
        yaw = euler_xyz_from_quat(self.robot.data.root_quat_w[env_ids])[2]
        direction = yaw + self._uniform(self.cfg.commands.heading_range_rad, len(env_ids))
        duration = (self.cfg.scene.max_episode_length_s + 1,) * 2
        self._set_velocity_commands(env_ids, speed, direction, duration)

    def _apply_task_curriculum(self):
        term = self.reward_manager.get_term_cfg("ball_in_strike_zone")
        term.weight = self._curriculum()["zone_weight"]
        self.reward_manager.set_term_cfg("ball_in_strike_zone", term)

    def _ball_is_lost(self, state):
        # 球踢出后继续训练站稳，不能因为球远离机器人就立刻重置。
        return super()._ball_is_lost(state) & ~self.has_struck
