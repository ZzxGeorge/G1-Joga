"""运球：按目标球速持续控制足球，并逐步提高转向命令的频率。"""

import torch
from isaaclab.utils.math import euler_xyz_from_quat

from legged_lab.envs.booster.soccer_base_env import SoccerBaseEnv
from legged_lab.utils.curriculum import stage_value


class T2DribbleEnv(SoccerBaseEnv):
    def _curriculum(self):
        return {"resampling_s": stage_value(self.cfg.curriculum.resampling_s, self.iteration)}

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
