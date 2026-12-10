"""接球：从课程指定距离/角度发球，学习侧脚停球并保持稳定。"""

import math

import torch

from legged_lab.envs.booster.soccer_base_env import SoccerBaseEnv
from legged_lab.utils.curriculum import stage_value


class T2ReceiveEnv(SoccerBaseEnv):
    def _curriculum(self):
        cfg = self.cfg.curriculum
        return {
            "distance_m": stage_value(cfg.distance_m, self.iteration),
            "bearing_deg": stage_value(cfg.bearing_deg, self.iteration),
            "lateral_offset_m": stage_value(cfg.lateral_offset_m, self.iteration),
            "speed_m_s": stage_value(cfg.speed_m_s, self.iteration),
            "settle_s": stage_value(cfg.settle_s, self.iteration),
            "side_threshold": stage_value(cfg.side_threshold, self.iteration),
        }

    def _sample_commands(self, env_ids):
        self.command[env_ids] = torch.tensor(self.cfg.commands.velocity, device=self.device)
        self.command_remaining[env_ids] = self.cfg.scene.max_episode_length_s + 1

    def _sample_initial_ball_state(self, env_ids):
        stage = self._curriculum()
        count = len(env_ids)
        max_bearing = math.radians(stage["bearing_deg"])
        bearing = self._uniform((-max_bearing, max_bearing), count)
        distance = self._uniform(stage["distance_m"], count)
        xy = torch.stack((distance * bearing.cos(), distance * bearing.sin()), dim=-1)
        offset = stage["lateral_offset_m"]
        target = torch.stack((torch.full_like(distance, 0.2), self._uniform((-offset, offset), count)), dim=-1)
        direction = target - xy
        velocity = torch.zeros(count, 3, device=self.device)
        velocity[:, :2] = (
            direction
            / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            * self._uniform(stage["speed_m_s"], count)[:, None]
        )
        return xy, velocity

    def _task_success(self, state):
        return self.settle_time >= self._curriculum()["settle_s"]
