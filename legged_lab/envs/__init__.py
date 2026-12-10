# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# 任务注册

from legged_lab.envs.base.base_env import BaseEnv
from legged_lab.envs.base.base_env_config import BaseAgentCfg, BaseEnvCfg

from legged_lab.envs.booster.t1_env import T1Env
from legged_lab.envs.booster.t1_walk_cfg import (
    T1WalkAgentCfg, T1WalkFlatEnvCfg
)
from legged_lab.envs.booster.t2_env import T2Env
from legged_lab.envs.booster.t2_walk_cfg import (
    T2WalkAgentCfg, T2WalkFlatEnvCfg
)

from legged_lab.utils.task_registry import task_registry

task_registry.register("t1_walk", T1Env, T1WalkFlatEnvCfg(), T1WalkAgentCfg())
task_registry.register("t2_walk", T2Env, T2WalkFlatEnvCfg(), T2WalkAgentCfg())

# 足球任务与步态任务采用同样的显式注册方式。
from legged_lab.envs.booster.t2_dribble_env import T2DribbleEnv
from legged_lab.envs.booster.t2_dribble_cfg import T2DribbleEnvCfg, T2DribbleAgentCfg
from legged_lab.envs.booster.t2_pass_env import T2PassEnv
from legged_lab.envs.booster.t2_pass_cfg import T2PassEnvCfg, T2PassAgentCfg
from legged_lab.envs.booster.t2_shoot_env import T2ShootEnv
from legged_lab.envs.booster.t2_shoot_cfg import T2ShootEnvCfg, T2ShootAgentCfg
from legged_lab.envs.booster.t2_receive_env import T2ReceiveEnv
from legged_lab.envs.booster.t2_receive_cfg import T2ReceiveEnvCfg, T2ReceiveAgentCfg

task_registry.register("t2_soccer_dribble", T2DribbleEnv, T2DribbleEnvCfg(), T2DribbleAgentCfg())
task_registry.register("t2_soccer_pass", T2PassEnv, T2PassEnvCfg(), T2PassAgentCfg())
task_registry.register("t2_soccer_shoot", T2ShootEnv, T2ShootEnvCfg(), T2ShootAgentCfg())
task_registry.register("t2_soccer_receive", T2ReceiveEnv, T2ReceiveEnvCfg(), T2ReceiveAgentCfg())

# G1 rev 1.0 + Joga neck: 31 actions, independent per-skill configurations.
from legged_lab.envs.unitree.g1_dribble_env import G1DribbleEnv
from legged_lab.envs.unitree.g1_dribble_cfg import G1DribbleEnvCfg, G1DribbleAgentCfg
from legged_lab.envs.unitree.g1_pass_env import G1PassEnv
from legged_lab.envs.unitree.g1_pass_cfg import G1PassEnvCfg, G1PassAgentCfg
from legged_lab.envs.unitree.g1_shoot_env import G1ShootEnv
from legged_lab.envs.unitree.g1_shoot_cfg import G1ShootEnvCfg, G1ShootAgentCfg
from legged_lab.envs.unitree.g1_receive_env import G1ReceiveEnv
from legged_lab.envs.unitree.g1_receive_cfg import G1ReceiveEnvCfg, G1ReceiveAgentCfg

task_registry.register("g1_soccer_dribble", G1DribbleEnv, G1DribbleEnvCfg(), G1DribbleAgentCfg())
task_registry.register("g1_soccer_pass", G1PassEnv, G1PassEnvCfg(), G1PassAgentCfg())
task_registry.register("g1_soccer_shoot", G1ShootEnv, G1ShootEnvCfg(), G1ShootAgentCfg())
task_registry.register("g1_soccer_receive", G1ReceiveEnv, G1ReceiveEnvCfg(), G1ReceiveAgentCfg())
