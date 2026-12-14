"""固定 CPU 张量核对采集路径，不启动仿真或优化器。"""

import ast
import math
import unittest
from abc import ABC, abstractmethod
from types import SimpleNamespace as NS
from unittest.mock import Mock

from test_joga_soccer import BASE, ROOT, class_values, load_file, stage_value, torch
from test_t2_dribble_stages import extract_class, make_config


def build_classes(core, motion, extract=extract_class):
    # 单位姿态的合成帧。用原始环境方法覆盖几何、事件、观测与日志计算。
    namespace = dict(
        VecEnv=type("VecEnv", (), {}),
        ABC=ABC,
        abstractmethod=abstractmethod,
        math=math,
        torch=torch,
        stage_value=stage_value,
        quat_apply=lambda q, x: x,
        quat_apply_inverse=lambda q, x: x,
        quat_from_euler_xyz=lambda x, y, z: torch.stack((torch.ones_like(x), x, y, z), -1),
        quat_mul=lambda q, identity: q,
        euler_xyz_from_quat=lambda q: q[:, 1:].unbind(-1),
    )
    namespace.update(vars(core))
    namespace.update(vars(motion))
    extract("legged_lab/envs/booster/soccer_base_env.py", "SoccerBaseEnv", namespace)
    return extract("legged_lab/envs/booster/t2_dribble_env.py", "T2DribbleEnv", namespace)


def fixture(cls, stage, n=4):
    env = cls.__new__(cls)
    cfg = make_config()
    cfg.apply_training_stage(stage)
    cfg.robot = NS(**class_values(BASE, "SoccerRobotCfg"))
    cfg.perception = NS(**class_values(BASE, "SoccerPerceptionCfg"))
    cfg.noise = NS(**class_values(BASE, "SoccerNoiseCfg"))
    cfg.domain_rand.ball_delay_max_steps = 19
    cfg.ball.radius_m, cfg.ball.ground_tolerance_m = 0.11, 0.04
    cfg.commands.loft_penalty = 0.0
    cfg.curriculum_steps_per_iteration = 24
    env.training_steps = 0
    env.cfg, env.device, env.step_dt = cfg, "cpu", 0.02
    env.num_envs, env.num_actions, env.num_actor_obs_per_step = n, 31, 107
    env.control_ids, env.foot_ids, env.neck_ids = list(range(31)), [1, 2], [0, 1]
    env.torso_id, env.pelvis_id = 0, 3
    env.ankle_pitch_ids, env.pose_penalty_ids = [4, 5], [6, 7]
    env.ball_foot_ids, env.ball_arm_ids, env.ball_leg_ids = [1, 2], [3], [4]
    env.termination_ids, env.waist_ids = [0, 1], []
    env._allocate_buffers()
    if hasattr(env, "_cache_index_tensors"):
        env._cache_index_tensors()
    env.extras = {}
    env.command[:, 0] = 0.6
    if stage == "walk":
        env.command_generator.command.copy_(env.command)
        env.contact = NS(data=NS(net_forces_w_history=env._zeros(4, 2, 3)))
        env._walk_contact_ids = [0, 1]
        env.max_episode_length = 1000
    env.episode_length_buf[:] = 1
    z = env._zeros
    gen = torch.Generator().manual_seed(77)

    def rand(*dims):
        return torch.randn(n, *dims, generator=gen)

    data = NS(
        root_pos_w=z(3),
        root_quat_w=z(4),
        root_lin_vel_w=rand(3),
        root_lin_vel_b=rand(3),
        root_ang_vel_b=rand(3),
        root_ang_vel_w=z(3),
        projected_gravity_b=rand(3),
        body_pos_w=rand(4, 3),
        body_quat_w=z(4, 4),
        body_ang_vel_w=rand(4, 3),
        body_link_lin_vel_w=rand(4, 3),
        body_com_pos_w=rand(4, 3),
        body_com_lin_vel_w=rand(4, 3),
        body_com_quat_w=z(4, 4),
        joint_pos=rand(31),
        default_joint_pos=z(31),
        joint_vel=rand(31),
        default_joint_vel=z(31),
        soft_joint_pos_limits=torch.stack((z(31) - 1, z(31) + 1), -1),
    )
    data.root_pos_w[:, 2] = 1
    data.root_quat_w[:, 0] = 1
    data.body_quat_w[:, :, 0] = 1
    data.body_com_quat_w[:, :, 0] = 1
    view = NS(get_masses=Mock(return_value=rand(4).abs() + 1), get_inertias=Mock(return_value=rand(4, 9)))
    env.robot = NS(data=data, root_physx_view=view)
    env.ball = NS(data=NS(root_pos_w=z(3), root_lin_vel_w=rand(3)))
    env.ball.data.root_pos_w[:, 0] = 0.5
    env.ball.data.root_pos_w[:, 2] = 0.11
    env.scene = NS(env_origins=z(3))
    env._ground_forces = Mock(return_value=rand(2, 3))
    env._camera_ball = lambda: (env.ball.data.root_pos_w, z().bool())
    env._observe_ball = lambda xyz, visible: (z(4), visible)
    env.self_sensors = [NS(data=NS(force_matrix_w_history=z(4, 1, 3, 3))) for _ in range(21)]
    env.self_sensors[0].data.force_matrix_w_history[0, 0, 0, 1, 0] = 10.01
    env.self_sensors[1].data.force_matrix_w_history[0, -1, 0, 1, 0] = 10
    env.ball_contact = NS(data=NS(force_matrix_w_history=z(4, 1, 21, 3)))
    env.ball_contact.data.force_matrix_w_history[0, 0, 0, 1, 0] = 6
    env.action[:] = rand(31)
    env.previous_action[:] = rand(31)
    env._mass_properties = env._read_mass_properties() if getattr(env, "_compute_momentum", False) else None
    return env


def walk_tracking(env):
    # 直接执行旧步态的三项跟踪和静止门控，不导入仿真依赖。
    names = ("track_lin_vel_x_exp", "track_lin_vel_y_exp", "track_ang_vel_z_exp", "still_when_move_command")
    terms = [getattr(env.cfg.reward, name) for name in names]
    path = ROOT / "legged_lab/mdp/rewards.py"
    namespace = dict(torch=torch, SceneEntityCfg=lambda name: None)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    body += [n for n in tree.body if isinstance(n, ast.FunctionDef) and "mdp." + n.name in {t.func for t in terms}]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), "exec"), namespace)
    return sum(namespace[t.func.split(".")[-1]](env, **t.params) * t.weight for t in terms)


@unittest.skipIf(torch is None, "PyTorch required")
class CollectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core = load_file("collection_core", "legged_lab/mdp/soccer.py")
        cls.motion = load_file("collection_motion", "legged_lab/mdp/t2_dribble.py")
        cls.env_class = build_classes(cls.core, cls.motion)

    def test_walk_rewards_and_logs_equal_full_geometry_with_same_inputs(self):
        lean, full = [fixture(self.env_class, "walk") for _ in range(2)]
        self.assertTrue(lean._locomotion_only)
        self.assertFalse(lean._compute_momentum)
        full._locomotion_only = False
        full._compute_momentum = True
        full.motion = self.motion.DribbleMotion(full._zeros, full.cfg.curriculum, full.step_dt)
        lean.ball_contact = None  # 若精简路径仍读取球传感器，此处会立刻失败。
        for tick in range(14):
            results = []
            for env in (lean, full):
                force = env._ground_forces.return_value
                force.fill_(2)
                if 1 <= tick < 8:
                    force[:, 0] = 0
                env.robot.data.body_pos_w[:, 1, 0] += 0.02
                env.robot.data.body_pos_w[:, 1, 2] = 0.12
                env.robot.data.root_pos_w[:, 0] += 0.01
                s = env._geometry(force)
                s["fallen"] = torch.tensor([False, tick == 13, False, False])
                env._update_events(s)
                self.assertEqual(s["self_collision_count"].tolist(), [1, 0, 0, 0])
                results.append((walk_tracking(env), self.core.action_rate(env), self.motion.walk_termination(env)))
                env.previous_ground.copy_(s["ground_contact"])
                env.swing_peak.masked_fill_(s["ground_contact"], 0)
            torch.testing.assert_close(*results, rtol=0, atol=0)
        torch.testing.assert_close(lean.motion.sums, full.motion.sums, rtol=0, atol=0)
        self.assertTrue(lean.motion.sums["steps"].sum() > 0)
        lean.robot.root_physx_view.get_masses.assert_not_called()
        lean._ground_forces.assert_not_called()
        lean.cfg.reward.first_valid_touch = NS(weight=1)
        self.assertFalse(lean._can_skip_ball_state())

    def test_privileged_data_matches_current_frame_across_partial_reset(self):
        for stage in ("walk", "chase", "carry", "turn", "full", "touch", "straight", "legacy_full"):
            env = fixture(self.env_class, stage)
            self.assertEqual(env._locomotion_only, stage == "walk")
            state = env._geometry()
            for ids in (torch.tensor([], dtype=torch.long), torch.tensor([1, 3])):
                env.robot.data.body_pos_w[ids, :, 2] += 0.3
                env.ball.data.root_pos_w[ids, 0] += 0.7
                env._ground_forces.return_value[ids] = 0
                expected = env._geometry()
                ball = (
                    env._zeros(6) if stage == "walk" else torch.cat((expected["ball_pos_b"], expected["ball_vel_b"]), 1)
                )
                privileged = torch.cat(
                    (
                        env.robot.data.root_lin_vel_b,
                        expected["foot_height"],
                        expected["ground_contact"].float(),
                        env.foot_air_time,
                        expected["ground_force"].flatten(1),
                        ball,
                    ),
                    1,
                )
                env._geometry = Mock(wraps=env._geometry)
                env._update_observations(ids, state)
                env._geometry.assert_not_called()
                self.assertEqual(env.actor_obs.shape, (4, 321))
                self.assertEqual(env.critic_obs.shape, (4, 342))
                torch.testing.assert_close(env.critic_obs[:, -21:], privileged, rtol=0, atol=0)
            self.assertEqual(env.robot.root_physx_view.get_masses.call_count, int(env._compute_momentum))
            self.assertEqual(env.robot.root_physx_view.get_inertias.call_count, int(env._compute_momentum))

    def test_cache_reuses_only_inertial_parameters(self):
        env = fixture(self.env_class, "carry")
        first = env._angular_momentum()
        env.robot.data.body_com_lin_vel_w[:, 1, :] += 1.5
        second = env._angular_momentum()
        self.assertFalse(torch.equal(first, second))
        env._mass_properties = None
        torch.testing.assert_close(second, env._angular_momentum(), rtol=0, atol=0)
