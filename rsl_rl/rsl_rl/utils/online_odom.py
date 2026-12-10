from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from isaaclab.utils.math import euler_xyz_from_quat


ODOM_JOINT_NAMES = (
    "Waist",
    "Left_Hip_Pitch",
    "Left_Hip_Roll",
    "Left_Hip_Yaw",
    "Left_Knee_Pitch",
    "Left_Ankle_Pitch",
    "Left_Ankle_Roll",
    "Right_Hip_Pitch",
    "Right_Hip_Roll",
    "Right_Hip_Yaw",
    "Right_Knee_Pitch",
    "Right_Ankle_Pitch",
    "Right_Ankle_Roll",
)
ODOM_JOINT_IDX = tuple(range(8, 21))
HISTORY_LEN = 50
ODOM_OBS_DIM = 45
EXTRA_DIM = 4
INPUT_DIM = HISTORY_LEN * (ODOM_OBS_DIM + EXTRA_DIM)


class OdomEstimator(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ELU(),
            nn.Linear(512, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OnlineOdomTrainer:
    def __init__(self, env, device: str | torch.device, cfg: dict, log_dir: str | None = None):
        self.env = env
        self.device = device
        self.start_iter = int(cfg.get("online_odom_start_iter", 20000))
        self.grad_steps = int(cfg.get("online_odom_grad_steps", 20))
        self.save_interval = int(cfg.get("online_odom_save_interval", 2000))
        self.min_valid_samples = int(cfg.get("online_odom_min_valid_samples", 32))
        self.lr = float(cfg.get("online_odom_lr", 3.0e-4))
        self.joint_idx = self._resolve_joint_idx(cfg)
        self.action_idx = self._resolve_action_idx(cfg)
        self.log_dir = os.path.join(log_dir, "odom_online") if log_dir is not None else None

        if self.start_iter < 0:
            raise ValueError(f"online_odom_start_iter must be >= 0, got {self.start_iter}.")
        if self.grad_steps <= 0:
            raise ValueError(f"online_odom_grad_steps must be > 0, got {self.grad_steps}.")
        if self.min_valid_samples <= 0:
            raise ValueError(f"online_odom_min_valid_samples must be > 0, got {self.min_valid_samples}.")
        if len(self.joint_idx) != 13:
            raise ValueError(f"online odom expects 13 joint indices, got {len(self.joint_idx)}.")
        if len(self.action_idx) != 13:
            raise ValueError(f"online odom expects 13 action indices, got {len(self.action_idx)}.")
        self._validate_joint_idx()
        self._validate_action_idx()

        if self.log_dir is not None:
            os.makedirs(self.log_dir, exist_ok=True)

        self.joint_idx_tensor = torch.tensor(self.joint_idx, dtype=torch.long, device=self.device)
        self.action_idx_tensor = torch.tensor(self.action_idx, dtype=torch.long, device=self.device)
        self.model = OdomEstimator(INPUT_DIM).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        self._history_ready = False
        self._has_started = False
        self._active = False
        self._step_inputs: list[torch.Tensor] = []
        self._step_targets: list[torch.Tensor] = []
        self.odom_obs_history: torch.Tensor | None = None
        self.yaw_history: torch.Tensor | None = None
        self.pos_history: torch.Tensor | None = None

    def begin_iteration(self, iteration: int) -> bool:
        self._active = iteration >= self.start_iter
        self._step_inputs.clear()
        self._step_targets.clear()
        if self._active:
            self._has_started = True
            self._ensure_history_ready()
        return self._active

    def process_env_step(self, dones: torch.Tensor) -> None:
        if not self._active:
            return

        self._ensure_history_ready()
        assert self.odom_obs_history is not None
        assert self.yaw_history is not None
        assert self.pos_history is not None

        dones = dones.to(self.device).reshape(-1).bool()
        model_input = self._build_model_input(self.odom_obs_history, self.yaw_history, self.pos_history)

        yaw_now, pos_now = self._get_yaw_and_pos()
        target = self._compute_target(pos_now, self.yaw_history, self.pos_history)
        valid_mask = ~dones
        if valid_mask.any():
            self._step_inputs.append(model_input[valid_mask].detach())
            self._step_targets.append(target[valid_mask].detach())

        odom_obs_now = self._build_odom_obs()

        self.odom_obs_history = torch.roll(self.odom_obs_history, shifts=-1, dims=1)
        self.yaw_history = torch.roll(self.yaw_history, shifts=-1, dims=1)
        self.pos_history = torch.roll(self.pos_history, shifts=-1, dims=1)

        self.odom_obs_history[:, -1, :] = odom_obs_now
        self.yaw_history[:, -1] = yaw_now
        self.pos_history[:, -1, :] = pos_now
        self._reset_history_for_done(dones, odom_obs_now, yaw_now, pos_now)

    def optimize(self, iteration: int) -> dict[str, float] | None:
        if not self._active:
            return None

        valid_samples = sum(step_input.shape[0] for step_input in self._step_inputs)
        if valid_samples < self.min_valid_samples:
            return {"valid_samples": float(valid_samples), "skipped": 1.0}

        train_x = torch.cat(self._step_inputs, dim=0)
        train_y = torch.cat(self._step_targets, dim=0)

        losses = []
        self.model.train()
        for _ in range(self.grad_steps):
            pred = self.model(train_x)
            loss = F.mse_loss(pred, train_y)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())

        mean_loss = float(sum(losses) / len(losses))
        if self.save_interval > 0 and iteration % self.save_interval == 0:
            self.save(iteration)
        return {"loss": mean_loss, "valid_samples": float(train_x.shape[0]), "skipped": 0.0}

    def save(self, iteration: int | None = None, final: bool = False) -> None:
        if self.log_dir is None or not self._has_started:
            return

        os.makedirs(self.log_dir, exist_ok=True)
        if final:
            ckpt_path = os.path.join(self.log_dir, "odom_model_final.pth")
        else:
            if iteration is None:
                raise ValueError("iteration must be provided when saving a non-final online odom checkpoint.")
            ckpt_path = os.path.join(self.log_dir, f"odom_model_{iteration}.pth")

        torch.save(self.state_dict(iteration=iteration), ckpt_path)

    def state_dict(self, iteration: int | None = None) -> dict:
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "iter": iteration,
            "input_dim": INPUT_DIM,
            "history_len": HISTORY_LEN,
            "odom_obs_dim": ODOM_OBS_DIM,
            "joint_idx": list(self.joint_idx),
            "action_idx": list(self.action_idx),
            "start_iter": self.start_iter,
            "grad_steps": self.grad_steps,
            "save_interval": self.save_interval,
            "min_valid_samples": self.min_valid_samples,
            "lr": self.lr,
        }

    def load_state_dict(self, state_dict: dict, load_optimizer: bool = True) -> None:
        self.model.load_state_dict(state_dict["model_state_dict"])
        if load_optimizer and "optimizer_state_dict" in state_dict:
            self.optimizer.load_state_dict(state_dict["optimizer_state_dict"])
        self._history_ready = False
        self._has_started = True
        self._active = False
        self._step_inputs.clear()
        self._step_targets.clear()

    @property
    def has_started(self) -> bool:
        return self._has_started

    def _resolve_joint_idx(self, cfg: dict) -> tuple[int, ...]:
        if "online_odom_joint_idx" in cfg:
            return tuple(int(idx) for idx in cfg["online_odom_joint_idx"])

        joint_names_to_resolve = tuple(cfg.get("online_odom_joint_names", ODOM_JOINT_NAMES))
        joint_names = getattr(self.env.robot.data, "joint_names", None)
        if joint_names is None:
            return ODOM_JOINT_IDX

        name_to_idx = {name: idx for idx, name in enumerate(joint_names)}
        missing_names = [name for name in joint_names_to_resolve if name not in name_to_idx]
        if missing_names:
            raise ValueError(
                "online odom could not resolve joint names: "
                f"{missing_names}. Set online_odom_joint_names or online_odom_joint_idx explicitly for this robot."
            )
        return tuple(name_to_idx[name] for name in joint_names_to_resolve)

    def _resolve_action_idx(self, cfg: dict) -> tuple[int, ...]:
        if "online_odom_action_idx" in cfg:
            return tuple(int(idx) for idx in cfg["online_odom_action_idx"])

        control_joint_ids = getattr(self.env, "control_joint_ids", None)
        if control_joint_ids is None:
            return self.joint_idx

        joint_to_action_idx = {int(joint_idx): action_idx for action_idx, joint_idx in enumerate(control_joint_ids)}
        missing_idx = [idx for idx in self.joint_idx if idx not in joint_to_action_idx]
        if missing_idx:
            raise ValueError(
                "online odom could not map robot joint indices to action indices: "
                f"{missing_idx}. Set online_odom_action_idx explicitly for this robot."
            )
        return tuple(joint_to_action_idx[idx] for idx in self.joint_idx)

    def _validate_joint_idx(self) -> None:
        num_joints = int(self.env.robot.data.default_joint_pos.shape[1])
        invalid_idx = [idx for idx in self.joint_idx if idx < 0 or idx >= num_joints]
        if invalid_idx:
            raise ValueError(
                "online odom joint indices are out of range: "
                f"{invalid_idx}. Robot has {num_joints} joints, valid range is [0, {num_joints - 1}]."
            )

    def _validate_action_idx(self) -> None:
        num_actions = int(self.env.action.shape[1])
        invalid_idx = [idx for idx in self.action_idx if idx < 0 or idx >= num_actions]
        if invalid_idx:
            raise ValueError(
                "online odom action indices are out of range: "
                f"{invalid_idx}. Env has {num_actions} actions, valid range is [0, {num_actions - 1}]."
            )

    def _ensure_history_ready(self) -> None:
        if (
            self._history_ready
            and self.odom_obs_history is not None
            and self.odom_obs_history.shape[0] == self.env.num_envs
        ):
            return

        odom_obs_now = self._build_odom_obs()
        yaw_now, pos_now = self._get_yaw_and_pos()
        if odom_obs_now.shape[-1] != ODOM_OBS_DIM:
            raise ValueError(f"single-frame odom obs must be {ODOM_OBS_DIM}, got {odom_obs_now.shape[-1]}")

        self.odom_obs_history = odom_obs_now.unsqueeze(1).repeat(1, HISTORY_LEN, 1).clone()
        self.yaw_history = yaw_now.unsqueeze(1).repeat(1, HISTORY_LEN).clone()
        self.pos_history = pos_now.unsqueeze(1).repeat(1, HISTORY_LEN, 1).clone()
        check_input = self._build_model_input(self.odom_obs_history, self.yaw_history, self.pos_history)
        if check_input.shape[-1] != INPUT_DIM:
            raise ValueError(f"flatten input dim must be {INPUT_DIM}, got {check_input.shape[-1]}")
        self._history_ready = True

    def _build_odom_obs(self) -> torch.Tensor:
        if not hasattr(self.env, "robot") or not hasattr(self.env, "action"):
            raise AttributeError("Online odom training requires env.robot and env.action.")

        robot = self.env.robot
        ang_vel = robot.data.root_ang_vel_b
        proj_gravity = robot.data.projected_gravity_b
        joint_pos_all = robot.data.joint_pos - robot.data.default_joint_pos
        joint_vel_all = robot.data.joint_vel - robot.data.default_joint_vel
        action_all = self.env.action

        joint_pos = joint_pos_all.index_select(dim=1, index=self.joint_idx_tensor)
        joint_vel = joint_vel_all.index_select(dim=1, index=self.joint_idx_tensor)
        action = action_all.index_select(dim=1, index=self.action_idx_tensor)
        return torch.cat([ang_vel, proj_gravity, joint_pos, joint_vel, action], dim=-1)

    def _get_yaw_and_pos(self) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, yaw_now = euler_xyz_from_quat(self.env.robot.data.root_quat_w)
        pos_now = self.env.robot.data.root_pos_w[:, 0:2]
        return yaw_now, pos_now

    @staticmethod
    def _build_model_input(
        odom_obs_history: torch.Tensor, yaw_history: torch.Tensor, pos_history: torch.Tensor
    ) -> torch.Tensor:
        yaw0 = yaw_history[:, 0:1]
        pos0 = pos_history[:, 0:1, :]
        delta_pos = pos_history - pos0

        cos_yaw0 = torch.cos(yaw0)
        sin_yaw0 = torch.sin(yaw0)
        dx_local = cos_yaw0 * delta_pos[..., 0] + sin_yaw0 * delta_pos[..., 1]
        dy_local = -sin_yaw0 * delta_pos[..., 0] + cos_yaw0 * delta_pos[..., 1]
        yaw_delta = yaw_history - yaw0

        extra = torch.stack([dx_local, dy_local, torch.cos(yaw_delta), torch.sin(yaw_delta)], dim=-1)
        full = torch.cat([odom_obs_history, extra], dim=-1)
        return full.reshape(full.shape[0], -1)

    @staticmethod
    def _compute_target(curr_pos: torch.Tensor, yaw_history: torch.Tensor, pos_history: torch.Tensor) -> torch.Tensor:
        yaw0 = yaw_history[:, 0]
        ref_pos = pos_history[:, -1, :]
        delta = curr_pos - ref_pos

        target_x = torch.cos(yaw0) * delta[:, 0] + torch.sin(yaw0) * delta[:, 1]
        target_y = -torch.sin(yaw0) * delta[:, 0] + torch.cos(yaw0) * delta[:, 1]
        return torch.stack([target_x, target_y], dim=-1)

    def _reset_history_for_done(
        self,
        done_mask: torch.Tensor,
        odom_obs_now: torch.Tensor,
        yaw_now: torch.Tensor,
        pos_now: torch.Tensor,
    ) -> None:
        if not done_mask.any():
            return

        assert self.odom_obs_history is not None
        assert self.yaw_history is not None
        assert self.pos_history is not None
        self.odom_obs_history[done_mask] = odom_obs_now[done_mask].unsqueeze(1)
        self.yaw_history[done_mask] = yaw_now[done_mask].unsqueeze(1)
        self.pos_history[done_mask] = pos_now[done_mask].unsqueeze(1)
