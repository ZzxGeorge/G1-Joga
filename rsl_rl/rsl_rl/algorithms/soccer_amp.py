"""T2 足球训练的单走跑判别器。只改变传给 PPO 的奖励，不改变策略输入。"""

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist

from rsl_rl.modules import WassersteinDiscriminator


def locomotion_mask(distance, cfg):
    """机器人根部与球的水平距离，近球保留少量约束，远球保持完整约束。"""
    u = ((distance - cfg.near_m) / (cfg.far_m - cfg.near_m)).clamp(0, 1)
    return cfg.near_weight + (1 - cfg.near_weight) * u.square() * (3 - 2 * u)


class LocomotionExperts:
    """只读走跑 TXT。先在每条轨迹内部拼帧，再筛选，避免跨文件或跨缺失片段。"""

    def __init__(self, cfg, walk, dt, device):
        root = Path(cfg.motion_dir).expanduser()
        patterns = cfg.walk_patterns if walk else cfg.soccer_patterns
        low, high = cfg.walk_speed_range if walk else cfg.soccer_speed_range
        paths = sorted({p for pattern in patterns for p in root.glob(pattern) if p.is_file()}, key=lambda p: p.name)
        if not paths:
            raise FileNotFoundError(
                f"No T2 locomotion TXT in {root.resolve()}. Set --amp_motion_dir, not motphys_t2 CSV."
            )
        moving, idle = [], []
        digest = hashlib.sha256()
        for path in paths:
            raw = path.read_bytes()
            digest.update(path.name.encode())
            digest.update(raw)
            clip = json.loads(raw)
            if not math.isclose(float(clip["FrameDuration"]), dt, abs_tol=1e-6):
                raise ValueError(f"{path}: FrameDuration must match {dt}s.")
            frames = torch.tensor(clip["Frames"], dtype=torch.float32, device="cpu")
            if frames.ndim != 2 or frames.shape[1] != 83 or len(frames) < 2 or not torch.isfinite(frames).all():
                raise ValueError(f"{path}: expected at least two finite 83-column T2 frames.")
            # 第 0..6 列为根位姿，71..82 为末端速度，均不进判别器。
            pairs = torch.cat((frames[:-1, 7:71], frames[1:, 7:71]), dim=-1)
            speed = frames[:, 42:44].norm(dim=-1)
            if path.name.startswith("stand"):
                keep = speed < low
                pool = idle
            else:
                # 原地转向允许低线速度，但不纳入长时间静止或准备帧。
                keep = ((speed >= low) | (frames[:, 47].abs() > 0.25)) & (speed <= high)
                pool = moving
            pairs = pairs[keep[:-1] & keep[1:]]
            if len(pairs):
                pool.append(pairs)
        if not moving:
            raise ValueError(f"No valid moving T2 frame pairs in {root.resolve()}. Check speed ranges and TXT files.")
        self.fingerprint = digest.hexdigest()
        self.moving = torch.cat(moving).to(device)
        self.idle = torch.cat(idle).to(device) if idle else None
        self.idle_fraction = cfg.idle_fraction if idle else 0.0
        print(f"[AMP] {len(paths)} TXT, {len(self.moving)} moving pairs, {sum(map(len, idle))} standing pairs.")

    def sample(self, size):
        def draw(pool, n):
            return pool[torch.randint(len(pool), (n,), device=pool.device)]

        n_idle = round(size * self.idle_fraction)
        data = draw(self.moving, size - n_idle)
        if n_idle:
            data = torch.cat((data, draw(self.idle, n_idle)))
        return data


class SoccerAMP:
    """固定两帧特征。整轮采集使用同一个判别器，再用本轮合格负样本更新。"""

    def __init__(self, cfg, stage, dt, num_envs, steps, device, distributed=False):
        if not (0 <= cfg.near_m < cfg.far_m and 0 <= cfg.near_weight < cfg.negative_threshold < 1):
            raise ValueError("Invalid AMP distance mask or negative threshold.")
        if cfg.mode not in ("masked", "fixed") or cfg.contact_exclusion_s < 0 or cfg.style_per_s <= 0:
            raise ValueError("Invalid locomotion AMP mode, cooldown or reward scale.")
        if min(cfg.min_samples, cfg.updates_per_rollout, cfg.batch_size) < 1 or not 0 <= cfg.idle_fraction < 1:
            raise ValueError("Invalid AMP batch settings.")
        self.cfg, self.dt, self.device = cfg, dt, device
        self.walk = stage == "walk"
        self.distributed = distributed
        self.experts = LocomotionExperts(cfg, self.walk, dt, device)
        self.discriminator = WassersteinDiscriminator(128, 1.0, cfg.hidden_dims, device)
        if distributed:
            for param in self.discriminator.parameters():
                dist.broadcast(param.data, src=0)
        self.optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=cfg.learning_rate)
        # 两帧共享专家统计，防止单一关节微小的噪声放大；策略观测归一化完全独立。
        frames = self.experts.moving.view(-1, 64)
        floor = frames.new_tensor([0.05] * 23 + [0.03] * 12 + [0.1] * 6 + [0.4] * 23)
        self.mean = frames.mean(0).repeat(2)
        self.scale = frames.std(0, unbiased=False).maximum(floor).repeat(2)
        self.previous = torch.zeros(num_envs, 64, device=device)
        self.ready = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.previous_far = torch.zeros_like(self.ready)
        self.cooldown = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.exclude_steps = math.ceil(cfg.contact_exclusion_s / dt)
        self.pairs = torch.empty(steps, num_envs, 128, device=device)
        self.valid = torch.empty(steps, num_envs, dtype=torch.bool, device=device)
        self.index = 0
        self.stats = []
        self.updates = 0

    def normalize(self, pair):
        return ((pair - self.mean) / self.scale).clamp(-5, 5)

    @torch.no_grad()
    def reward(self, task, dones, packet):
        frame, distance, touch = packet
        if self.walk:
            gate = torch.ones_like(task)
            touch = torch.zeros_like(self.ready)
        else:
            gate = locomotion_mask(distance, self.cfg)
            gate = torch.where(touch, self.cfg.near_weight, gate)
        weight = torch.ones_like(task) if self.cfg.mode == "fixed" else gate
        # 首帧没有同回合的前驱，跳过计分。自动 reset 前的最后一帧仍可计算风格。
        pair = self.pairs[self.index]
        pair.copy_(self.normalize(torch.cat((self.previous, frame), dim=-1)))
        score = (1 + (0.4 * self.discriminator(pair).squeeze(-1)).tanh()) * 0.5
        # 从零训练且合格样本不足时，不能让随机判别器持续给策略打分。
        penalty = (
            -self.cfg.style_per_s * self.dt * weight * (1 - score) * self.ready
            if self.updates
            else torch.zeros_like(task)
        )
        # 对照组只改变策略奖励的 mask，两组判别器都避免用实际触球和近球片段当负样本。
        far = gate > self.cfg.negative_threshold
        done = dones.bool()
        eligible = self.ready & self.previous_far & far & ~touch & (self.cooldown == 0) & ~done
        self.valid[self.index].copy_(eligible)
        self.index += 1
        near = ~far & self.ready
        far_valid = far & self.ready
        self.stats.append(
            torch.stack(
                (
                    task.sum(),
                    penalty.sum(),
                    weight.sum(),
                    self.ready.sum(),
                    (score * self.ready).sum(),
                    far_valid.sum(),
                    (score * far_valid).sum(),
                    near.sum(),
                    (score * near).sum(),
                )
            )
        )
        self.previous.copy_(frame)
        self.previous.masked_fill_(done[:, None], 0)
        self.ready.copy_(~done)
        self.previous_far.copy_(far & ~done)
        self.cooldown.copy_(torch.where(touch, self.exclude_steps, (self.cooldown - 1).clamp_min(0)))
        self.cooldown.masked_fill_(done, 0)
        return task + penalty

    def update(self):
        """每轮结束在 inference_mode 外更新，可用追球样本不足时冻结本轮。"""
        valid = self.valid[: self.index]
        indices = valid.flatten().nonzero().flatten()
        count = len(indices)
        if self.distributed:
            minimum = indices.new_tensor(count)
            dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
            count = minimum.item()
        task, style, weight, ready, score, far, far_score, near, near_score = torch.stack(self.stats).sum(0)
        n = valid.numel()
        metrics = {
            "AMP/task_reward": task / n,
            "AMP/style_reward": style / n,
            "AMP/mask_mean": weight / n,
            "AMP/valid_sample_rate": len(indices) / n,
            "AMP/update_skipped": float(count < self.cfg.min_samples),
        }
        for key, total, size in (
            ("style_score", score, ready),
            ("far_ball_style_score", far_score, far),
            ("near_ball_style_score", near_score, near),
        ):
            if size.item() and (key == "style_score" or not self.walk):
                metrics[f"AMP/{key}"] = total / size
        self.stats.clear()
        self.index = 0
        if count < self.cfg.min_samples:
            return metrics

        results = []
        batch = min(self.cfg.batch_size, count)
        for _ in range(self.cfg.updates_per_rollout):
            ids = indices[torch.randint(len(indices), (batch,), device=self.device)]
            policy = self.pairs.view(-1, 128)[ids]
            expert = self.normalize(self.experts.sample(batch))
            # 沿用仓库 AMPPPO 的有界判别器目标和插值梯度惩罚，优化器独立于 PPO。
            positive = (0.4 * self.discriminator(expert)).tanh().mean()
            negative = (0.4 * self.discriminator(policy)).tanh().mean()
            gp = self.discriminator.compute_grad_pen(expert, policy, lambda_=self.cfg.grad_penalty)
            loss = negative - positive + gp
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.distributed:
                for param in self.discriminator.parameters():
                    dist.all_reduce(param.grad)
                    param.grad.div_(dist.get_world_size())
            self.optimizer.step()
            self.updates += 1
            results.append(torch.stack((loss, gp, (positive + 1) / 2, (negative + 1) / 2)).detach())
        names = ("discriminator_loss", "gradient_penalty", "expert_score", "policy_score")
        metrics.update(zip((f"AMP/{name}" for name in names), torch.stack(results).mean(0)))
        return metrics

    def state_dict(self):
        return {
            "version": 1,
            "mode": self.cfg.mode,
            "updates": self.updates,
            "expert_hash": self.experts.fingerprint,
            "discriminator": self.discriminator.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "mean": self.mean,
            "scale": self.scale,
        }

    def load_state_dict(self, state, resume):
        if state.get("version") != 1 or (resume and state["expert_hash"] != self.experts.fingerprint):
            raise ValueError("AMP checkpoint version or expert files changed. Use the original TXT set for resume.")
        self.discriminator.load_state_dict(state["discriminator"])
        self.updates = state["updates"]
        self.previous.zero_()
        self.mean.copy_(state["mean"])
        self.scale.copy_(state["scale"])
        if resume:
            self.optimizer.load_state_dict(state["optimizer"])
        self.ready.zero_()
        self.previous_far.zero_()
        self.cooldown.zero_()
        self.stats.clear()
        self.index = 0
