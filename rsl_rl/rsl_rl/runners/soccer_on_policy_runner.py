"""PPO runner with persistent Joga curriculum time across checkpoint resumes."""

from .on_policy_runner import OnPolicyRunner


class SoccerOnPolicyRunner(OnPolicyRunner):
    locomotion_amp = None

    def __init__(self, env, train_cfg, **kwargs):
        if train_cfg["num_steps_per_env"] != env.cfg.curriculum_steps_per_iteration:
            raise ValueError("PPO rollout length and Joga curriculum clock must agree.")
        super().__init__(env, train_cfg, **kwargs)
        self.normalize_initial_observations = self.empirical_normalization and hasattr(env, "normalization_floor")
        if self.normalize_initial_observations:
            for normalizer in (self.obs_normalizer, self.privileged_obs_normalizer):
                # A stage may last much longer than 1e8 samples. Continue accumulating
                # moments as the command range expands within the stage.
                normalizer.until = None
                normalizer.std_floor = env.normalization_floor(normalizer._std)
            if getattr(env.cfg.curriculum, "stage", None) == "walk":
                env.walk_obs_normalizer = self.obs_normalizer
        cfg = getattr(env.cfg, "locomotion_amp", None)
        if cfg is not None and cfg.mode != "off":
            from rsl_rl.algorithms.soccer_amp import SoccerAMP

            if env.num_envs * self.num_steps_per_env < cfg.min_samples:
                print("[AMP] Warning: rollout smaller than min_samples. Discriminator updates will always be skipped.")
            self.locomotion_amp = SoccerAMP(
                cfg,
                env.cfg.curriculum.stage,
                env.step_dt,
                env.num_envs,
                self.num_steps_per_env,
                self.device,
                self.is_distributed,
            )
            env.enable_locomotion_amp(cfg)
            if self.locomotion_amp.walk and hasattr(env, "attach_walk_experts"):
                env.attach_walk_experts(self.locomotion_amp.experts)

    def _adapt_stage_statistics(self):
        if not getattr(self, "normalize_initial_observations", False):
            return
        # Keep the fitted moments, but limit their weight in the NEW stage.
        # The first training observation updates the effective std with the new floors.
        cap = self.env.cfg.curriculum.normalization_prior_samples
        for normalizer in (self.obs_normalizer, self.privileged_obs_normalizer):
            normalizer.count.clamp_(max=cap)

    def log(self, locs, width=80, pad=35):
        super().log(locs, width, pad)
        if self.locomotion_amp is not None:
            for name, value in self.amp_metrics.items():
                self.writer.add_scalar(name, float(value), locs["it"])
        if not self.normalize_initial_observations:
            return
        std = self.alg.policy.action_std.detach()
        names = self.env.cfg.robot.control_joint_names
        for group, parts in {
            "leg": ("hip", "knee"),
            "ankle": ("ankle",),
            "arm": ("shoulder", "elbow", "wrist"),
            "waist": ("waist",),
        }.items():
            ids = [i for i, name in enumerate(names) if any(part in name for part in parts)]
            self.writer.add_scalar(f"Policy/{group}_noise_std", std[..., ids].mean().item(), locs["it"])
        self.writer.add_scalar("Policy/normalization_samples", self.obs_normalizer.count.item(), locs["it"])

    def save(self, path, infos=None):
        infos = dict(infos or {})
        infos["joga_training_steps"] = self.env.training_steps
        infos["joga_skill"] = self.env.cfg.skill
        infos["joga_perception_mode"] = self.env.cfg.perception_mode
        infos["joga_robot"] = self.env.cfg.robot.model_name
        infos["joga_dribble_stage"] = getattr(self.env.cfg.curriculum, "stage", None)
        if infos["joga_dribble_stage"] is not None:
            infos["joga_dribble_version"] = 2
        if infos["joga_dribble_stage"] == "walk":
            infos["joga_walk_version"] = 2
        infos["joga_pam"] = self.env.pam.metadata if self.env.pam is not None else None
        if self.locomotion_amp is not None:
            infos["joga_locomotion_amp"] = self.locomotion_amp.state_dict()
        super().save(path, infos)

    def load(self, path, load_optimizer=True):
        return self._load_soccer_checkpoint(path, load_optimizer, new_stage=False)

    def initialize_from(self, path):
        """Transfer policy, normalizers and compatible AMP weights with fresh optimizers and clock."""
        return self._load_soccer_checkpoint(path, load_optimizer=False, new_stage=True)

    def _load_soccer_checkpoint(self, path, load_optimizer, new_stage):
        import torch

        # Check identity BEFORE replacing the policy/optimizer state.
        saved = torch.load(path, map_location="cpu", weights_only=False)
        metadata = saved.get("infos") or {}
        del saved
        if metadata.get("joga_skill", self.env.cfg.skill) != self.env.cfg.skill:
            raise ValueError("Cross-skill initialization requires an explicit finetuning workflow.")
        robot = self.env.cfg.robot.model_name
        if metadata.get("joga_robot", robot) != robot:
            raise ValueError("Soccer checkpoints cannot be transferred between robot models.")
        stage = getattr(self.env.cfg.curriculum, "stage", None)
        # Legacy T2 dribble checkpoints predate the staged workflow and used the full task.
        saved_stage = metadata.get("joga_dribble_stage") or ("full" if stage is not None else None)
        if load_optimizer and stage == saved_stage == "walk" and metadata.get("joga_walk_version") != 2:
            raise ValueError("Old walk objective: use --init_from or start a fresh walk run.")
        if saved_stage == "full" and metadata.get("joga_dribble_version", 1) == 1:
            # Original full has identical play inputs, but a different training objective.
            if load_optimizer or stage == "legacy_full":
                saved_stage = "legacy_full"
        if not new_stage and saved_stage != stage:
            raise ValueError(
                f"Checkpoint stage={saved_stage}, selected stage={stage}. "
                "Select the matching --dribble_stage, or use --init_from for a new stage."
            )
        amp_state = metadata.get("joga_locomotion_amp")
        saved_mode = amp_state["mode"] if amp_state is not None else "off"
        mode = self.locomotion_amp.cfg.mode if self.locomotion_amp is not None else "off"
        if load_optimizer and saved_mode != mode:
            raise ValueError(
                f"Checkpoint AMP={saved_mode}, selected AMP={mode}. Match --dribble_amp or use --init_from."
            )
        if self.locomotion_amp is not None and amp_state is not None:
            self.locomotion_amp.load_state_dict(amp_state, resume=load_optimizer)
        elif new_stage and saved_mode != mode:
            print(f"[AMP] Stage transfer {saved_mode} -> {mode}: no discriminator state transferred.")
        infos = super().load(path, load_optimizer)
        if new_stage:
            self._adapt_stage_statistics()
            self.env.set_training_iteration(0)
            self.current_learning_iteration = 0
        elif infos and "joga_training_steps" in infos:
            self.env.training_steps = int(infos["joga_training_steps"])
        else:
            self.env.set_training_iteration(self.current_learning_iteration)
        self.current_learning_iteration = self.env.iteration
        # Initial receiving launches and kick commands must use the restored stage.
        ids = torch.arange(self.env.num_envs, device=self.env.device)
        self.env.reset(ids)
        self.env._update_observations(ids)
        return infos
