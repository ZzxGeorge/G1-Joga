"""PPO runner with persistent Joga curriculum time across checkpoint resumes."""

from .on_policy_runner import OnPolicyRunner


class SoccerOnPolicyRunner(OnPolicyRunner):
    def __init__(self, env, train_cfg, **kwargs):
        if train_cfg["num_steps_per_env"] != env.cfg.curriculum_steps_per_iteration:
            raise ValueError("PPO rollout length and Joga curriculum clock must agree.")
        super().__init__(env, train_cfg, **kwargs)

    def save(self, path, infos=None):
        infos = dict(infos or {})
        infos["joga_training_steps"] = self.env.training_steps
        infos["joga_skill"] = self.env.cfg.skill
        infos["joga_perception_mode"] = self.env.cfg.perception_mode
        infos["joga_robot"] = self.env.cfg.robot.model_name
        infos["joga_dribble_stage"] = getattr(self.env.cfg.curriculum, "stage", None)
        infos["joga_pam"] = self.env.pam.metadata if self.env.pam is not None else None
        super().save(path, infos)

    def load(self, path, load_optimizer=True):
        return self._load_soccer_checkpoint(path, load_optimizer, new_stage=False)

    def initialize_from(self, path):
        """Warm start a NEW stage: policy/critic/normalizers only; fresh optimizer and clock."""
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
        if not new_stage and saved_stage != stage:
            raise ValueError(
                f"Checkpoint stage={saved_stage}, selected stage={stage}. "
                "Select the matching --dribble_stage, or use --init_from for a new stage."
            )
        infos = super().load(path, load_optimizer)
        if new_stage:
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
