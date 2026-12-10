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
        infos["joga_pam"] = self.env.pam.metadata if self.env.pam is not None else None
        super().save(path, infos)

    def load(self, path, load_optimizer=True):
        infos = super().load(path, load_optimizer)
        if infos and infos.get("joga_skill", self.env.cfg.skill) != self.env.cfg.skill:
            raise ValueError("Cross-skill initialization requires an explicit finetuning workflow.")
        if infos and "joga_training_steps" in infos:
            self.env.training_steps = int(infos["joga_training_steps"])
        else:
            self.env.set_training_iteration(self.current_learning_iteration)
        self.current_learning_iteration = self.env.iteration
        # Initial receiving launches and kick commands must use the restored stage.
        import torch

        ids = torch.arange(self.env.num_envs, device=self.env.device)
        self.env.reset(ids)
        self.env._update_observations(ids)
        return infos
