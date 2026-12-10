from __future__ import annotations
from dataclasses import MISSING

import torch
from collections.abc import Sequence

from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg, ImplicitActuator, ImplicitActuatorCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions

RPM2RADPS = 2 * torch.pi / 60

class DelayedImplicitActuator(ImplicitActuator):
    """Ideal PD actuator with delayed command application.

    This class extends the :class:`IdealPDActuator` class by adding a delay to the actuator commands. The delay
    is implemented using a circular buffer that stores the actuator commands for a certain number of physics steps.
    The most recent actuation value is pushed to the buffer at every physics step, but the final actuation value
    applied to the simulation is lagged by a certain number of physics steps.

    The amount of time lag is configurable and can be set to a random value between the minimum and maximum time
    lag bounds at every reset. The minimum and maximum time lag values are set in the configuration instance passed
    to the class.
    """

    cfg: DelayedImplicitActuatorCfg
    """The configuration for the actuator model."""

    def __init__(self, cfg: DelayedImplicitActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # instantiate the delay buffers
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        # all of the envs
        self._ALL_INDICES = torch.arange(self._num_envs, dtype=torch.long, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        # number of environments (since env_ids can be a slice)
        if env_ids is None or env_ids == slice(None):
            num_envs = self._num_envs
        else:
            num_envs = len(env_ids)
        # set a new random delay for environments in env_ids
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self._device,
        )
        # set delays
        self.positions_delay_buffer.set_time_lag(time_lags, env_ids)
        self.velocities_delay_buffer.set_time_lag(time_lags, env_ids)
        self.efforts_delay_buffer.set_time_lag(time_lags, env_ids)
        # reset buffers
        self.positions_delay_buffer.reset(env_ids)
        self.velocities_delay_buffer.reset(env_ids)
        self.efforts_delay_buffer.reset(env_ids)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # apply delay based on the delay the model for all the setpoints
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        # compte actuator model
        return super().compute(control_action, joint_pos, joint_vel)


@configclass
class DelayedImplicitActuatorCfg(ImplicitActuatorCfg):
    """Configuration for a delayed PD actuator."""

    class_type: type = DelayedImplicitActuator

    min_delay: int = 0
    """Minimum number of physics time-steps with which the actuator command may be delayed. Defaults to 0."""

    max_delay: int = 0
    """Maximum number of physics time-steps with which the actuator command may be delayed. Defaults to 0."""


class BoosterDelayedPDActuator(DelayedPDActuator):
    """Delayed PD actuator with speed-dependent torque clipping.

    This implements a piecewise-linear torque-speed curve (T-N curve) similar to
    :class:`DelayedImplicitActuator`, but for a PD actuator with delayed commands.
    """

    cfg: BoosterDelayedPDActuatorCfg

    def __init__(self, cfg: "BoosterDelayedPDActuatorCfg", *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # Knee speed for the torque-speed curve. Defaults to velocity_limit (i.e. no reduction).
        self.knee_point_velocity = self._parse_joint_parameter(cfg.knee_point_velocity, self.velocity_limit)
        self.knee_point_velocity = torch.clamp(self.knee_point_velocity, min=0.0)
        self.knee_point_velocity = torch.minimum(self.knee_point_velocity, self.velocity_limit)
        # buffer used for speed-based clipping
        self._joint_vel = torch.zeros_like(self.computed_effort)
        v_knee = self.knee_point_velocity
        v_max = self.velocity_limit
        self._denom = (v_max - v_knee).clamp(min=1e-6)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # Cache measured joint velocity for speed-based torque clipping.
        self._joint_vel[:] = joint_vel
        # Apply delay using the base implementation.
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        # Piecewise-linear T-N curve using existing limits:
        # - effort_limit: max torque for |v| <= knee_point_velocity
        # - velocity_limit: torque goes to 0 at |v| == velocity_limit
        joint_vel_abs = self._joint_vel.abs()
        v_max = self.velocity_limit
        tau_max = self.effort_limit

        # If velocity limit is not finite or non-positive, fall back to box limit (or zero).
        non_positive_vmax = v_max <= 0.0
        non_finite_vmax = ~torch.isfinite(v_max)

        # Avoid division-by-zero when v_max == v_knee for some joints.
        tau_linear = tau_max * (v_max - joint_vel_abs) / self._denom
        max_effort = tau_linear.clamp(min=0.0).clamp(max=tau_max)

        max_effort = torch.where(non_finite_vmax, tau_max, max_effort)
        max_effort = torch.where(non_positive_vmax, torch.zeros_like(max_effort), max_effort)

        return torch.clip(effort, min=-max_effort, max=max_effort)


@configclass
class BoosterJointCfg:
    """Configuration for booster joint models."""

    joint_model_name: str = MISSING

    effort_limit: float = MISSING
    velocity_limit: float = MISSING
    knee_point_velocity: float = MISSING
    armature: float = MISSING

    stiffness: float = None
    damping: float = None

    natural_freq: float = 10
    '''
    Natural frequency (Hz) for computing default stiffness and damping.
    Aligned with booster_train (10Hz / damping_ratio=1.0) to match the PD characteristics
    used in the working sim-to-real policy. Lowering this trades real-machine stability
    for slower control bandwidth.
    '''
    damping_ratio: float = 1.0
    '''
    Damping ratio for computing default damping.
    Aligned with booster_train (critical damping). Previously 2.0 (over-damped) which
    pushed the joint cutoff frequency below standing inverted-pendulum frequency and
    contributed to fore-aft oscillation on hardware.
    '''

    def __post_init__(self):
        if self.stiffness is None:
            self.stiffness = self.armature * (2 * 3.1415926535 * self.natural_freq)**2
        if self.damping is None:
            self.damping = 2 * self.damping_ratio * self.armature * (2 * 3.1415926535 * self.natural_freq)

        print(f"{self.joint_model_name=}, {self.stiffness=}, {self.damping=}")


@configclass
class BoosterDelayedActuatorCfg(DelayedPDActuatorCfg):
    """Configuration for :class:`BoosterDelayedPDActuator`."""

    class_type: type = MISSING

    knee_point_velocity: dict[str, float] | float | None = None
    """Knee speed for the torque-speed curve.

    If None, defaults to :attr:`velocity_limit` (no speed-dependent reduction).
    """

    stiffness: dict[str, float] | float | None = None
    damping: dict[str, float] | float | None = None

    booster_joint_cfgs: dict[str, BoosterJointCfg] | BoosterJointCfg | None = None

    def __post_init__(self):
        if self.booster_joint_cfgs is not None:
            if isinstance(self.booster_joint_cfgs, BoosterJointCfg):
                self.effort_limit = self.booster_joint_cfgs.effort_limit
                self.effort_limit_sim = self.booster_joint_cfgs.effort_limit
                self.velocity_limit = self.booster_joint_cfgs.velocity_limit
                self.velocity_limit_sim = self.booster_joint_cfgs.velocity_limit * 5.0
                self.knee_point_velocity = self.booster_joint_cfgs.knee_point_velocity
                self.armature = self.booster_joint_cfgs.armature
                if self.stiffness is None:
                    self.stiffness = self.booster_joint_cfgs.stiffness
                if self.damping is None:
                    self.damping = self.booster_joint_cfgs.damping

            elif isinstance(self.booster_joint_cfgs, dict):
                effort_limits = {
                    joint_name: joint_cfg.effort_limit for joint_name, joint_cfg in self.booster_joint_cfgs.items()
                }
                velocity_limits = {
                    joint_name: joint_cfg.velocity_limit for joint_name, joint_cfg in self.booster_joint_cfgs.items()
                }
                velocity_limits_sim = {
                    joint_name: joint_cfg.velocity_limit * 5.0
                    for joint_name, joint_cfg in self.booster_joint_cfgs.items()
                }
                self.effort_limit = effort_limits
                self.effort_limit_sim = effort_limits
                self.velocity_limit = velocity_limits
                self.velocity_limit_sim = velocity_limits_sim
                self.armature = {
                    joint_name: joint_cfg.armature for joint_name, joint_cfg in self.booster_joint_cfgs.items()
                }
                self.knee_point_velocity = {
                    joint_name: joint_cfg.knee_point_velocity for joint_name, joint_cfg in self.booster_joint_cfgs.items()
                }
                if self.stiffness is None:
                    self.stiffness = {
                        joint_name: joint_cfg.stiffness for joint_name, joint_cfg in self.booster_joint_cfgs.items()
                    }
                if self.damping is None:
                    self.damping = {
                        joint_name: joint_cfg.damping for joint_name, joint_cfg in self.booster_joint_cfgs.items()
                    }


@configclass
class BoosterDelayedPDActuatorCfg(BoosterDelayedActuatorCfg):
    """Configuration for :class:`BoosterDelayedPDActuator`."""

    class_type: type = BoosterDelayedPDActuator


@configclass
class BoosterJointB4522_35(BoosterJointCfg):
    """Configuration for B4522-35 booster joint model."""

    joint_model_name: str = "B4522-35"

    effort_limit: float = 22
    velocity_limit: float = 177 * RPM2RADPS
    knee_point_velocity: float = 122 * RPM2RADPS
    armature: float = 0.007209

@configclass
class BoosterJointB6030_24(BoosterJointCfg):
    """Configuration for B6030-24 booster joint model."""

    joint_model_name: str = "B6030-24"

    effort_limit: float = 74
    velocity_limit: float = 224 * RPM2RADPS
    knee_point_velocity: float = 110 * RPM2RADPS
    armature: float = 0.017


@configclass
class BoosterJointB6025_24(BoosterJointCfg):
    """Configuration for B6025-24 booster joint model."""

    joint_model_name: str = "B6025-24"

    effort_limit: float = 60
    velocity_limit: float = 227 * RPM2RADPS
    knee_point_velocity: float = 123 * RPM2RADPS
    armature: float = 0.0137

@configclass
class BoosterJointB6025_waist_pitch(BoosterJointCfg):
    """Configuration for B6025-24 waist pitch booster joint model."""

    joint_model_name: str = "B6025_waist_pitch"

    effort_limit: float = 60 * 2.3                      # 从并联换算到串联，乘以 2.3
    velocity_limit: float = 227 * RPM2RADPS * 0.5       # 从并联换算到串联，乘以 0.5
    knee_point_velocity: float = 123 * RPM2RADPS * 0.5  # 从并联换算到串联，乘以 0.5
    armature: float = 0.0137 * 2.884254                 # 从并联换算到串联，乘以 2.884254

@configclass
class BoosterJointB6025_waist_roll(BoosterJointCfg):
    """Configuration for B6025-24 waist roll booster joint model."""

    joint_model_name: str = "B6025_waist_roll"

    effort_limit: float = 60 * 2.4                      # 从并联换算到串联，乘以 2.4
    velocity_limit: float = 227 * RPM2RADPS * 0.4       # 从并联换算到串联，乘以 0.4
    knee_point_velocity: float = 123 * RPM2RADPS * 0.4  # 从并联换算到串联，乘以 0.4
    armature: float = 0.0137 * 3.825669                 # 从并联换算到串联，乘以 3.825669

@configclass
class BoosterJointB6025_ankle_pitch(BoosterJointCfg):
    """Configuration for B6025-24 ankle pitch booster joint model."""

    joint_model_name: str = "B6025_ankle_pitch"

    effort_limit: float = 60.0                      # 从并联换算到串联，乘以 2.2
    velocity_limit: float = 227 * RPM2RADPS * 0.7       # 从并联换算到串联，乘以 0.7
    knee_point_velocity: float = 123 * RPM2RADPS * 0.7  # 从并联换算到串联，乘以 0.7
    armature: float = 0.0137 * 2.620008                 # 从并联换算到串联，乘以 2.620008

@configclass
class BoosterJointB6025_ankle_roll(BoosterJointCfg):
    """Configuration for B6025-24 ankle roll booster joint model."""

    joint_model_name: str = "B6025_ankle_roll"

    effort_limit: float = 20.0                      # 从并联换算到串联，乘以 1.2
    velocity_limit: float = 227 * RPM2RADPS * 1.0       # 从并联换算到串联，乘以 1.0
    knee_point_velocity: float = 123 * RPM2RADPS * 1.0  # 从并联换算到串联，乘以 1.0
    armature: float = 0.0137 * 0.9734019                 # 从并联换算到串联，乘以 0.9734019

@configclass
class BoosterJointB7629_22(BoosterJointCfg):
    """Configuration for B7629-22 booster joint model."""

    joint_model_name: str = "B7629-22"

    effort_limit: float = 135
    velocity_limit: float = 200 * RPM2RADPS
    knee_point_velocity: float = 59 * RPM2RADPS
    armature: float = 0.0281