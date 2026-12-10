"""Explicit G1 PD with Joga Appendix B.2 target and torque-speed clipping.

Uses Isaac Lab's DelayedPDActuator directly, without Booster motor parameters.
The bounds are a training approximation based on the supplied G1 URDF limits.
"""

import torch
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.utils import configclass


class G1SoccerPDActuator(DelayedPDActuator):
    def _bounds(self, velocity):
        ratio = velocity / self.velocity_limit.clamp_min(1e-6)
        lower = -self.effort_limit * (1.0 + ratio.clamp(-1.0, 0.0))
        upper = self.effort_limit * (1.0 - ratio.clamp(0.0, 1.0))
        return lower, upper

    def compute(self, control_action, joint_pos, joint_vel):
        self._measured_velocity = joint_vel
        lower, upper = self._bounds(joint_vel)
        if control_action.joint_positions is not None:
            desired_vel = control_action.joint_velocities
            if desired_vel is None:
                desired_vel = torch.zeros_like(joint_vel)
            feedforward = control_action.joint_efforts
            if feedforward is None:
                feedforward = torch.zeros_like(joint_vel)
            predicted = self.stiffness * (control_action.joint_positions - joint_pos)
            predicted += self.damping * (desired_vel - joint_vel) + feedforward
            clipped = torch.maximum(torch.minimum(predicted, upper), lower)
            bounded = joint_pos + (
                clipped - self.damping * (desired_vel - joint_vel) - feedforward
            ) / self.stiffness.clamp_min(1e-6)
            control_action.joint_positions = torch.where(self.stiffness > 0, bounded, control_action.joint_positions)
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort):
        # Apply again after command delay, using the current physical joint speed.
        lower, upper = self._bounds(self._measured_velocity)
        return torch.maximum(torch.minimum(effort, upper), lower)


@configclass
class G1SoccerPDActuatorCfg(DelayedPDActuatorCfg):
    class_type: type = G1SoccerPDActuator
