"""Joga Appendix B.2 torque-speed envelope with T2 motor parameters."""

import torch

from .actuator import BoosterDelayedPDActuator
from .torque_envelope import torque_speed_bounds


class SoccerPDActuator(BoosterDelayedPDActuator):
    def _bounds(self, velocity):
        return torque_speed_bounds(velocity, self.velocity_limit, self.effort_limit)

    def compute(self, control_action, joint_pos, joint_vel):
        # Bound desired angles using the predicted PD torque (paper Eq. 9--10).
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
            bounded_pos = joint_pos + (
                clipped - self.damping * (desired_vel - joint_vel) - feedforward
            ) / self.stiffness.clamp_min(1e-6)
            control_action.joint_positions = torch.where(
                self.stiffness > 0, bounded_pos, control_action.joint_positions
            )
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort):
        # Reapply after command delay using the current measured speed.
        lower, upper = self._bounds(self._joint_vel)
        return torch.maximum(torch.minimum(effort, upper), lower)
