"""Velocity feedback and command expiry for the continuous Habitat demo."""

import math
import time


class VelocityCommand:
    def __init__(self, timeout):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("cmd_vel_timeout must be finite and positive")
        self.timeout = timeout
        self.sample = None

    def receive(self, msg):
        v, w = msg.linear.x, msg.angular.z
        # None is reserved for startup, when the simulator may still be scanning.
        if not (math.isfinite(v) and math.isfinite(w)):
            v, w = 0.0, 0.0
        self.sample = (time.monotonic(), v, w)

    def read(self):
        sample = self.sample
        if sample is None or time.monotonic() - sample[0] >= self.timeout:
            return 0.0, 0.0
        return sample[1:]


def measured_twist(previous, current, dt):
    """Project the actual, collision-filtered displacement into base_link."""
    x0, _, z0 = previous["gps"]
    x1, _, z1 = current["gps"]
    yaw = float(current["compass"][0])
    delta = yaw - float(previous["compass"][0])
    dx, dy = float(z0 - z1), float(x0 - x1)
    c, s = math.cos(yaw), math.sin(yaw)
    return ((dx * c + dy * s) / dt, (dy * c - dx * s) / dt,
            math.atan2(math.sin(delta), math.cos(delta)) / dt)
