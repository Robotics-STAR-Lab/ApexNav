"""Map planner action IDs to task names, independent of Habitat's internal numbering."""

import math
import time

from params import ACTION

TASK_ACTIONS = {
    ACTION.STOP: "stop",
    ACTION.MOVE_FORWARD: "move_forward",
    ACTION.TURN_LEFT: "turn_left",
    ACTION.TURN_RIGHT: "turn_right",
    ACTION.TURN_DOWN: "look_down",
    ACTION.TURN_UP: "look_up",
}


def execute(env, action, pitch, actions):
    name = TASK_ACTIONS[action]
    obs = env.step(name)
    if name in ("look_up", "look_down"):
        tilt = math.radians(actions[name].tilt_angle)
        pitch += tilt if name == "look_up" else -tilt
    return obs, pitch


def selected_indices(total, completed, single):
    if single != -1:
        if not 0 <= single < total:
            raise ValueError(f"test_epi_num must be in [0, {total - 1}]")
        return range(single, single + 1)
    if not 0 <= completed < total:
        raise ValueError(f"No remaining episodes for cursor {completed} of {total}")
    return range(completed, total)


def wait_for_action(read, shutdown, timeout):
    """Use wall time so a paused ROS clock cannot stall evaluation indefinitely."""
    end = time.monotonic() + timeout
    while not shutdown():
        action = read()
        if action is not None:
            if action not in TASK_ACTIONS:
                raise ValueError(f"Unexpected planner action {action}")
            return action
        if time.monotonic() >= end:
            raise TimeoutError("No planner action received. Check the ROS node and topics.")
        time.sleep(0.01)
    raise InterruptedError("ROS shut down before the end of the episode")
