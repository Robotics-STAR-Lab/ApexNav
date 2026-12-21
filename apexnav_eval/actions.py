"""Map planner action IDs to task names, independent of Habitat's internal numbering."""

import math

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
