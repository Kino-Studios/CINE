"""Seed-driven jitter of a room: takeoff spot, how the subject is turned, backlight position.

`scene_jitter(seed)` draws from random.Random(seed), so cine and baseline runs with one seed fly
one scene. `apply_jitter` edits the first <pose> after a named element in the rendered world
text, so Gazebo, the subject pose publisher and run.json read one set of poses.

MAVROS's map frame starts where the drone boots: `map_frame_waypoints` and `map_frame_bounds`
move the world-frame route and bounds into it.
"""

import math
import random
import re
from dataclasses import dataclass

TAKEOFF_OFFSET_LIMIT_M = 0.15
TAKEOFF_YAW_LIMIT_DEG = 10.0
SUBJECT_YAW_LIMIT_DEG = 10.0
LIGHT_OFFSET_LIMIT_M = 0.3
DRONE_INCLUDE_NAME = 'cine_iris'
SUBJECT_INCLUDE_NAME = 'subject'
SUBJECT_BOX_NAME = 'proxy_subject'
BACKLIGHT_NAME = 'backlight'
BACKLIGHT_LAMP_NAME = 'backlight_lamp'
# The static boxes the scorer reads that the jitter moves; run.json carries their poses.
SCORER_JITTERED_MODELS = (SUBJECT_BOX_NAME, BACKLIGHT_LAMP_NAME)
_POSE_PATTERN = re.compile(r'<pose(?P<attributes>[^>]*)>(?P<values>[^<]*)</pose>')


@dataclass(frozen=True)
class SceneJitter:
    takeoff_offset_m: tuple[float, float] = (0.0, 0.0)
    takeoff_yaw_deg: float = 0.0
    subject_yaw_deg: float = 0.0
    light_offset_m: tuple[float, float] = (0.0, 0.0)

    def as_metadata(self) -> dict:
        return {
            'takeoff_offset_m': list(self.takeoff_offset_m),
            'takeoff_yaw_deg': self.takeoff_yaw_deg,
            'subject_yaw_deg': self.subject_yaw_deg,
            'light_offset_m': list(self.light_offset_m),
        }


def scene_jitter(seed: int | None) -> SceneJitter:
    """The jitter for `seed`; a run without a seed keeps the world as written."""

    if seed is None:
        return SceneJitter()

    generator = random.Random(seed)
    takeoff_offset = (
        generator.uniform(-TAKEOFF_OFFSET_LIMIT_M, TAKEOFF_OFFSET_LIMIT_M),
        generator.uniform(-TAKEOFF_OFFSET_LIMIT_M, TAKEOFF_OFFSET_LIMIT_M),
    )
    # The draw is kept and discarded so every seed keeps its other values. The heading is not
    # jittered: the living-room chair sits at the image edge at takeoff, and turning away by
    # 6.6 degrees (pilot a606, seed 102) left it undetected for the whole run.
    generator.uniform(-TAKEOFF_YAW_LIMIT_DEG, TAKEOFF_YAW_LIMIT_DEG)
    takeoff_yaw = 0.0
    subject_yaw = generator.uniform(-SUBJECT_YAW_LIMIT_DEG, SUBJECT_YAW_LIMIT_DEG)
    light_offset = (
        generator.uniform(-LIGHT_OFFSET_LIMIT_M, LIGHT_OFFSET_LIMIT_M),
        generator.uniform(-LIGHT_OFFSET_LIMIT_M, LIGHT_OFFSET_LIMIT_M),
    )

    return SceneJitter(takeoff_offset, takeoff_yaw, subject_yaw, light_offset)


def _anchor(world_text: str, element: str, name: str) -> int:
    """Index just past the opening of the named element: `<include>` by its <name>, else by attribute."""

    if element == 'include':
        match = re.search(rf'<name>\s*{re.escape(name)}\s*</name>', world_text)
    else:
        match = re.search(rf'<{element}\b[^>]*\bname="{re.escape(name)}"', world_text)

    if match is None:
        raise ValueError(f'the world has no {element} named {name!r}')

    return match.end()


def _pose_match(world_text: str, element: str, name: str) -> re.Match:
    match = _POSE_PATTERN.search(world_text, _anchor(world_text, element, name))
    if match is None:
        raise ValueError(f'the {element} named {name!r} has no <pose>')

    return match


def _read_pose(world_text: str, element: str, name: str) -> tuple[list[float], bool]:
    match = _pose_match(world_text, element, name)

    return [float(value) for value in match['values'].split()], 'degrees="true"' in match[
        'attributes'
    ]


def _write_pose(world_text: str, element: str, name: str, values: list[float]) -> str:
    match = _pose_match(world_text, element, name)
    text = ' '.join(f'{value:.6f}' for value in values)

    return world_text[: match.start('values')] + text + world_text[match.end('values') :]


def _rotate(x: float, y: float, angle: float) -> tuple[float, float]:
    return (
        math.cos(angle) * x - math.sin(angle) * y,
        math.sin(angle) * x + math.cos(angle) * y,
    )


def _yaw_step(degrees: float, pose_in_degrees: bool) -> float:
    return degrees if pose_in_degrees else math.radians(degrees)


def apply_jitter(world_text: str, jitter: SceneJitter) -> str:
    """The rendered world with the drone, subject and backlight moved by `jitter`."""

    if jitter == SceneJitter():
        return world_text

    drone, drone_in_degrees = _read_pose(world_text, 'include', DRONE_INCLUDE_NAME)
    drone[0] += jitter.takeoff_offset_m[0]
    drone[1] += jitter.takeoff_offset_m[1]
    drone[5] += _yaw_step(jitter.takeoff_yaw_deg, drone_in_degrees)
    world_text = _write_pose(world_text, 'include', DRONE_INCLUDE_NAME, drone)

    subject, subject_in_degrees = _read_pose(world_text, 'include', SUBJECT_INCLUDE_NAME)
    subject[5] += _yaw_step(jitter.subject_yaw_deg, subject_in_degrees)
    world_text = _write_pose(world_text, 'include', SUBJECT_INCLUDE_NAME, subject)

    # The scorer's box over the subject turns with it, about the include's origin.
    turn = math.radians(jitter.subject_yaw_deg)
    box, box_in_degrees = _read_pose(world_text, 'model', SUBJECT_BOX_NAME)
    box[0], box[1] = (
        component + offset
        for component, offset in zip(
            subject[:2],
            _rotate(box[0] - subject[0], box[1] - subject[1], turn),
        )
    )
    box[5] += _yaw_step(jitter.subject_yaw_deg, box_in_degrees)
    world_text = _write_pose(world_text, 'model', SUBJECT_BOX_NAME, box)

    for element, name in (('light', BACKLIGHT_NAME), ('model', BACKLIGHT_LAMP_NAME)):
        pose, _ = _read_pose(world_text, element, name)
        pose[0] += jitter.light_offset_m[0]
        pose[1] += jitter.light_offset_m[1]
        world_text = _write_pose(world_text, element, name, pose)

    return world_text


def light_position(world_text: str) -> tuple[float, float, float]:
    pose, _ = _read_pose(world_text, 'light', BACKLIGHT_NAME)

    return tuple(pose[:3])


def scorer_model_poses(world_text: str) -> dict[str, list[float]]:
    """[x, y, z, roll, pitch, yaw] in metres and radians of each box the jitter moves."""

    poses = {}

    for name in SCORER_JITTERED_MODELS:
        pose, in_degrees = _read_pose(world_text, 'model', name)
        poses[name] = pose[:3] + [
            math.radians(angle) if in_degrees else angle for angle in pose[3:]
        ]

    return poses


def map_frame_waypoints(waypoints, takeoff_offset) -> list[tuple[float, float, float]]:
    return [
        (point[0] - takeoff_offset[0], point[1] - takeoff_offset[1], point[2])
        for point in waypoints
    ]


def map_frame_bounds(bounds, takeoff_offset) -> list[float]:
    return [bounds[0] - takeoff_offset[0], bounds[1] - takeoff_offset[1], bounds[2]]
