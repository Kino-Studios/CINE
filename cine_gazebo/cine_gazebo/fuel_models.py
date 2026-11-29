"""Measured sizes of the Gazebo Fuel models the indoor worlds include, keyed by include URI.

Bounds are the axis-aligned box round each model's visual mesh, in the model's own frame,
read from its mesh vertices. `coco_label` is the COCO class the CINE detector (yolo11n)
would report for the model, or None for anything it has no class for.
"""

import math
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass

FUEL_ROOT = 'https://fuel.gazebosim.org/1.0/OpenRobotics/models'
CHAIR_URI = f'{FUEL_ROOT}/WoodenChair/1'


@dataclass(frozen=True)
class ModelBounds:
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    coco_label: str | None
    # The room shell itself (walls, floor, ceiling), not furniture standing in it.
    is_building: bool = False


FUEL_MODELS = {
    # Seat faces +x; the backrest is the -x edge.
    CHAIR_URI: ModelBounds((-0.221, -0.182, 0.0), (0.181, 0.182, 0.791), 'chair'),
    # A building's bounds are the interior of the room the drone flies in, in its own frame.
    f'{FUEL_ROOT}/Lake House/3': ModelBounds(
        (-2.18, -2.86, 6.901),
        (4.59, 2.83, 9.02),
        None,
        is_building=True,
    ),
    f'{FUEL_ROOT}/Indoor lightmap/3': ModelBounds(
        (-4.207, -6.627, -0.668),
        (5.547, 3.127, 2.38),
        None,
        is_building=True,
    ),
    f'{FUEL_ROOT}/Depot/6': ModelBounds(
        (-15.04, -7.635, 0.0),
        (14.96, 7.365, 5.92),
        None,
        is_building=True,
    ),
    f'{FUEL_ROOT}/Piano/1': ModelBounds((-2.199, -0.729, 0.0), (0.386, 0.733, 1.515), None),
    f'{FUEL_ROOT}/Dining Table/1': ModelBounds(
        (-0.5, -1.175, 0.0),
        (0.5, 1.175, 0.74),
        'dining table',
    ),
    f'{FUEL_ROOT}/Refrigerator/1': ModelBounds(
        (-0.369, -0.36, 0.0),
        (0.42, 0.36, 1.728),
        'refrigerator',
    ),
    f'{FUEL_ROOT}/Oven/1': ModelBounds((-0.377, -0.481, 0.079), (0.377, 0.481, 1.065), 'oven'),
    # The desk carries a monitor, keyboard and books on its -x half, and no chair.
    f'{FUEL_ROOT}/Office Desk/1': ModelBounds((-0.452, -1.134, 0.0), (0.416, 1.125, 1.215), 'tv'),
    f'{FUEL_ROOT}/MetalCabinet/2': ModelBounds((-0.404, -0.224, 0.0), (0.404, 0.224, 1.676), None),
    f'{FUEL_ROOT}/SquareShelf/3': ModelBounds((-0.384, -0.199, 0.0), (0.384, 0.193, 0.769), None),
    f'{FUEL_ROOT}/WhiteCabinet/2': ModelBounds((-0.45, -0.225, 0.0), (0.45, 0.225, 1.08), None),
}


def include_pose(include: ElementTree.Element) -> tuple[float, float, float, float, float, float]:
    """The include's pose as x, y, z, roll, pitch, yaw, with the angles in radians."""

    pose = include.find('pose')
    if pose is None or not (pose.text or '').strip():
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    values = [float(token) for token in pose.text.split()]

    if pose.get('degrees', 'false').strip().lower() == 'true':
        values[3:] = [math.radians(angle) for angle in values[3:]]

    return tuple(values)


def include_footprint(
    include: ElementTree.Element,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The world-frame floor rectangle ((x_min, y_min), (x_max, y_max)) an include covers."""

    bounds = FUEL_MODELS[include.findtext('uri').strip()]
    x, y, _, _, _, yaw = include_pose(include)
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    corners = [
        (x + cos_yaw * corner_x - sin_yaw * corner_y, y + sin_yaw * corner_x + cos_yaw * corner_y)
        for corner_x in (bounds.minimum[0], bounds.maximum[0])
        for corner_y in (bounds.minimum[1], bounds.maximum[1])
    ]
    xs = [corner[0] for corner in corners]
    ys = [corner[1] for corner in corners]

    return (min(xs), min(ys)), (max(xs), max(ys))
