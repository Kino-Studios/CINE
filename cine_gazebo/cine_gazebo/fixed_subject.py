"""The filmed subject's true pose: the centre of the model named `subject` in a world file.

The subject is a static model, so its pose never changes and is read once from the rendered
world. The published position is the centre of the subject, not the model origin, so the
scorer measures framing and clearance against the middle of the object rather than a point
on the floor behind it. When the world carries the scorer's invisible box for the subject
(`proxy_subject`), that box's centre is the subject's centre; otherwise the centre comes from
the model's measured bounding box (cine_gazebo.fuel_models). The orientation is always the
subject include's yaw.
"""

import math
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass

from cine_gazebo.fuel_models import FUEL_MODELS, include_pose

SUBJECT_NAME = 'subject'
SUBJECT_BOX_NAME = 'proxy_subject'


@dataclass(frozen=True)
class SubjectPose:
    world_name: str
    position: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]


def subject_pose(world_text: str) -> SubjectPose:
    world = ElementTree.fromstring(world_text).find('world')
    subject = next(
        (
            include
            for include in world.findall('include')
            if (include.findtext('name') or '').strip() == SUBJECT_NAME
        ),
        None,
    )
    if subject is None:
        raise ValueError(f"world '{world.get('name')}' has no <include> named '{SUBJECT_NAME}'")

    x, y, z, roll, pitch, yaw = include_pose(subject)
    if abs(roll) > 1e-6 or abs(pitch) > 1e-6:
        raise ValueError('the subject must stand upright: its roll and pitch must be zero')

    orientation_xyzw = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    subject_box = next(
        (model for model in world.findall('model') if model.get('name') == SUBJECT_BOX_NAME),
        None,
    )
    if subject_box is not None:
        box_x, box_y, box_z, _, _, _ = include_pose(subject_box)

        return SubjectPose(
            world_name=world.get('name'),
            position=(box_x, box_y, box_z),
            orientation_xyzw=orientation_xyzw,
        )

    uri = subject.findtext('uri').strip()
    if uri not in FUEL_MODELS:
        raise ValueError(f'subject model {uri} has no measured bounds in cine_gazebo.fuel_models')

    bounds = FUEL_MODELS[uri]
    centre = [(low + high) / 2 for low, high in zip(bounds.minimum, bounds.maximum)]
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

    return SubjectPose(
        world_name=world.get('name'),
        position=(
            x + cos_yaw * centre[0] - sin_yaw * centre[1],
            y + sin_yaw * centre[0] + cos_yaw * centre[1],
            z + centre[2],
        ),
        orientation_xyzw=orientation_xyzw,
    )
