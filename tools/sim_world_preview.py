#!/usr/bin/env python3
"""Draw a Gazebo world, its subject and the drone's mission as one interactive 3D HTML page.

    python3 tools/sim_world_preview.py --scenario open_field --out /tmp/open_field.html
    python3 tools/sim_world_preview.py --all --out-dir /tmp/preview
    python3 tools/sim_world_preview.py --world cine_gazebo/worlds/office.sdf.template \\
        --waypoints cine_gazebo/config/office_waypoints.yaml --out /tmp/office.html

A prototyping aid for laying out worlds: it reads the world template, the scenario catalog
(cine_gazebo/config/sim_scenarios.json) and the mission waypoints, and needs only the standard
library. The page loads three.js from a pinned CDN URL, so viewing it needs internet access;
the side panel lists every object and waypoint as text either way.

Box, cylinder, sphere, capsule and ellipsoid geometry is drawn to size, preferring a link's
collision primitives over its visual ones. A model with only mesh geometry, and an <include>
this tool cannot resolve to a local model directory (Fuel URIs, ardupilot_gazebo models), is
drawn as a dashed 1 m placeholder box at its pose, because its size is not in the file.
"""

import argparse
import html
import json
import math
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ElementTree
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parent.parent
GAZEBO_PACKAGE = 'cine_gazebo'
DEFAULT_CATALOG = REPO_ROOT / GAZEBO_PACKAGE / 'config' / 'sim_scenarios.json'
DEFAULT_MODELS_DIRECTORY = REPO_ROOT / GAZEBO_PACKAGE / 'models'
# gazebo_sim.launch.py flies this file in every scenario until a catalog entry names its own.
DEFAULT_WAYPOINTS = Path(GAZEBO_PACKAGE) / 'config' / 'mission_waypoints.yaml'
DEFAULT_SUBJECT_NAME = 'subject'
# The airframe models gazebo_sim.launch.py can spawn (AIRFRAME_MODELS there), plus upstream iris.
DRONE_NAME_PATTERN = re.compile(r'cine_iris|cine_source_one|\biris\b', re.I)
PLACEHOLDER_SIZE_M = 1.0
PERSON_RADIUS_M = 0.25
PERSON_HEIGHT_M = 1.7
FRAME_MARGIN_M = 2.0
THREE_VERSION = '0.160.0'
WHOLE_LINE_PLACEHOLDER = re.compile(r'^[ \t]*\{\{\s*(\w+)\s*\}\}[ \t]*$', re.M)
INLINE_PLACEHOLDER = re.compile(r'\{\{\s*(\w+)\s*\}\}')
USAGE_EXIT_CODE = 2


class Pose(NamedTuple):
    position: tuple
    rotation: tuple  # (w, x, y, z)


IDENTITY_POSE = Pose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))


@dataclass
class Shape:
    model: str
    kind: str  # box, cylinder, sphere, ellipsoid, placeholder or person
    size: list  # box [x, y, z]; cylinder [radius, length]; sphere [radius]; ellipsoid radii
    position: list
    quaternion: list  # [x, y, z, w], the order three.js takes
    role: str = 'obstacle'  # obstacle, placeholder, subject or person
    note: str = ''


@dataclass
class Subject:
    name: str
    position: list
    path: list = field(default_factory=list)
    is_actor: bool = True


@dataclass
class Spawn:
    name: str
    position: list
    yaw_radians: float
    assumed: bool = False


@dataclass
class World:
    name: str = ''
    shapes: list = field(default_factory=list)
    subject: Subject | None = None
    spawn: Spawn | None = None
    notes: list = field(default_factory=list)


def _quaternion_from_roll_pitch_yaw(roll, pitch, yaw):
    half_roll, half_pitch, half_yaw = roll / 2, pitch / 2, yaw / 2
    cos_roll, sin_roll = math.cos(half_roll), math.sin(half_roll)
    cos_pitch, sin_pitch = math.cos(half_pitch), math.sin(half_pitch)
    cos_yaw, sin_yaw = math.cos(half_yaw), math.sin(half_yaw)

    return (
        cos_roll * cos_pitch * cos_yaw + sin_roll * sin_pitch * sin_yaw,
        sin_roll * cos_pitch * cos_yaw - cos_roll * sin_pitch * sin_yaw,
        cos_roll * sin_pitch * cos_yaw + sin_roll * cos_pitch * sin_yaw,
        cos_roll * cos_pitch * sin_yaw - sin_roll * sin_pitch * cos_yaw,
    )


def _multiply_quaternions(left, right):
    left_w, left_x, left_y, left_z = left
    right_w, right_x, right_y, right_z = right

    return (
        left_w * right_w - left_x * right_x - left_y * right_y - left_z * right_z,
        left_w * right_x + left_x * right_w + left_y * right_z - left_z * right_y,
        left_w * right_y - left_x * right_z + left_y * right_w + left_z * right_x,
        left_w * right_z + left_x * right_y - left_y * right_x + left_z * right_w,
    )


def _rotate(rotation, vector):
    conjugate = (rotation[0], -rotation[1], -rotation[2], -rotation[3])
    rotated = _multiply_quaternions(_multiply_quaternions(rotation, (0.0, *vector)), conjugate)

    return rotated[1:]


def _compose(parent, child):
    offset = _rotate(parent.rotation, child.position)
    position = tuple(
        parent_axis + offset_axis for parent_axis, offset_axis in zip(parent.position, offset)
    )

    return Pose(position, _multiply_quaternions(parent.rotation, child.rotation))


def _yaw_of(rotation):
    w, x, y, z = rotation

    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _rounded(values):
    return [round(value, 6) + 0.0 for value in values]


def _three_quaternion(rotation):
    w, x, y, z = rotation

    return _rounded([x, y, z, w])


def _numbers(text):
    return [float(token) for token in (text or '').split()]


def _parse_pose(element):
    """The <pose> child of element in its parent's frame; relative_to is not followed."""

    pose_element = element.find('pose') if element is not None else None
    if pose_element is None or not (pose_element.text or '').strip():
        return IDENTITY_POSE

    values = _numbers(pose_element.text)
    position = tuple(values[:3])

    if pose_element.get('rotation_format') == 'quat_xyzw' and len(values) == 7:
        quaternion_x, quaternion_y, quaternion_z, quaternion_w = values[3:7]

        return Pose(position, (quaternion_w, quaternion_x, quaternion_y, quaternion_z))

    angles = (values[3:6] + [0.0, 0.0, 0.0])[:3]

    if pose_element.get('degrees', '').lower() == 'true':
        angles = [math.radians(angle) for angle in angles]

    return Pose(position, _quaternion_from_roll_pitch_yaw(*angles))


def fill_template_placeholders(template_text):
    """Fill {{name}} markers the way the launch file would, with neutral stand-ins.

    gazebo_sim.launch.py replaces {{wind}}, a whole-line block, with a wind plugin that has no
    geometry; a whole-line marker becomes nothing and an inline one becomes 0.
    """

    names = sorted(set(INLINE_PLACEHOLDER.findall(template_text)))
    filled = WHOLE_LINE_PLACEHOLDER.sub('', template_text)

    return INLINE_PLACEHOLDER.sub('0', filled), names


def _primitive(geometry):
    """(kind, size, note) for a primitive geometry element, else None."""

    if geometry is None:
        return None

    box = geometry.find('box/size')
    if box is not None:
        return 'box', _numbers(box.text), ''

    cylinder = geometry.find('cylinder')
    if cylinder is not None:
        radius = float(cylinder.findtext('radius'))

        return 'cylinder', [radius, float(cylinder.findtext('length'))], ''

    capsule = geometry.find('capsule')
    if capsule is not None:
        radius = float(capsule.findtext('radius'))
        length = float(capsule.findtext('length')) + 2 * radius

        return 'cylinder', [radius, length], 'capsule drawn as a cylinder'

    sphere = geometry.find('sphere/radius')
    if sphere is not None:
        return 'sphere', [float(sphere.text)], ''

    ellipsoid = geometry.find('ellipsoid/radii')
    if ellipsoid is not None:
        return 'ellipsoid', _numbers(ellipsoid.text), ''

    return None


def _is_plane(geometry):
    return geometry is not None and geometry.find('plane') is not None


class _WorldReader:
    def __init__(self, subject_name, models_directory):
        self.subject_name = subject_name
        self.models_directory = Path(models_directory) if models_directory else None
        self.world = World()
        self.actors = []

    def read(self, root):
        world_element = root.find('world') if root.tag == 'sdf' else root
        if world_element is None:
            raise ValueError('no <world> element in the SDF')

        self.world.name = world_element.get('name', '')

        for child in world_element:
            self._read_entity(child, IDENTITY_POSE, child.get('name', ''))

        self._choose_subject()

        if self.world.spawn is None:
            origin = [0.0, 0.0, 0.0]
            self.world.spawn = Spawn('drone (assumed at origin)', origin, 0.0, assumed=True)
            self.world.notes.append(
                'No drone <include> found; the spawn marker assumes the origin.',
            )

        return self.world

    def _read_entity(self, element, parent_pose, top_name):
        if element.tag == 'model':
            self._read_model(element, parent_pose, top_name or element.get('name', 'model'))
        elif element.tag == 'include':
            self._read_include(element, parent_pose)
        elif element.tag == 'actor':
            self._read_actor(element, parent_pose)

    def _role_for(self, model_name):
        return 'subject' if model_name == self.subject_name else 'obstacle'

    def _read_model(self, model, parent_pose, model_name, pose_override=None):
        model_pose = _compose(parent_pose, pose_override or _parse_pose(model))

        if DRONE_NAME_PATTERN.search(model_name) and self.world.spawn is None:
            self._set_spawn(model_name, model_pose)

            return

        shape_count_before = len(self.world.shapes)
        has_plane = False

        for link in model.findall('link'):
            has_plane |= self._read_link(link, model_pose, model_name)

        for nested in model.findall('model'):
            self._read_model(nested, model_pose, f'{model_name}::{nested.get("name", "model")}')

        for nested_include in model.findall('include'):
            self._read_include(nested_include, model_pose)

        if model_name == self.subject_name:
            self.world.subject = Subject(model_name, _rounded(model_pose.position), is_actor=False)

        if len(self.world.shapes) == shape_count_before and not has_plane:
            self._add_placeholder(model_name, model_pose, 'mesh or empty model: size unknown')

    def _read_link(self, link, model_pose, model_name):
        link_pose = _compose(model_pose, _parse_pose(link))
        geometries = link.findall('collision')
        primitives = [element for element in geometries if _primitive(element.find('geometry'))]
        if not primitives:
            geometries = link.findall('visual')
            primitives = [element for element in geometries if _primitive(element.find('geometry'))]

        for element in primitives:
            kind, size, note = _primitive(element.find('geometry'))
            pose = _compose(link_pose, _parse_pose(element))
            self.world.shapes.append(
                Shape(
                    model=model_name,
                    kind=kind,
                    size=_rounded(size),
                    position=_rounded(pose.position),
                    quaternion=_three_quaternion(pose.rotation),
                    role=self._role_for(model_name),
                    note=note,
                ),
            )

        all_geometries = link.findall('collision/geometry') + link.findall('visual/geometry')

        return any(_is_plane(geometry) for geometry in all_geometries)

    def _add_placeholder(self, model_name, pose, note):
        centre = _compose(pose, Pose((0.0, 0.0, PLACEHOLDER_SIZE_M / 2), (1.0, 0.0, 0.0, 0.0)))
        self.world.shapes.append(
            Shape(
                model=model_name,
                kind='placeholder',
                size=[PLACEHOLDER_SIZE_M] * 3,
                position=_rounded(centre.position),
                quaternion=_three_quaternion(pose.rotation),
                role='placeholder',
                note=note,
            ),
        )

    def _set_spawn(self, name, pose):
        self.world.spawn = Spawn(name, _rounded(pose.position), round(_yaw_of(pose.rotation), 6))

    def _read_include(self, include, parent_pose):
        uri = (include.findtext('uri') or '').strip()
        name = (include.findtext('name') or '').strip() or _name_from_uri(uri)
        pose = _compose(parent_pose, _parse_pose(include))

        if DRONE_NAME_PATTERN.search(name) or DRONE_NAME_PATTERN.search(uri):
            if self.world.spawn is None:
                self._set_spawn(name, pose)

            return

        local_model = self._local_model(uri)
        if local_model is not None:
            self._read_model(local_model, parent_pose, name, pose_override=_parse_pose(include))

            return

        source = 'Fuel model' if uri.startswith('http') else 'model not in this repo'
        self._add_placeholder(name, pose, f'{source} ({uri}): size unknown')

    def _local_model(self, uri):
        if self.models_directory is None or not uri.startswith('model://'):
            return None

        model_directory = self.models_directory / uri[len('model://') :].strip('/')
        for candidate in (model_directory / 'model.sdf', model_directory / 'model.sdf.template'):
            if candidate.is_file():
                try:
                    filled, _ = fill_template_placeholders(candidate.read_text(encoding='utf-8'))
                    root = ElementTree.fromstring(filled)
                except ElementTree.ParseError:
                    return None

                return root.find('model') if root.tag == 'sdf' else root

        return None

    def _read_actor(self, actor, parent_pose):
        name = actor.get('name', 'actor')
        trajectory_poses = [
            _compose(parent_pose, _parse_pose(waypoint))
            for waypoint in actor.iter('waypoint')
            if waypoint.find('pose') is not None
        ]
        actor_pose = _compose(parent_pose, _parse_pose(actor))
        pose = trajectory_poses[0] if trajectory_poses else actor_pose
        path = []

        for trajectory_pose in trajectory_poses:
            point = _rounded(trajectory_pose.position)
            if not path or point != path[-1]:
                path.append(point)

        self.actors.append(Subject(name, _rounded(pose.position), path if len(path) > 1 else []))

    def _choose_subject(self):
        named = [actor for actor in self.actors if actor.name == self.subject_name]
        if self.world.subject is None and named:
            self.world.subject = named[0]

        if self.world.subject is None and self.actors:
            self.world.subject = self.actors[0]
            self.world.notes.append(
                f"No actor or model named '{self.subject_name}'; the first actor "
                f"'{self.actors[0].name}' is drawn as the subject.",
            )

        if self.world.subject is None:
            self.world.notes.append(
                f"No subject found (looked for '{self.subject_name}' and any actor).",
            )

        for actor in self.actors:
            if actor is not self.world.subject:
                self.world.shapes.append(
                    Shape(
                        model=actor.name,
                        kind='person',
                        size=[PERSON_RADIUS_M, PERSON_HEIGHT_M],
                        position=actor.position,
                        quaternion=[0.0, 0.0, 0.0, 1.0],
                        role='person',
                        note='actor drawn as a person-sized cylinder',
                    ),
                )


def _name_from_uri(uri):
    raw_segments = re.split(r'/+', uri.replace('model://', ''))
    segments = [urllib.parse.unquote(segment) for segment in raw_segments]
    meaningful = [
        segment for segment in segments if segment and not segment.isdigit() and segment != 'tip'
    ]

    return meaningful[-1] if meaningful else 'include'


def parse_world(sdf_text, subject_name=DEFAULT_SUBJECT_NAME, models_directory=None):
    """Every model, include and actor in a world template, as drawable shapes."""

    filled, placeholder_names = fill_template_placeholders(sdf_text)
    reader = _WorldReader(subject_name or DEFAULT_SUBJECT_NAME, models_directory)
    world = reader.read(ElementTree.fromstring(filled))

    if placeholder_names:
        world.notes.append(
            'Template markers filled with neutral stand-ins: ' + ', '.join(placeholder_names) + '.',
        )

    return world


def _validated_waypoints(loaded, source):
    if not isinstance(loaded, list):
        raise ValueError(f'{source} must be a list of [x, y, z] points')

    waypoints = []

    for index, point in enumerate(loaded):
        if not (isinstance(point, list | tuple) and len(point) == 3):
            raise ValueError(
                f'{source}: waypoint {index} must be 3 numbers [x, y, z], got {point!r}',
            )

        waypoints.append(tuple(float(value) for value in point))

    return waypoints


def parse_waypoints_without_yaml(text, source='waypoints'):
    """The `- [x, y, z]` list format of config/mission_waypoints.yaml, for when PyYAML is absent."""

    points = []

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split('#', 1)[0].strip()
        if not line:
            continue

        match = re.fullmatch(r'-\s*\[([^\]]*)\]', line)
        if match is None:
            raise ValueError(
                f'{source} line {line_number}: expected "- [x, y, z]", got {raw_line!r}',
            )

        points.append([float(value) for value in match.group(1).split(',') if value.strip()])

    return _validated_waypoints(points, source)


def load_waypoints(path):
    text = Path(path).read_text(encoding='utf-8')

    try:
        import yaml
    except ImportError:
        return parse_waypoints_without_yaml(text, str(path))

    loaded = yaml.safe_load(text)

    return _validated_waypoints(loaded if loaded is not None else [], str(path))


def _resolve_package_path(value, repo_root):
    """A catalog path, tried from the repo root, the Gazebo package, then its config folder."""

    package = Path(repo_root) / GAZEBO_PACKAGE
    candidates = [Path(repo_root) / value, package / value, package / 'config' / value]
    existing = [candidate for candidate in candidates if candidate.is_file()]

    return existing[0] if existing else package / value


def _waypoints_key(entry):
    keys = [
        key for key, value in entry.items() if 'waypoint' in key.lower() and isinstance(value, str)
    ]

    return keys[0] if keys else None


def scenario_waypoints_path(entry, repo_root=REPO_ROOT):
    """The waypoints file a catalog entry flies: a string field named *waypoint*, else default."""

    key = _waypoints_key(entry)
    if key is None:
        return Path(repo_root) / DEFAULT_WAYPOINTS

    return _resolve_package_path(entry[key], repo_root)


def scenario_world_path(entry, repo_root=REPO_ROOT):
    world = str(entry['world'])
    if world.endswith(('.sdf', '.sdf.template')):
        return _resolve_package_path(world, repo_root)

    worlds_directory = Path(repo_root) / GAZEBO_PACKAGE / 'worlds'
    template = worlds_directory / f'{world}.sdf.template'
    plain = worlds_directory / f'{world}.sdf'

    return plain if plain.is_file() and not template.is_file() else template


def scenario_subject_name(entry):
    subject = entry.get('subject')
    if isinstance(subject, str):
        return subject

    if isinstance(subject, dict):
        return subject.get('name') or subject.get('actor') or subject.get('model')

    return None


def _local_half_extents(shape):
    if shape.kind in ('box', 'placeholder'):
        return [value / 2 for value in shape.size]

    if shape.kind in ('cylinder', 'person'):
        return [shape.size[0], shape.size[0], shape.size[1] / 2]

    if shape.kind == 'sphere':
        return [shape.size[0]] * 3

    return list(shape.size)


def _world_half_extents(shape):
    """Half-size of the axis-aligned box around the turned shape."""

    # The stored quaternion is rounded, so renormalise it or the turn also stretches the shape.
    norm = math.sqrt(sum(component * component for component in shape.quaternion))
    quaternion_x, quaternion_y, quaternion_z, quaternion_w = (
        component / norm for component in shape.quaternion
    )
    rotation = (quaternion_w, quaternion_x, quaternion_y, quaternion_z)
    local = _local_half_extents(shape)
    turned_axes = [_rotate(rotation, axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]

    return [
        sum(abs(turned_axes[local_axis][world_axis]) * local[local_axis] for local_axis in range(3))
        for world_axis in range(3)
    ]


def _frame_bounds(world, waypoints):
    """Floor rectangle and height to frame: all but placeholders, which may sit far off."""

    points = [list(point) for point in waypoints]

    if world.spawn is not None:
        points.append(world.spawn.position)

    if world.subject is not None:
        points.append(world.subject.position)
        points.extend(world.subject.path)

    for shape in world.shapes:
        if shape.role == 'placeholder':
            continue

        half_extents = _world_half_extents(shape)
        points.append([centre - half for centre, half in zip(shape.position, half_extents)])
        points.append([centre + half for centre, half in zip(shape.position, half_extents)])

    points.append([0.0, 0.0, 0.0])
    # Rounded first so float noise from a turn (4.0000001) does not add a whole metre.
    lowest = [round(min(point[axis] for point in points), 6) for axis in range(3)]
    highest = [round(max(point[axis] for point in points), 6) for axis in range(3)]
    lower = [math.floor(value - FRAME_MARGIN_M) for value in lowest]
    upper = [math.ceil(value + FRAME_MARGIN_M) for value in highest]

    return {'min': [lower[0], lower[1], 0], 'max': [upper[0], upper[1], max(upper[2], 3)]}


def _model_labels(world):
    labels = {}

    for shape in world.shapes:
        if shape.role == 'person' or shape.model in labels:
            continue

        top = shape.position[2] + _world_half_extents(shape)[2]
        labels[shape.model] = {
            'text': shape.model,
            'position': [shape.position[0], shape.position[1], round(top + 0.2, 3)],
        }

    return list(labels.values())


def build_scene(title, world, waypoints, label='', details=None, notes=None):
    """Everything the page draws, as one JSON-ready dict."""

    placeholder_notes = sorted(
        {f'{shape.model}: {shape.note}' for shape in world.shapes if shape.role == 'placeholder'},
    )

    return {
        'title': title,
        'label': label,
        'details': details or {},
        'world_name': world.name,
        'shapes': [asdict(shape) for shape in world.shapes],
        'labels': _model_labels(world),
        'subject': asdict(world.subject) if world.subject else None,
        'spawn': asdict(world.spawn) if world.spawn else None,
        'waypoints': [_rounded(point) for point in waypoints],
        'bounds': _frame_bounds(world, waypoints),
        'notes': [
            *(notes or []),
            *world.notes,
            *(f'Placeholder: {note}' for note in placeholder_notes),
        ],
    }


def _escape(text):
    return html.escape(str(text), quote=True)


def _format_point(point):
    return '(' + ', '.join(f'{value:.2f}' for value in point) + ')'


def _format_size(shape):
    if shape['kind'] in ('cylinder', 'person'):
        return f'r {shape["size"][0]:g}, h {shape["size"][1]:g}'

    if shape['kind'] == 'sphere':
        return f'r {shape["size"][0]:g}'

    return ' x '.join(f'{value:g}' for value in shape['size'])


def _waypoint_rows(scene):
    return '\n'.join(
        f'<li class="waypoint-row"><span class="badge">{index}</span>'
        f'<code>{_format_point(point)}</code></li>'
        for index, point in enumerate(scene['waypoints'], start=1)
    )


def _object_rows(scene):
    rows = []

    for shape in scene['shapes']:
        rows.append(
            f'<tr class="role-{_escape(shape["role"])}"><td>{_escape(shape["model"])}</td>'
            f'<td>{_escape(shape["kind"])}</td><td><code>{_escape(_format_size(shape))}</code></td>'
            f'<td><code>{_format_point(shape["position"])}</code></td></tr>',
        )

    return '\n'.join(rows)


def _detail_rows(scene):
    return '\n'.join(
        f'<div><dt>{_escape(key)}</dt><dd>{_escape(value)}</dd></div>'
        for key, value in scene['details'].items()
    )


def _note_rows(scene):
    return '\n'.join(f'<li>{_escape(note)}</li>' for note in scene['notes']) or '<li>None.</li>'


def _scene_json(scene):
    # Escaped so no string in the scene can close the <script> element it sits in.
    encoded = json.dumps(scene, separators=(',', ':'))

    return encoded.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')


def render_html(scene):
    subject = scene['subject']
    spawn = scene['spawn']
    subject_text = f'{subject["name"]} at {_format_point(subject["position"])}' if subject else None
    spawn_text = f'{spawn["name"]} at {_format_point(spawn["position"])}' if spawn else None
    replacements = {
        '%%TITLE%%': _escape(scene['title']),
        '%%LABEL%%': _escape(scene['label']),
        '%%DETAILS%%': _detail_rows(scene),
        '%%WAYPOINT_COUNT%%': str(len(scene['waypoints'])),
        '%%WAYPOINT_ROWS%%': _waypoint_rows(scene) or '<li class="empty">No waypoints.</li>',
        '%%OBJECT_COUNT%%': str(len(scene['shapes'])),
        '%%OBJECT_ROWS%%': _object_rows(scene),
        '%%SUBJECT%%': _escape(subject_text or 'not found'),
        '%%SPAWN%%': _escape(spawn_text or 'not found'),
        '%%NOTES%%': _note_rows(scene),
        '%%THREE_VERSION%%': THREE_VERSION,
        '%%SCENE_JSON%%': _scene_json(scene),
    }
    page = PAGE_TEMPLATE

    for marker, value in replacements.items():
        page = page.replace(marker, value)

    return page


def render_index(entries):
    rows = '\n'.join(
        f'<li><a href="{_escape(entry["file"])}">{_escape(entry["name"])}</a>'
        f'<span>{_escape(entry["label"])}</span>'
        f'<small>world {_escape(entry["world"])} · {entry["waypoints"]} waypoints · '
        f'{entry["objects"]} objects</small></li>'
        for entry in entries
    )

    return INDEX_TEMPLATE.replace('%%ROWS%%', rows)


def _relative(path):
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def build_page_for_world(
    title,
    world_path,
    waypoints_path,
    label='',
    subject_name=None,
    extra_details=None,
    models_directory=DEFAULT_MODELS_DIRECTORY,
):
    world_text = Path(world_path).read_text(encoding='utf-8')
    world = parse_world(world_text, subject_name, models_directory)
    notes = []
    waypoints = []

    if waypoints_path is not None and Path(waypoints_path).is_file():
        waypoints = load_waypoints(waypoints_path)
    elif waypoints_path is not None:
        notes.append(
            f'Waypoints file {_relative(waypoints_path)} does not exist; no mission drawn.',
        )

    details = {'world file': _relative(world_path)}
    details.update(extra_details or {})
    details['waypoints'] = _relative(waypoints_path) if waypoints_path else 'none'
    scene = build_scene(title, world, waypoints, label=label, details=details, notes=notes)

    return render_html(scene), scene


def build_page_for_scenario(name, catalog, repo_root=REPO_ROOT):
    if name not in catalog:
        raise KeyError(f"scenario '{name}' is not in the catalog ({', '.join(sorted(catalog))})")

    entry = catalog[name]
    extra_details = {
        key: value
        for key, value in entry.items()
        if key != 'label' and isinstance(value, str | int | float)
    }

    if _waypoints_key(entry) is None:
        extra_details['waypoints source'] = 'launch default (catalog entry names none)'

    return build_page_for_world(
        title=name,
        world_path=scenario_world_path(entry, repo_root),
        waypoints_path=scenario_waypoints_path(entry, repo_root),
        label=entry.get('label', ''),
        subject_name=scenario_subject_name(entry),
        extra_details=extra_details,
    )


def _write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='')


def _summary(path, scene):
    return f'{path}: {len(scene["shapes"])} objects, {len(scene["waypoints"])} waypoints'


def _parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--scenario', help='a scenario name from the catalog')
    target.add_argument(
        '--all',
        action='store_true',
        help='one page per catalog scenario plus index.html',
    )
    target.add_argument('--world', type=Path, help='a world template not (yet) in the catalog')
    parser.add_argument('--waypoints', type=Path, help='mission waypoints yaml, with --world')
    parser.add_argument(
        '--subject',
        help='actor or model to highlight, with --world (default: subject)',
    )
    parser.add_argument('--catalog', type=Path, default=DEFAULT_CATALOG)
    parser.add_argument('--out', type=Path, help='HTML file to write, with --scenario or --world')
    parser.add_argument('--out-dir', type=Path, help='directory to write, with --all')
    arguments = parser.parse_args(argv)
    if arguments.all and arguments.out_dir is None:
        parser.error('--all needs --out-dir')

    if not arguments.all and arguments.out is None:
        parser.error('--scenario and --world need --out')

    return arguments


def main(argv=None):
    arguments = _parse_arguments(argv)
    if arguments.world is not None:
        page, scene = build_page_for_world(
            title=arguments.world.name.split('.')[0],
            world_path=arguments.world,
            waypoints_path=arguments.waypoints,
            subject_name=arguments.subject,
        )
        _write(arguments.out, page)
        print(_summary(arguments.out, scene))

        return 0

    catalog = json.loads(arguments.catalog.read_text(encoding='utf-8'))

    if arguments.scenario is not None:
        try:
            page, scene = build_page_for_scenario(arguments.scenario, catalog)
        except KeyError as exception:
            print(exception.args[0], file=sys.stderr)

            return USAGE_EXIT_CODE

        _write(arguments.out, page)
        print(_summary(arguments.out, scene))

        return 0

    index_entries = []

    for name in catalog:
        page, scene = build_page_for_scenario(name, catalog)
        file_name = f'{name}.html'
        _write(arguments.out_dir / file_name, page)
        index_entries.append(
            {
                'name': name,
                'file': file_name,
                'label': catalog[name].get('label', ''),
                'world': catalog[name].get('world', ''),
                'waypoints': len(scene['waypoints']),
                'objects': len(scene['shapes']),
            },
        )
        print(_summary(arguments.out_dir / file_name, scene))

    _write(arguments.out_dir / 'index.html', render_index(index_entries))
    print(f'{arguments.out_dir / "index.html"}: {len(index_entries)} scenarios')

    return 0


THEME_CSS = """
:root {
  color-scheme: light dark;
  --page: #f4f3ef; --panel: #ffffff; --ink: #1d1f24; --muted: #5d6270; --rule: #dcdad3;
  --accent: #2b59c3; --badge-ink: #ffffff;
  --scene-bg: #eceae4; --grid-minor: #d3d0c7; --grid-major: #aaa69b; --tick: #6b6e78;
  --obstacle: #5a6b86; --obstacle-edge: #34405a; --placeholder: #c27a12; --person: #7b6fa8;
  --subject: #d1345b; --spawn: #138a5e; --path: #2b59c3; --waypoint: #2b59c3;
  --axis-x: #d0453b; --axis-y: #2f9a4a; --axis-z: #3569d6;
  --label-bg: rgba(255,255,255,0.88); --label-ink: #1d1f24;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --page: #121418; --panel: #1a1d23; --ink: #e8e9ec; --muted: #9aa0ad; --rule: #2c3038;
    --accent: #7aa2ff; --badge-ink: #0d1117;
    --scene-bg: #15181d; --grid-minor: #23272f; --grid-major: #3a404b; --tick: #8b92a0;
    --obstacle: #8ea3c7; --obstacle-edge: #b9c8e6; --placeholder: #f0a53a; --person: #b3a6e6;
    --subject: #ff5c86; --spawn: #3ed69a; --path: #7aa2ff; --waypoint: #7aa2ff;
    --axis-x: #ff6b5e; --axis-y: #5fd47c; --axis-z: #6f9bff;
    --label-bg: rgba(20,23,28,0.85); --label-ink: #e8e9ec;
  }
}
:root[data-theme="dark"] {
  --page: #121418; --panel: #1a1d23; --ink: #e8e9ec; --muted: #9aa0ad; --rule: #2c3038;
  --accent: #7aa2ff; --badge-ink: #0d1117;
  --scene-bg: #15181d; --grid-minor: #23272f; --grid-major: #3a404b; --tick: #8b92a0;
  --obstacle: #8ea3c7; --obstacle-edge: #b9c8e6; --placeholder: #f0a53a; --person: #b3a6e6;
  --subject: #ff5c86; --spawn: #3ed69a; --path: #7aa2ff; --waypoint: #7aa2ff;
  --axis-x: #ff6b5e; --axis-y: #5fd47c; --axis-z: #6f9bff;
  --label-bg: rgba(20,23,28,0.85); --label-ink: #e8e9ec;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--page); color: var(--ink);
  font: 14px/1.45 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
code, .mono { font-family: ui-monospace, "Cascadia Mono", "SF Mono", Consolas, monospace; font-size: 12px; font-variant-numeric: tabular-nums; }
a { color: var(--accent); }
"""

PAGE_TEMPLATE = (
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%%TITLE%% world preview</title>
<style>
"""
    + THEME_CSS
    + """
.app { display: grid; grid-template-columns: minmax(0, 1fr) 340px; grid-template-rows: auto minmax(0, 1fr); height: 100vh; }
header { grid-column: 1 / -1; display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap;
  padding: 12px 16px; border-bottom: 1px solid var(--rule); background: var(--panel); }
header h1 { margin: 0; font-size: 18px; letter-spacing: -0.01em; }
header .label { color: var(--muted); }
header .controls { margin-left: auto; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
button, .toggle { font: inherit; font-size: 13px; color: var(--ink); background: transparent;
  border: 1px solid var(--rule); border-radius: 6px; padding: 5px 10px; cursor: pointer;
  transition: border-color 120ms cubic-bezier(0.2, 0, 0, 1), background 120ms cubic-bezier(0.2, 0, 0, 1); }
button:hover, .toggle:hover { border-color: var(--accent); }
button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--badge-ink); }
button:focus-visible, .toggle:focus-within, a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.toggle { display: inline-flex; gap: 6px; align-items: center; }
#viewport { position: relative; min-height: 320px; background: var(--scene-bg); overflow: hidden; }
#viewport canvas { display: block; }
.label-layer { position: absolute; inset: 0; pointer-events: none; }
.tag { font-size: 11px; padding: 1px 6px; border-radius: 4px; background: var(--label-bg); color: var(--label-ink);
  white-space: nowrap; border: 1px solid var(--rule); }
.tag.waypoint { font-weight: 700; border-radius: 999px; background: var(--waypoint); color: var(--badge-ink); border: 0; min-width: 18px; text-align: center; }
.tag.subject { color: var(--subject); font-weight: 600; }
.tag.spawn { color: var(--spawn); font-weight: 600; }
.tag.placeholder { color: var(--placeholder); }
.tag.tick { background: transparent; border: 0; color: var(--tick); font-size: 10px; padding: 0; }
.tag.axis { font-weight: 700; background: transparent; border: 0; }
.hide-labels .tag:not(.waypoint):not(.axis) { display: none; }
#fallback { position: absolute; inset: 0; display: none; place-items: center; padding: 24px; text-align: center; color: var(--muted); }
aside { border-left: 1px solid var(--rule); background: var(--panel); overflow-y: auto; padding: 4px 16px 24px; }
aside h2 { font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 18px 0 8px; }
dl { margin: 0; display: grid; gap: 4px; } dl div { display: grid; grid-template-columns: 110px 1fr; gap: 8px; }
dt { color: var(--muted); } dd { margin: 0; overflow-wrap: anywhere; }
.legend { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
.legend li { display: flex; align-items: center; gap: 10px; }
.swatch { width: 16px; height: 16px; border-radius: 3px; flex: none; }
.swatch.obstacle { background: color-mix(in srgb, var(--obstacle) 40%, transparent); border: 1.5px solid var(--obstacle-edge); }
.swatch.placeholder { border: 1.5px dashed var(--placeholder); }
.swatch.subject { background: var(--subject); border-radius: 50%; }
.swatch.person { background: var(--person); border-radius: 50%; }
.swatch.spawn { width: 0; height: 0; border-radius: 0; border-left: 8px solid transparent; border-right: 8px solid transparent; border-bottom: 14px solid var(--spawn); }
.swatch.waypoint { background: var(--waypoint); border-radius: 50%; }
.swatch.path { height: 3px; background: var(--path); border-radius: 2px; }
.swatch.axes { background: linear-gradient(90deg, var(--axis-x) 33%, var(--axis-y) 33% 66%, var(--axis-z) 66%); height: 4px; }
.waypoints { list-style: none; margin: 0; padding: 0; display: grid; gap: 4px; }
.waypoint-row { display: flex; align-items: center; gap: 8px; }
.badge { display: inline-grid; place-items: center; min-width: 20px; height: 20px; border-radius: 999px; background: var(--waypoint); color: var(--badge-ink); font-size: 11px; font-weight: 700; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { text-align: left; padding: 4px 6px 4px 0; border-bottom: 1px solid var(--rule); vertical-align: top; }
th { color: var(--muted); font-weight: 500; }
tr.role-placeholder td:first-child { color: var(--placeholder); }
tr.role-subject td:first-child { color: var(--subject); }
.notes { padding-left: 18px; margin: 0; color: var(--muted); }
.hint { color: var(--muted); font-size: 12px; margin-top: 8px; }
summary { cursor: pointer; }
@media (max-width: 820px) {
  .app { grid-template-columns: 1fr; grid-template-rows: auto 60vh auto; height: auto; }
  aside { border-left: 0; border-top: 1px solid var(--rule); }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
<script type="importmap">
{"imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@%%THREE_VERSION%%/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@%%THREE_VERSION%%/examples/jsm/"
}}
</script>
</head>
<body>
<div class="app">
<header>
  <h1>%%TITLE%%</h1>
  <span class="label">%%LABEL%%</span>
  <div class="controls">
    <button type="button" id="view-toggle" aria-pressed="false" title="Toggle top-down view (T)">Top-down</button>
    <button type="button" id="view-reset" title="Reset the camera (R)">Reset view</button>
    <label class="toggle"><input type="checkbox" id="labels-toggle" checked> Labels</label>
    <button type="button" id="theme-toggle" title="Cycle theme: auto, light, dark">Theme: auto</button>
  </div>
</header>
<main id="viewport" aria-label="3D view of the world: drag to orbit, scroll to zoom, right-drag to pan">
  <div id="fallback">The 3D view needs WebGL and internet access to load three.js from cdn.jsdelivr.net.
  The panel lists every object and waypoint.</div>
</main>
<aside>
  <h2>Scenario</h2>
  <dl>
%%DETAILS%%
    <div><dt>subject</dt><dd>%%SUBJECT%%</dd></div>
    <div><dt>drone spawn</dt><dd>%%SPAWN%%</dd></div>
  </dl>
  <h2>Legend</h2>
  <ul class="legend">
    <li><span class="swatch obstacle"></span>Obstacle, drawn to size</li>
    <li><span class="swatch placeholder"></span>Placeholder: mesh or Fuel model, size unknown (1 m box)</li>
    <li><span class="swatch subject"></span>Subject (ring on the floor; dashed line = its walk)</li>
    <li><span class="swatch person"></span>Other actor</li>
    <li><span class="swatch spawn"></span>Drone spawn, pointing along its heading</li>
    <li><span class="swatch waypoint"></span>Mission waypoint, numbered in flight order</li>
    <li><span class="swatch path"></span>Mission route (spawn to first waypoint dashed)</li>
    <li><span class="swatch axes"></span>Axes: x east, y north, z up; grid 1 m, bold every 5 m</li>
  </ul>
  <p class="hint">Drag to orbit, scroll to zoom, right-drag to pan. T toggles top-down, R resets.</p>
  <h2>Waypoints (%%WAYPOINT_COUNT%%)</h2>
  <ol class="waypoints">
%%WAYPOINT_ROWS%%
  </ol>
  <h2>Objects (%%OBJECT_COUNT%%)</h2>
  <details>
    <summary>Show sizes and positions (metres)</summary>
    <table>
      <thead><tr><th>name</th><th>kind</th><th>size</th><th>centre</th></tr></thead>
      <tbody>
%%OBJECT_ROWS%%
      </tbody>
    </table>
  </details>
  <h2>Notes</h2>
  <ul class="notes">
%%NOTES%%
  </ul>
</aside>
</div>
<script type="application/json" id="scene-data">%%SCENE_JSON%%</script>
<script>
  setTimeout(function () {
    if (!window.__previewReady) { document.getElementById('fallback').style.display = 'grid'; }
  }, 6000);
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const data = JSON.parse(document.getElementById('scene-data').textContent);
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const viewport = document.getElementById('viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
viewport.appendChild(renderer.domElement);
const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.className = 'label-layer';
viewport.appendChild(labelRenderer.domElement);

const bounds = data.bounds;
const centre = new THREE.Vector3((bounds.min[0] + bounds.max[0]) / 2, (bounds.min[1] + bounds.max[1]) / 2, 0);
const span = Math.max(bounds.max[0] - bounds.min[0], bounds.max[1] - bounds.min[1], 6);

const perspective = new THREE.PerspectiveCamera(45, 1, 0.05, 5000);
const orbit = new OrbitControls(perspective, renderer.domElement);
orbit.enableDamping = true;
orbit.dampingFactor = 0.12;

const topDown = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 5000);
topDown.up.set(0, 1, 0);
const pan = new OrbitControls(topDown, renderer.domElement);
pan.enableRotate = false;
pan.screenSpacePanning = true;
pan.enabled = false;

let active = { camera: perspective, controls: orbit };

function resetView() {
  perspective.position.set(centre.x - span * 0.55, centre.y - span * 0.95, span * 0.75);
  orbit.target.set(centre.x, centre.y, 1);
  orbit.update();
  topDown.position.set(centre.x, centre.y, bounds.max[2] + 50);
  topDown.zoom = 1;
  pan.target.set(centre.x, centre.y, 0);
  pan.update();
  resize();
}

function resize() {
  const width = viewport.clientWidth;
  const height = viewport.clientHeight;
  renderer.setSize(width, height);
  labelRenderer.setSize(width, height);
  perspective.aspect = width / height;
  perspective.updateProjectionMatrix();
  const aspect = width / height;
  const half = span * 0.6;
  topDown.left = -half * Math.max(aspect, 1);
  topDown.right = half * Math.max(aspect, 1);
  topDown.top = half / Math.min(aspect, 1);
  topDown.bottom = -half / Math.min(aspect, 1);
  topDown.updateProjectionMatrix();
}

function setTopDown(enabled) {
  active = enabled ? { camera: topDown, controls: pan } : { camera: perspective, controls: orbit };
  orbit.enabled = !enabled;
  pan.enabled = enabled;
  document.getElementById('view-toggle').setAttribute('aria-pressed', String(enabled));
}

function token(name) {
  return new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim());
}

function tag(text, className, position) {
  const element = document.createElement('div');
  element.className = 'tag ' + className;
  element.textContent = text;
  const label = new CSS2DObject(element);
  label.position.set(position[0], position[1], position[2]);
  return label;
}

function lineSegments(points, color, opacity) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity }));
}

function rod(from, to, radius, material) {
  const direction = new THREE.Vector3().subVectors(to, from);
  const length = direction.length();
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, length, 12), material);
  mesh.position.copy(from).addScaledVector(direction, 0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction.normalize());
  return mesh;
}

function dashedLine(points, color) {
  const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineDashedMaterial({ color, dashSize: 0.25, gapSize: 0.18 }));
  line.computeLineDistances();
  return line;
}

function shapeGeometry(shape) {
  switch (shape.kind) {
    case 'box':
    case 'placeholder':
      return new THREE.BoxGeometry(shape.size[0], shape.size[1], shape.size[2]);
    case 'cylinder':
    case 'person':
      return new THREE.CylinderGeometry(shape.size[0], shape.size[0], shape.size[1], 32).rotateX(Math.PI / 2);
    case 'sphere':
      return new THREE.SphereGeometry(shape.size[0], 24, 16);
    case 'ellipsoid':
      return new THREE.SphereGeometry(1, 24, 16).scale(shape.size[0], shape.size[1], shape.size[2]);
  }
  return new THREE.BoxGeometry(1, 1, 1);
}

function buildGrid(group, colors) {
  const minor = [];
  const major = [];
  const [x0, y0] = bounds.min;
  const [x1, y1] = bounds.max;
  for (let x = x0; x <= x1; x++) {
    (x % 5 === 0 ? major : minor).push(new THREE.Vector3(x, y0, 0), new THREE.Vector3(x, y1, 0));
  }
  for (let y = y0; y <= y1; y++) {
    (y % 5 === 0 ? major : minor).push(new THREE.Vector3(x0, y, 0), new THREE.Vector3(x1, y, 0));
  }
  group.add(lineSegments(minor, colors.gridMinor, 1));
  group.add(lineSegments(major, colors.gridMajor, 1));
  for (let x = Math.ceil(x0 / 5) * 5; x <= x1; x += 5) group.add(tag(x + ' m', 'tick', [x, y0 - 0.6, 0]));
  for (let y = Math.ceil(y0 / 5) * 5; y <= y1; y += 5) group.add(tag(y + ' m', 'tick', [x0 - 0.9, y, 0]));
}

function buildAxes(group, colors) {
  const length = Math.max(1.5, Math.min(4, span / 8));
  const origin = new THREE.Vector3(0, 0, 0.01);
  const axes = [
    [new THREE.Vector3(1, 0, 0), colors.axisX, 'x east'],
    [new THREE.Vector3(0, 1, 0), colors.axisY, 'y north'],
    [new THREE.Vector3(0, 0, 1), colors.axisZ, 'z up'],
  ];
  for (const [direction, color, text] of axes) {
    group.add(new THREE.ArrowHelper(direction, origin, length, color, 0.35, 0.18));
    const label = tag(text, 'axis', direction.clone().multiplyScalar(length + 0.45).toArray());
    label.element.style.color = '#' + color.getHexString();
    group.add(label);
  }
}

function buildShapes(group, colors) {
  for (const shape of data.shapes) {
    const geometry = shapeGeometry(shape);
    const isPlaceholder = shape.role === 'placeholder';
    const color = isPlaceholder ? colors.placeholder : shape.role === 'subject' ? colors.subject
      : shape.role === 'person' ? colors.person : colors.obstacle;
    const holder = new THREE.Group();
    holder.position.set(...shape.position);
    if (shape.kind === 'person') holder.position.z = shape.position[2] < 2.5 ? shape.size[1] / 2 : shape.position[2];
    holder.quaternion.set(...shape.quaternion);
    holder.add(new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
      color, transparent: true, opacity: isPlaceholder ? 0.12 : 0.3, depthWrite: false,
      side: THREE.DoubleSide, roughness: 0.8,
    })));
    const edgeGeometry = new THREE.EdgesGeometry(geometry, 25);
    const edges = isPlaceholder
      ? new THREE.LineSegments(edgeGeometry, new THREE.LineDashedMaterial({ color, dashSize: 0.12, gapSize: 0.08 }))
      : new THREE.LineSegments(edgeGeometry, new THREE.LineBasicMaterial({ color: shape.role === 'obstacle' ? colors.obstacleEdge : color }));
    if (isPlaceholder) edges.computeLineDistances();
    holder.add(edges);
    group.add(holder);
  }
  for (const label of data.labels) {
    const shape = data.shapes.find((candidate) => candidate.model === label.text);
    group.add(tag(label.text, shape && shape.role === 'placeholder' ? 'placeholder' : '', label.position));
  }
}

function buildSubject(group, colors) {
  const subject = data.subject;
  if (!subject) return;
  const [x, y, z] = subject.position;
  const material = new THREE.MeshStandardMaterial({ color: colors.subject, roughness: 0.6 });
  if (subject.is_actor) {
    const base = z < 2.5 ? 0 : z - 0.9;
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.28, 1.4, 24).rotateX(Math.PI / 2), material);
    body.position.set(x, y, base + 0.7);
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.17, 20, 14), material);
    head.position.set(x, y, base + 1.6);
    group.add(body, head);
  }
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.55, 0.72, 48),
    new THREE.MeshBasicMaterial({ color: colors.subject, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }));
  ring.position.set(x, y, 0.02);
  group.add(ring);
  if (subject.path.length > 1) {
    group.add(dashedLine(subject.path.map((point) => new THREE.Vector3(point[0], point[1], 0.03)), colors.subject));
  }
  group.add(tag(subject.name, 'subject', [x, y, (z < 2.5 ? 0 : z - 0.9) + 2.05]));
}

function buildSpawn(group, colors) {
  const spawn = data.spawn;
  if (!spawn) return;
  const [x, y, z] = spawn.position;
  const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.28, 0.75, 3).rotateZ(-Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: colors.spawn, roughness: 0.5 }));
  arrow.position.set(x, y, Math.max(z, 0.2));
  arrow.rotation.z = spawn.yaw_radians;
  const pad = new THREE.Mesh(new THREE.RingGeometry(0.45, 0.58, 4, 1, Math.PI / 4),
    new THREE.MeshBasicMaterial({ color: colors.spawn, side: THREE.DoubleSide }));
  pad.position.set(x, y, 0.02);
  group.add(arrow, pad, tag(spawn.name + (spawn.assumed ? '' : ' (spawn)'), 'spawn', [x, y, Math.max(z, 0.2) + 0.7]));
}

function buildMission(group, colors) {
  const points = data.waypoints.map((point) => new THREE.Vector3(...point));
  if (!points.length) return;
  const material = new THREE.MeshStandardMaterial({ color: colors.path, roughness: 0.5 });
  const sphereMaterial = new THREE.MeshStandardMaterial({ color: colors.waypoint, roughness: 0.35, emissive: colors.waypoint, emissiveIntensity: 0.15 });
  const drops = [];
  points.forEach((point, index) => {
    const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.2, 24, 16), sphereMaterial);
    sphere.position.copy(point);
    group.add(sphere, tag(String(index + 1), 'waypoint', [point.x, point.y, point.z + 0.5]));
    drops.push(point.clone(), new THREE.Vector3(point.x, point.y, 0));
    if (index > 0) group.add(rod(points[index - 1], point, 0.045, material));
  });
  group.add(lineSegments(drops, colors.path, 0.35));
  if (data.spawn) {
    const start = new THREE.Vector3(...data.spawn.position);
    group.add(dashedLine([start, points[0]], colors.path));
  }
}

let world = null;
function build() {
  const colors = {
    background: token('--scene-bg'), gridMinor: token('--grid-minor'), gridMajor: token('--grid-major'),
    obstacle: token('--obstacle'), obstacleEdge: token('--obstacle-edge'), placeholder: token('--placeholder'),
    person: token('--person'), subject: token('--subject'), spawn: token('--spawn'), path: token('--path'),
    waypoint: token('--waypoint'), axisX: token('--axis-x'), axisY: token('--axis-y'), axisZ: token('--axis-z'),
  };
  if (world) {
    world.traverse((object) => { if (object.element) object.element.remove(); });
    scene.remove(world);
  }
  world = new THREE.Group();
  buildGrid(world, colors);
  buildAxes(world, colors);
  buildShapes(world, colors);
  buildSubject(world, colors);
  buildSpawn(world, colors);
  buildMission(world, colors);
  scene.background = colors.background;
  scene.add(world);
}

const scene = new THREE.Scene();
scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(-0.5, -1, 2);
scene.add(sun);
build();
resetView();

const themes = ['auto', 'light', 'dark'];
document.getElementById('theme-toggle').addEventListener('click', (event) => {
  const current = document.documentElement.dataset.theme || 'auto';
  const next = themes[(themes.indexOf(current) + 1) % themes.length];
  if (next === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = next;
  event.currentTarget.textContent = 'Theme: ' + next;
  build();
});
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', build);
document.getElementById('view-toggle').addEventListener('click', () => setTopDown(active.camera !== topDown));
document.getElementById('view-reset').addEventListener('click', resetView);
document.getElementById('labels-toggle').addEventListener('change', (event) => {
  viewport.classList.toggle('hide-labels', !event.currentTarget.checked);
});
window.addEventListener('keydown', (event) => {
  if (event.target.closest('input, textarea')) return;
  if (event.key === 't' || event.key === 'T') setTopDown(active.camera !== topDown);
  if (event.key === 'r' || event.key === 'R') resetView();
});
new ResizeObserver(resize).observe(viewport);

renderer.setAnimationLoop(() => {
  active.controls.update();
  renderer.render(scene, active.camera);
  labelRenderer.render(scene, active.camera);
});
window.__previewReady = true;
</script>
</body>
</html>
"""
)

INDEX_TEMPLATE = (
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CINE world previews</title>
<style>
"""
    + THEME_CSS
    + """
main { max-width: 760px; margin: 0 auto; padding: 32px 16px; }
h1 { font-size: 22px; margin: 0 0 4px; }
p { color: var(--muted); margin: 0 0 24px; }
ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 10px; }
li { display: grid; gap: 2px; padding: 12px 14px; background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; }
li a { font-weight: 600; font-size: 15px; text-decoration: none; }
li a:hover { text-decoration: underline; }
li a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
li small { color: var(--muted); }
</style>
</head>
<body>
<main>
<h1>CINE world previews</h1>
<p>One page per scenario in cine_gazebo/config/sim_scenarios.json. Written by tools/sim_world_preview.py.</p>
<ul>
%%ROWS%%
</ul>
</main>
</body>
</html>
"""
)


if __name__ == '__main__':
    sys.exit(main())
