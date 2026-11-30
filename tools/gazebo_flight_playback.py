#!/usr/bin/env python3
"""Replay a recorded sim flight in Gazebo and film it with Gazebo's camera video recorder.

    python3 tools/gazebo_flight_playback.py eval/runs/modal/<run>

Runs where `gz sim` (Harmonic) and its Python bindings are installed, such as WSL. It loads
the run's room world (record.json metadata.run.world_file) without the autopilot or wind,
puts a drone in it that carries the flight's onboard camera, and adds a chase camera and a
fixed overview camera. Physics stays paused: each video frame sets the drone and the chase
camera to the recorded true pose (eval/record.npz drone_true) at that frame's time, steps the
simulation one frame, and waits until every camera has rendered it. Each camera's
CameraVideoRecorder system writes one MP4 to eval/videos/<run>/ by default.

The drone is ardupilot_gazebo's iris_with_standoffs, which is not installed outside the sim
image. Copy it out once with:

    cid=$(docker create cine-gazebo-sim:dev)
    docker cp $cid:/opt/ardupilot_gazebo/models/iris_with_standoffs ~/.cache/cine_playback/
    docker rm $cid
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / 'cine_gazebo'))

from cine_gazebo.model_rendering import CameraSpec, render_camera_block  # noqa: E402
from cine_gazebo.scenario_catalog import RoomBounds, load_scenario  # noqa: E402

SCENARIO_CATALOG = REPO_ROOT / 'cine_gazebo' / 'config' / 'sim_scenarios.json'
MODELS_DIRECTORY = REPO_ROOT / 'cine_gazebo' / 'models'
DEFAULT_IRIS_CACHE = Path.home() / '.cache' / 'cine_playback'
DEFAULT_SENSING_CONFIG = REPO_ROOT.parent / 'CINE-Sensing' / 'cine_sensing_config' / 'config'
# CameraVideoRecorder encodes at a fixed 25 frames per simulated second, so rendering at the
# same rate gives every encoded frame its own render.
DEFAULT_FPS = 25
DRONE_MODEL_NAME = 'cine_iris'
CHASE_MODEL_NAME = 'playback_chase_camera'
OVERVIEW_MODEL_NAME = 'playback_overview_camera'
# The world systems a playback needs; the rest (IMU, NavSat, wind) only feed the autopilot.
KEPT_WORLD_SYSTEMS = (
    'gz::sim::systems::Physics',
    'gz::sim::systems::Sensors',
    'gz::sim::systems::UserCommands',
    'gz::sim::systems::SceneBroadcaster',
)
# model.sdf.template mounts the onboard camera this far ahead of the body origin.
ONBOARD_CAMERA_FORWARD_M = 0.10
VIDEO_BITRATE = 8_000_000


@dataclass(frozen=True)
class Flight:
    time: np.ndarray
    position: np.ndarray
    # Quaternions as x, y, z, w.
    orientation: np.ndarray


@dataclass(frozen=True)
class Pose:
    position: tuple[float, float, float]
    # x, y, z, w
    orientation: tuple[float, float, float, float]


@dataclass(frozen=True)
class FilmCamera:
    name: str
    model_name: str
    width: int
    height: int
    horizontal_fov: float

    @property
    def image_topic(self) -> str:
        return f'/playback/{self.name}/image'

    @property
    def record_service(self) -> str:
        return f'/playback/{self.name}/record_video'


CHASE_CAMERA = FilmCamera('chase', CHASE_MODEL_NAME, 1280, 720, math.radians(75.0))
OVERVIEW_CAMERA = FilmCamera('overview', OVERVIEW_MODEL_NAME, 1280, 720, math.radians(80.0))
ONBOARD_TOPIC = '/playback/onboard/image'
ONBOARD_RECORD_SERVICE = '/playback/onboard/record_video'


def load_flight(record_path: Path) -> Flight:
    record = np.load(record_path)

    return Flight(
        time=np.asarray(record['drone_true/time'], dtype=float),
        position=np.asarray(record['drone_true/position'], dtype=float),
        orientation=np.asarray(record['drone_true/orientation'], dtype=float),
    )


def frame_times(flight: Flight, fps: float) -> np.ndarray:
    frame_count = int(math.floor((flight.time[-1] - flight.time[0]) * fps)) + 1

    return flight.time[0] + np.arange(frame_count) / fps


def slerp(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
    start = start / np.linalg.norm(start)
    end = end / np.linalg.norm(end)
    dot = float(np.dot(start, end))
    if dot < 0.0:
        end = -end
        dot = -dot

    if dot > 0.9995:
        blended = start + fraction * (end - start)

        return blended / np.linalg.norm(blended)

    angle = math.acos(dot)

    start_weight = math.sin((1 - fraction) * angle) / math.sin(angle)
    end_weight = math.sin(fraction * angle) / math.sin(angle)

    return start_weight * start + end_weight * end


def sample_flight(flight: Flight, times: np.ndarray) -> list[Pose]:
    """The drone's pose at each time: positions linear, orientations by slerp, ends held."""

    poses = []

    for sample_time in times:
        upper = int(np.searchsorted(flight.time, sample_time))
        upper = min(max(upper, 1), len(flight.time) - 1)
        lower = upper - 1
        span = flight.time[upper] - flight.time[lower]
        fraction = 0.0 if span <= 0 else (sample_time - flight.time[lower]) / span
        fraction = min(max(fraction, 0.0), 1.0)
        position = flight.position[lower] + fraction * (
            flight.position[upper] - flight.position[lower]
        )
        orientation = slerp(flight.orientation[lower], flight.orientation[upper], fraction)
        poses.append(Pose(tuple(position.tolist()), tuple(orientation.tolist())))

    return poses


def yaw_of(orientation: tuple[float, float, float, float]) -> float:
    x, y, z, w = orientation

    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quaternion_from_yaw_pitch(yaw: float, pitch: float) -> tuple[float, float, float, float]:
    """Rotation by yaw about z, then pitch about the new y (positive pitch looks down)."""

    half_yaw, half_pitch = yaw / 2.0, pitch / 2.0

    return (
        -math.sin(half_yaw) * math.sin(half_pitch),
        math.cos(half_yaw) * math.sin(half_pitch),
        math.sin(half_yaw) * math.cos(half_pitch),
        math.cos(half_yaw) * math.cos(half_pitch),
    )


def look_at(eye: np.ndarray, target: np.ndarray) -> Pose:
    """A Gazebo camera pose at `eye` whose +x axis points at `target`, kept level."""

    direction = np.asarray(target, dtype=float) - np.asarray(eye, dtype=float)
    yaw = math.atan2(direction[1], direction[0])
    pitch = math.atan2(-direction[2], math.hypot(direction[0], direction[1]))

    return Pose(tuple(float(value) for value in eye), quaternion_from_yaw_pitch(yaw, pitch))


def shrink(room: RoomBounds, margin: float) -> RoomBounds:
    return RoomBounds(
        minimum=tuple(value + margin for value in room.minimum),
        maximum=tuple(value - margin for value in room.maximum),
    )


def chase_track(
    drone_poses: list[Pose],
    fps: float,
    room: RoomBounds | None,
    back_m: float = 2.4,
    up_m: float = 1.0,
    smoothing_s: float = 1.5,
    wall_margin_m: float = 0.3,
) -> list[Pose]:
    """A camera trailing the drone along its smoothed heading, kept inside the room."""

    blend = 1.0 - math.exp(-1.0 / (fps * smoothing_s))
    inside = None if room is None else shrink(room, wall_margin_m)
    heading = yaw_of(drone_poses[0].orientation)
    target = np.asarray(drone_poses[0].position)
    poses = []

    for pose in drone_poses:
        heading += blend * math.remainder(yaw_of(pose.orientation) - heading, math.tau)
        target = target + blend * (np.asarray(pose.position) - target)
        eye = target + np.array([-back_m * math.cos(heading), -back_m * math.sin(heading), up_m])

        if inside is not None:
            eye = np.clip(eye, inside.minimum, inside.maximum)

        poses.append(look_at(eye, np.asarray(pose.position)))

    return poses


def overview_pose(
    drone_poses: list[Pose],
    room: RoomBounds | None,
    camera: FilmCamera = OVERVIEW_CAMERA,
    wall_margin_m: float = 0.4,
) -> Pose:
    """A fixed camera high in the room corner that frames the whole flight."""

    positions = np.array([pose.position for pose in drone_poses])
    low, high = positions.min(axis=0), positions.max(axis=0)
    centre = (low + high) / 2.0
    half_extent = max(float(np.linalg.norm((high - low)[:2])) / 2.0, 1.0)
    fit_distance = 1.3 * half_extent / math.tan(camera.horizontal_fov / 2.0)

    if room is None:
        eye = centre + np.array([-fit_distance, -fit_distance, fit_distance]) / math.sqrt(3.0)

        return look_at(eye, centre)

    inside = shrink(room, wall_margin_m)
    corners = [
        np.array([x, y])
        for x in (inside.minimum[0], inside.maximum[0])
        for y in (inside.minimum[1], inside.maximum[1])
    ]
    corner = max(corners, key=lambda point: np.linalg.norm(point - centre[:2]))
    outward = (corner - centre[:2]) / np.linalg.norm(corner - centre[:2])
    horizontal = min(fit_distance * 0.85, float(np.linalg.norm(corner - centre[:2])))
    eye = np.array([*(centre[:2] + outward * horizontal), centre[2] + 0.55 * horizontal])
    eye = np.clip(eye, inside.minimum, inside.maximum)

    return look_at(eye, centre)


def pose_text(pose: Pose) -> str:
    x, y, z, w = pose.orientation
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    return ' '.join(f'{value:.6f}' for value in (*pose.position, roll, pitch, yaw))


def recorder_plugin_xml(service: str) -> str:
    return f"""<plugin filename="gz-sim-camera-video-recorder-system"
  name="gz::sim::systems::CameraVideoRecorder">
  <service>{service}</service>
  <use_sim_time>true</use_sim_time>
  <bitrate>{VIDEO_BITRATE}</bitrate>
</plugin>"""


def film_camera_sensor_xml(camera: FilmCamera, fps: float) -> str:
    return f"""<sensor name="{camera.name}" type="camera">
  <always_on>1</always_on>
  <update_rate>{fps}</update_rate>
  <topic>{camera.image_topic}</topic>
  <camera>
    <horizontal_fov>{camera.horizontal_fov!r}</horizontal_fov>
    <image>
      <width>{camera.width}</width>
      <height>{camera.height}</height>
      <format>R8G8B8</format>
    </image>
    <clip><near>0.05</near><far>200</far></clip>
  </camera>
  {recorder_plugin_xml(camera.record_service)}
</sensor>"""


def onboard_camera_sensor_xml(spec: CameraSpec, fps: float) -> str:
    return f"""<sensor name="onboard" type="camera">
  <pose>{ONBOARD_CAMERA_FORWARD_M} 0 0 0 0 0</pose>
  <always_on>1</always_on>
  <update_rate>{fps}</update_rate>
  <topic>{ONBOARD_TOPIC}</topic>
  {render_camera_block(spec)}
  {recorder_plugin_xml(ONBOARD_RECORD_SERVICE)}
</sensor>"""


def _parse_pose(text: str | None) -> np.ndarray:
    values = [float(value) for value in (text or '').split()] or [0.0] * 6

    return np.array(values + [0.0] * (6 - len(values)))


def _rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cos_r, sin_r = math.cos(roll), math.sin(roll)
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    about_x = np.array([[1, 0, 0], [0, cos_r, -sin_r], [0, sin_r, cos_r]])
    about_y = np.array([[cos_p, 0, sin_p], [0, 1, 0], [-sin_p, 0, cos_p]])
    about_z = np.array([[cos_y, -sin_y, 0], [sin_y, cos_y, 0], [0, 0, 1]])

    return about_z @ about_y @ about_x


def compose_pose(parent: np.ndarray, child: np.ndarray) -> np.ndarray:
    """Return SDF pose `child`, given in `parent`'s frame, in the frame `parent` is given in.

    Poses are x y z roll pitch yaw.
    """

    parent_rotation = _rotation(*parent[3:])
    rotation = parent_rotation @ _rotation(*child[3:])
    position = parent[:3] + parent_rotation @ child[:3]
    pitch = math.asin(max(-1.0, min(1.0, -rotation[2, 0])))
    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])

    return np.array([*position, roll, pitch, yaw])


def playback_drone_model_xml(iris_model_sdf: str, onboard_sensor_xml: str) -> str:
    """One link carrying every visual of the Iris model and the onboard camera; no collisions.

    Poses are set from outside each frame, so joints, rotors' physics, sensors and plugins
    would only get in the way.
    """

    iris_model = ElementTree.fromstring(iris_model_sdf).find('model')
    visuals = []

    for link in iris_model.findall('link'):
        link_pose = _parse_pose(link.findtext('pose'))

        for visual in link.findall('visual'):
            pose = compose_pose(link_pose, _parse_pose(visual.findtext('pose')))
            pose_element = visual.find('pose')
            if pose_element is None:
                pose_element = ElementTree.SubElement(visual, 'pose')

            pose_element.text = ' '.join(f'{value:.6f}' for value in pose)
            pose_element.attrib.pop('degrees', None)
            visual.set('name', f'{link.get("name")}_{visual.get("name")}')
            visuals.append(ElementTree.tostring(visual, encoding='unicode'))

    return f"""<model name="{DRONE_MODEL_NAME}">
  <pose>0 0 0.195 0 0 0</pose>
  <link name="base_link">
    <inertial><mass>1.5</mass></inertial>
    {''.join(visuals)}
    {onboard_sensor_xml}
  </link>
</model>"""


def camera_model_xml(camera: FilmCamera, pose: Pose, fps: float, static: bool) -> str:
    return f"""<model name="{camera.model_name}">
  <static>{str(static).lower()}</static>
  <pose>{pose_text(pose)}</pose>
  <link name="link">
    <inertial><mass>0.1</mass></inertial>
    {film_camera_sensor_xml(camera, fps)}
  </link>
</model>"""


def playback_world_sdf(world_template: str, extra_models_xml: list[str], fps: float) -> str:
    """The run's world with only the systems playback needs, no gravity and no autopilot drone."""

    root = ElementTree.fromstring(world_template.replace('{{wind}}', ''))
    world = root.find('world')
    for plugin in world.findall('plugin'):
        if plugin.get('name') not in KEPT_WORLD_SYSTEMS:
            world.remove(plugin)

    for include in world.findall('include'):
        if (
            include.findtext('name') == DRONE_MODEL_NAME
            or include.findtext('uri') == f'model://{DRONE_MODEL_NAME}'
        ):
            world.remove(include)

    for physics in world.findall('physics'):
        world.remove(physics)

    for gravity in world.findall('gravity'):
        world.remove(gravity)

    physics = ElementTree.Element('physics', {'name': 'playback', 'type': 'ignore'})
    ElementTree.SubElement(physics, 'max_step_size').text = repr(1.0 / fps)
    ElementTree.SubElement(physics, 'real_time_factor').text = '0'
    world.insert(0, physics)
    ElementTree.SubElement(world, 'gravity').text = '0 0 0'

    for model_xml in extra_models_xml:
        world.append(ElementTree.fromstring(model_xml))

    return '<?xml version="1.0" ?>\n' + ElementTree.tostring(root, encoding='unicode')


def onboard_camera_spec(sensing_config_directory: Path, fps: float) -> CameraSpec:
    """The flight camera's calibration, read the way gazebo_sim.launch.py reads it."""

    os.environ['CINE_SENSING_CONFIG_DIR'] = str(sensing_config_directory)
    os.environ['CINE_SENSING_PROFILE'] = 'gazebo'
    sys.path.insert(0, str(sensing_config_directory.parent))
    import cine_sensing_config
    from cine_gazebo.model_rendering import camera_spec_from_vins_camera

    return camera_spec_from_vins_camera(cine_sensing_config.load('vins_camera'), fps)


class GazeboPlayback:
    """Drives a paused `gz sim` server frame by frame through gz-transport."""

    def __init__(self, world_name: str, image_topics: list[str]):
        from gz.msgs10.image_pb2 import Image
        from gz.transport13 import Node

        self.node = Node()
        self.world_name = world_name
        self.latest_stamp = {topic: -1.0 for topic in image_topics}
        self.condition = threading.Condition()

        for topic in image_topics:
            self.node.subscribe(Image, topic, self._image_callback(topic))

    def _image_callback(self, topic):
        def on_image(message):
            stamp = message.header.stamp.sec + message.header.stamp.nsec * 1e-9

            with self.condition:
                self.latest_stamp[topic] = stamp
                self.condition.notify_all()

        return on_image

    def request(self, service, message, response_type, timeout_ms=5000):
        succeeded, response = self.node.request(
            service,
            message,
            type(message),
            response_type,
            timeout_ms,
        )
        if not succeeded:
            raise RuntimeError(f'gz service {service} did not answer')

        return response

    def wait_until_ready(self, record_services: list[str], timeout_s: float = 120.0):
        deadline = time.monotonic() + timeout_s
        needed = [
            f'/world/{self.world_name}/control',
            f'/world/{self.world_name}/set_pose_vector',
            *record_services,
        ]

        while time.monotonic() < deadline:
            available = set(self.node.service_list())
            if all(service in available for service in needed):
                return

            time.sleep(0.5)

        raise TimeoutError(f'Gazebo services never appeared: {needed}')

    def set_poses(self, named_poses: dict[str, Pose]):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_v_pb2 import Pose_V

        message = Pose_V()

        for name, pose in named_poses.items():
            entry = message.pose.add()
            entry.name = name
            entry.position.x, entry.position.y, entry.position.z = pose.position
            orientation = entry.orientation
            orientation.x, orientation.y, orientation.z, orientation.w = pose.orientation

        self.request(f'/world/{self.world_name}/set_pose_vector', message, Boolean)

    def step(self, steps: int = 1):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.world_control_pb2 import WorldControl

        self.request(
            f'/world/{self.world_name}/control',
            WorldControl(pause=True, multi_step=steps),
            Boolean,
        )

    def wait_for_images(self, stamp: float, timeout_s: float = 30.0):
        deadline = time.monotonic() + timeout_s

        with self.condition:
            while min(self.latest_stamp.values()) < stamp - 1e-6:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f'cameras never rendered sim time {stamp:.3f}: {self.latest_stamp}',
                    )

                self.condition.wait(remaining)

    def record(self, service: str, save_filename: Path | None):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.video_record_pb2 import VideoRecord

        if save_filename is None:
            message = VideoRecord(stop=True)
        else:
            message = VideoRecord(start=True, format='mp4', save_filename=str(save_filename))

        self.request(service, message, Boolean)


def _wait_for_file(path: Path, timeout_s: float = 120.0):
    deadline = time.monotonic() + timeout_s
    last_size = -1

    while time.monotonic() < deadline:
        if path.is_file() and path.stat().st_size == last_size and last_size > 0:
            return

        last_size = path.stat().st_size if path.is_file() else -1
        time.sleep(1.0)

    raise TimeoutError(f'{path} was never written')


def run_playback(arguments) -> list[Path]:
    run_directory = Path(arguments.run).resolve()
    metadata = json.loads((run_directory / 'eval' / 'record.json').read_text())['metadata']['run']
    flight = load_flight(run_directory / 'eval' / 'record.npz')
    scenario = load_scenario(SCENARIO_CATALOG, metadata['scenario'])
    fps = arguments.fps
    times = frame_times(flight, fps)

    if arguments.seconds:
        times = times[: int(arguments.seconds * fps)]

    drone_poses = sample_flight(flight, times)
    chase_poses = chase_track(drone_poses, fps, scenario.room)
    overview = overview_pose(drone_poses, scenario.room)

    iris_model_sdf = (arguments.iris_cache / 'iris_with_standoffs' / 'model.sdf').read_text()
    spec = onboard_camera_spec(arguments.sensing_config, fps)
    models = [
        playback_drone_model_xml(iris_model_sdf, onboard_camera_sensor_xml(spec, fps)),
        camera_model_xml(CHASE_CAMERA, chase_poses[0], fps, static=False),
        camera_model_xml(OVERVIEW_CAMERA, overview, fps, static=True),
    ]
    world_template = (REPO_ROOT / metadata['world_file']).read_text()
    world_name = (
        ElementTree.fromstring(world_template.replace('{{wind}}', '')).find('world').get('name')
    )
    output_directory = Path(
        arguments.out or REPO_ROOT / 'eval' / 'videos' / run_directory.name,
    ).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    work_directory = Path(tempfile.mkdtemp(prefix='cine_playback_'))
    world_path = work_directory / f'{world_name}_playback.sdf'
    world_path.write_text(playback_world_sdf(world_template, models, fps))

    environment = dict(os.environ)
    environment['GZ_SIM_RESOURCE_PATH'] = os.pathsep.join(
        [
            str(arguments.iris_cache),
            str(MODELS_DIRECTORY),
            environment.get('GZ_SIM_RESOURCE_PATH', ''),
        ],
    )

    if Path('/dev/dxg').exists():
        # Under WSL, headless Mesa otherwise falls back to llvmpipe on the CPU, about 4.6x slower
        # than rendering on the GPU through Mesa's Direct3D 12 driver.
        environment.setdefault('GALLIUM_DRIVER', 'd3d12')
        environment.setdefault('MESA_D3D12_DEFAULT_ADAPTER_NAME', 'NVIDIA')

    log_path = output_directory / 'gazebo.log'
    with open(log_path, 'w') as log_file:
        server = subprocess.Popen(
            ['gz', 'sim', '-s', '--headless-rendering', '-v', '3', str(world_path)],
            env=environment,
            # The recorder encodes to a temporary file in the working directory and renames
            # it to save_filename on stop, which fails across filesystems.
            cwd=output_directory,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

        try:
            videos = _film(world_name, drone_poses, chase_poses, times, fps, output_directory)
        finally:
            server.terminate()

            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()

            shutil.rmtree(work_directory, ignore_errors=True)

    return videos


def _film(world_name, drone_poses, chase_poses, times, fps, output_directory) -> list[Path]:
    topics = [ONBOARD_TOPIC, CHASE_CAMERA.image_topic, OVERVIEW_CAMERA.image_topic]
    recorders = {
        ONBOARD_RECORD_SERVICE: output_directory / 'onboard.mp4',
        CHASE_CAMERA.record_service: output_directory / 'chase.mp4',
        OVERVIEW_CAMERA.record_service: output_directory / 'overview.mp4',
    }
    for video in recorders.values():
        video.unlink(missing_ok=True)

    playback = GazeboPlayback(world_name, topics)
    playback.wait_until_ready(list(recorders))
    steps_taken = 0

    def advance():
        nonlocal steps_taken
        playback.step()
        steps_taken += 1
        # Half a frame of slack absorbs rounding in the stamp of a render due at this step.
        playback.wait_for_images((steps_taken - 0.5) / fps)

    playback.set_poses({DRONE_MODEL_NAME: drone_poses[0], CHASE_MODEL_NAME: chase_poses[0]})
    advance()

    for service, video in recorders.items():
        playback.record(service, video)

    started = time.monotonic()

    for index, (drone_pose, chase_pose) in enumerate(zip(drone_poses, chase_poses)):
        playback.set_poses({DRONE_MODEL_NAME: drone_pose, CHASE_MODEL_NAME: chase_pose})
        advance()

        if index % int(fps * 10) == 0:
            elapsed = time.monotonic() - started
            print(
                f'frame {index}/{len(times)} (flight {times[index] - times[0]:.1f} s)'
                f' {elapsed:.0f} s',
                flush=True,
            )

    for service in recorders:
        playback.record(service, None)

    for video in recorders.values():
        _wait_for_file(video)

    return list(recorders.values())


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('run', help='Run directory holding eval/record.npz and eval/record.json')
    parser.add_argument('--out', help='Output directory (default eval/videos/<run name>)')
    parser.add_argument('--fps', type=int, default=DEFAULT_FPS)
    parser.add_argument(
        '--seconds',
        type=float,
        help='Film only the first this many flight seconds',
    )
    parser.add_argument('--iris-cache', type=Path, default=DEFAULT_IRIS_CACHE)
    parser.add_argument('--sensing-config', type=Path, default=DEFAULT_SENSING_CONFIG)

    return parser.parse_args(argv)


def main(argv=None) -> int:
    for video in run_playback(parse_arguments(argv)):
        print(video)

    return 0


if __name__ == '__main__':
    sys.exit(main())
