"""The scenario catalog (config/sim_scenarios.json): what world, route, map and takeoff each run flies.

The launch reads one scenario by name, so a room and the numbers sized to fit it never mix.
"""

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SCENARIO = 'living_room'
REQUIRED_FIELDS = (
    'label',
    'world',
    'wind',
    'waypoints',
    'planner_map',
    'flight_bounds_min',
    'flight_bounds_max',
    'takeoff_altitude_m',
)
PLANNER_MAP_FIELDS = ('size_x', 'size_y', 'size_z', 'virtual_ceiling')
SUBJECT_FIELDS = ('class_id', 'radius_m', 'height_m')


@dataclass(frozen=True)
class PlannerMap:
    """ego-planner's occupancy map: centred on the spawn in x and y, from the floor up."""

    size_x: float
    size_y: float
    size_z: float
    # The height above which the planner treats the map as occupied.
    virtual_ceiling: float


@dataclass(frozen=True)
class RoomBounds:
    """The inside of the room's walls, floor and ceiling, in the world frame."""

    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]


@dataclass(frozen=True)
class SubjectSpec:
    """The one stationary object a scene is filmed around, as the detector and the scorer see it."""

    # The detector's class number for the object (homeobjects model: sofa 1, chair 2, potted plant 10).
    class_id: int
    # Scorer's upright cylinder: the largest circle inside the footprint, so filming isn't contact.
    radius_m: float
    height_m: float


@dataclass(frozen=True)
class Scenario:
    name: str
    label: str
    world: str
    wind: str
    # A file name under cine_gazebo's config/ directory.
    waypoints: str
    planner_map: PlannerMap
    # The box the cinematic waypoint generator keeps its targets inside.
    flight_bounds_min: tuple[float, float, float]
    flight_bounds_max: tuple[float, float, float]
    takeoff_altitude_m: float
    # Indoor scenarios only; without a subject the detector and scorer keep cine_config defaults.
    room: RoomBounds | None = None
    subject: SubjectSpec | None = None


def _triple(values) -> tuple[float, float, float]:
    return tuple(float(value) for value in values)


def _scenario(name: str, entry: dict) -> Scenario:
    missing = [field for field in REQUIRED_FIELDS if field not in entry]
    missing += [
        f'planner_map.{field}'
        for field in PLANNER_MAP_FIELDS
        if 'planner_map' in entry and field not in entry['planner_map']
    ]
    subject = entry.get('subject')
    if subject is not None:
        missing += [f'subject.{field}' for field in SUBJECT_FIELDS if field not in subject]

    if missing:
        raise ValueError(f"scenario '{name}' is missing {', '.join(missing)}")

    room = entry.get('room')

    return Scenario(
        name=name,
        label=str(entry['label']),
        world=str(entry['world']),
        wind=str(entry['wind']),
        waypoints=str(entry['waypoints']),
        planner_map=PlannerMap(
            **{field: float(entry['planner_map'][field]) for field in PLANNER_MAP_FIELDS},
        ),
        flight_bounds_min=_triple(entry['flight_bounds_min']),
        flight_bounds_max=_triple(entry['flight_bounds_max']),
        takeoff_altitude_m=float(entry['takeoff_altitude_m']),
        room=RoomBounds(_triple(room['minimum']), _triple(room['maximum'])) if room else None,
        subject=(
            SubjectSpec(
                class_id=int(subject['class_id']),
                radius_m=float(subject['radius_m']),
                height_m=float(subject['height_m']),
            )
            if subject
            else None
        ),
    )


def subject_size_parameters(scenario: Scenario) -> dict[str, float]:
    """The waypoint generator's subject-size parameters; empty keeps the generator's defaults."""

    if scenario.subject is None:
        return {}

    return {
        'subject_radius_m': scenario.subject.radius_m,
        'subject_height_m': scenario.subject.height_m,
    }


def load_catalog(path: Path) -> dict[str, Scenario]:
    entries = json.loads(Path(path).read_text(encoding='utf-8'))

    return {name: _scenario(name, entry) for name, entry in entries.items()}


def load_scenario(path: Path, name: str) -> Scenario:
    catalog = load_catalog(path)
    if name not in catalog:
        raise ValueError(f"No scenario '{name}'; choose one of {sorted(catalog)}")

    return catalog[name]


def resolve_world(scenario: Scenario, world_argument: str) -> str:
    """The world to load: the scenario's own, unless an explicit `world:=` names the same one."""

    if world_argument and world_argument != scenario.world:
        raise ValueError(
            f"world '{world_argument}' contradicts scenario '{scenario.name}': "
            f"scenario '{scenario.name}' flies '{scenario.world}'",
        )

    return scenario.world
