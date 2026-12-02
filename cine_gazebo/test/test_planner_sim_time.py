import ast
import re
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
GAZEBO_LAUNCH_FILE = REPOSITORY_ROOT / 'cine_gazebo' / 'launch' / 'gazebo_sim.launch.py'
PLANNER_DIRECTORY = REPOSITORY_ROOT / 'third_party' / 'ego_planner_swarm' / 'src' / 'planner'
PLANNER_LAUNCH_FILE = PLANNER_DIRECTORY / 'plan_manage' / 'launch' / 'advanced_param.launch.py'
REPLAN_STATE_MACHINE_FILE = PLANNER_DIRECTORY / 'plan_manage' / 'src' / 'ego_replan_fsm.cpp'
GRID_MAP_FILE = PLANNER_DIRECTORY / 'plan_env' / 'src' / 'grid_map.cpp'
TRAJECTORY_SERVER_FILE = PLANNER_DIRECTORY / 'plan_manage' / 'src' / 'traj_server.cpp'
CINEMATIC_RUN_LAUNCH_FILE = REPOSITORY_ROOT / 'cine_bringup' / 'launch' / 'cinematic_run.launch.py'


def _dictionary_value_sources_under(tree, name):
    return [
        ast.unparse(value)
        for dictionary in ast.walk(tree)
        if isinstance(dictionary, ast.Dict)
        for key, value in zip(dictionary.keys, dictionary.values, strict=True)
        if getattr(key, 'value', None) == name
    ]


def _dictionary_value_sources(launch_file, name):
    # The launch files import ROS, so their parameters are read from the source instead.
    return _dictionary_value_sources_under(ast.parse(launch_file.read_text()), name)


def _assigned_value(launch_file, variable_name):
    return next(
        node.value
        for node in ast.walk(ast.parse(launch_file.read_text()))
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == variable_name
    )


def _planner_sim_time(use_simulation, use_sim_time):
    """The use_sim_time the cinematic run hands the planner, given its own two arguments."""

    arguments = {'use_simulation': use_simulation, 'use_sim_time': use_sim_time}
    expression_pieces = _assigned_value(CINEMATIC_RUN_LAUNCH_FILE, 'planner_use_sim_time').args[0]
    expression = ''.join(
        arguments[piece.id] if isinstance(piece, ast.Name) else piece.value
        for piece in expression_pieces.elts
    )

    return eval(expression)


def test_gazebo_launch_sets_simulator_time_for_every_node_it_starts():
    tree = ast.parse(GAZEBO_LAUNCH_FILE.read_text())
    global_settings = [
        ast.unparse(call)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and getattr(call.func, 'id', None) == 'SetParameter'
    ]

    assert "SetParameter(name='use_sim_time', value=True)" in global_settings


def test_gazebo_launch_asks_the_cinematic_run_for_simulator_time():
    assert _dictionary_value_sources(GAZEBO_LAUNCH_FILE, 'use_sim_time').count("'true'") == 1


def test_cinematic_run_passes_its_resolved_sim_time_to_the_planner_launch():
    assert 'planner_use_sim_time' in _dictionary_value_sources(
        CINEMATIC_RUN_LAUNCH_FILE,
        'use_sim_time',
    )


def test_planner_gets_simulator_time_under_the_gazebo_launch_arguments():
    # The Gazebo launch passes use_simulation 'false' and use_sim_time 'true'.
    assert _planner_sim_time(use_simulation='false', use_sim_time='true') == 'true'


def test_trajectory_server_takes_use_sim_time_from_the_cinematic_run():
    trajectory_server_parameters = _assigned_value(CINEMATIC_RUN_LAUNCH_FILE, 'traj_server_params')

    assert _dictionary_value_sources_under(trajectory_server_parameters, 'use_sim_time') == [
        'use_sim_time',
    ]


def test_planner_node_takes_use_sim_time_from_its_launch_argument():
    assert _dictionary_value_sources(PLANNER_LAUNCH_FILE, 'use_sim_time') == ['use_sim_time']


def _timer_calls(source_file):
    return re.findall(r'\bnode_?->(create_\w*timer)\(', source_file.read_text())


def test_replan_state_machine_ticks_on_the_node_clock():
    # A wall timer ticks per wall second, so at a real-time factor of 0.3 the planner would
    # replan about three times as often per simulated second as at real time.
    assert _timer_calls(REPLAN_STATE_MACHINE_FILE) == ['create_timer', 'create_timer']


def test_grid_map_updates_on_the_node_clock():
    assert _timer_calls(GRID_MAP_FILE) == ['create_timer', 'create_timer']


def test_trajectory_server_commands_on_the_node_clock():
    assert _timer_calls(TRAJECTORY_SERVER_FILE) == ['create_timer']
