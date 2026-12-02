"""default_max_vel, the cruise speed cap, reaches every node that caps speed outside filming."""

import ast
from pathlib import Path

LAUNCH_FILE = Path(__file__).resolve().parents[1] / 'launch' / 'cinematic_run.launch.py'


def _node_parameters_source(node_name):
    node = next(
        call
        for call in ast.walk(ast.parse(LAUNCH_FILE.read_text()))
        if isinstance(call, ast.Call)
        and getattr(call.func, 'id', None) == 'Node'
        and any(
            keyword.arg == 'name' and getattr(keyword.value, 'value', None) == node_name
            for keyword in call.keywords
        )
    )

    return ast.unparse(
        next(keyword.value for keyword in node.keywords if keyword.arg == 'parameters'),
    )


def test_the_cinematic_bspline_filter_caps_cruise_at_default_max_vel():
    assert "{'default_max_vel': default_max_vel}" in _node_parameters_source(
        'cinematic_bspline_filter',
    )
