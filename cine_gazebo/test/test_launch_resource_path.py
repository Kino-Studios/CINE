"""gazebo_sim.launch.py puts the vendored room models on Gazebo's model search path."""

import ast
from pathlib import Path

LAUNCH_FILE = Path(__file__).resolve().parents[1] / 'launch' / 'gazebo_sim.launch.py'
INSTALLED_MODELS = "Path(get_package_share_directory('cine_gazebo')) / 'models'"


def _resource_path_prepends():
    """(line, value source) of each AppendEnvironmentVariable that prepends to the path."""

    tree = ast.parse(LAUNCH_FILE.read_text())

    return [
        (node.lineno, ast.unparse(node.args[1]))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, 'id', None) == 'AppendEnvironmentVariable'
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == 'GZ_SIM_RESOURCE_PATH'
        and any(
            keyword.arg == 'prepend' and getattr(keyword.value, 'value', None) is True
            for keyword in node.keywords
        )
    ]


def test_the_installed_models_folder_is_prepended_to_the_gazebo_resource_path():
    # The room worlds include their furniture as model://<name>, installed by setup.py under
    # share/cine_gazebo/models.
    values = [value for _, value in _resource_path_prepends()]

    assert f'str({INSTALLED_MODELS})' in values


def test_the_render_directory_still_comes_before_the_installed_models():
    # Each prepend goes to the front, so the later one wins. The render directory holds the
    # rendered cine_iris model.sdf; the installed models folder has only its template.
    line_by_value = {value: line for line, value in _resource_path_prepends()}

    assert line_by_value[f'str({INSTALLED_MODELS})'] < line_by_value['str(RENDER_DIRECTORY)']
