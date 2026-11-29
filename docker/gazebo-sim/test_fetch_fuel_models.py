import re
from pathlib import Path

from fetch_fuel_models import (
    FUEL_MODELS,
    FuelModel,
    archive_url,
    cache_directory,
    resolve_model_uris,
)

WORLDS_DIRECTORY = Path(__file__).resolve().parents[2] / 'cine_gazebo' / 'worlds'
MODELS_DIRECTORY = Path(__file__).resolve().parents[2] / 'cine_gazebo' / 'models'
FUEL_URI = re.compile(r'https://fuel\.gazebosim\.org/[^<]+')
# A vendored model points at single files of a cached Fuel model, in Gazebo's lowercase cache
# layout: .../1.0/<owner>/models/<name>/<version>/files/<path>.
FUEL_FILE_URI = re.compile(
    r'https://fuel\.gazebosim\.org/1\.0/([^/<]+)/models/([^/<]+)/(\d+)/files/',
)


def _world_uris():
    return {
        uri
        for world in WORLDS_DIRECTORY.glob('*.sdf*')
        for uri in FUEL_URI.findall(world.read_text(encoding='utf-8'))
    }


def _vendored_model_fuel_files():
    """(owner, name, version), lowercase, of each Fuel model a vendored model reads from."""

    return {
        (owner, name, int(version))
        for model_sdf in MODELS_DIRECTORY.glob('*/model.sdf')
        for owner, name, version in FUEL_FILE_URI.findall(model_sdf.read_text(encoding='utf-8'))
    }


def _lowercase_key(model):
    return (model.owner.lower(), model.name.lower(), model.version)


def test_pinned_models_cover_every_fuel_include_in_the_worlds():
    assert _world_uris() <= {model.uri for model in FUEL_MODELS}


def test_pinned_models_cover_every_fuel_file_a_vendored_model_reads():
    assert _vendored_model_fuel_files() <= {_lowercase_key(model) for model in FUEL_MODELS}


def test_every_pinned_model_is_read_by_a_world_or_a_vendored_model():
    world_uris = _world_uris()
    vendored_model_fuel_files = _vendored_model_fuel_files()
    unused = [
        model.name
        for model in FUEL_MODELS
        if model.uri not in world_uris and _lowercase_key(model) not in vendored_model_fuel_files
    ]

    assert unused == []


def test_cache_directory_follows_gazebo_lowercase_layout(tmp_path):
    model = FuelModel('OpenRobotics', 'Lake House', 3, 'unused')

    assert cache_directory(tmp_path, model) == (
        tmp_path / 'fuel.gazebosim.org' / 'openrobotics' / 'models' / 'lake house' / '3'
    )


def test_archive_url_escapes_spaces_in_the_model_name():
    model = FuelModel('OpenRobotics', 'Indoor lightmap', 3, 'unused')

    assert archive_url(model) == (
        'https://fuel.gazebosim.org/1.0/OpenRobotics/models/Indoor%20lightmap/3/'
        'Indoor%20lightmap.zip'
    )


def test_model_relative_uris_point_at_the_cached_fuel_files():
    model = FuelModel('OpenRobotics', 'Lake House', 3, 'unused')
    model_sdf = '<uri>model://Lake House/meshes/house.dae</uri>'

    assert resolve_model_uris(model_sdf, model) == (
        '<uri>https://fuel.gazebosim.org/1.0/openrobotics/models/lake house/3/files/'
        'meshes/house.dae</uri>'
    )
