"""The Poly Haven, procedural and derived models the room worlds include from cine_gazebo/models."""

import os
import re
import runpy
from pathlib import Path

import pytest
import setuptools

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIRECTORY = PACKAGE_ROOT / 'models'
ATTRIBUTION_FILE = MODELS_DIRECTORY / 'ATTRIBUTION.md'
# Built from templates by gazebo_sim.launch.py, and credited in their own ATTRIBUTION sections.
DRONE_MODELS = {'cine_iris', 'cine_source_one'}
# Texture files shared by several procedural office models; a folder of images, not a model.
SHARED_TEXTURES = 'office_textures'
MODEL_URI = re.compile(r'model://([^/<\s]+)/([^<\s]+)')


def _vendored_models():
    return sorted(
        directory.name
        for directory in MODELS_DIRECTORY.iterdir()
        if directory.is_dir() and directory.name not in DRONE_MODELS
    )


def _model_files(name):
    return [path for path in (MODELS_DIRECTORY / name).rglob('*') if path.is_file()]


@pytest.mark.parametrize('name', [name for name in _vendored_models() if name != SHARED_TEXTURES])
def test_a_vendored_model_has_a_config_and_an_sdf_of_its_own_name(name):
    sdf_text = (MODELS_DIRECTORY / name / 'model.sdf').read_text()
    has_config = (MODELS_DIRECTORY / name / 'model.config').is_file()

    assert (has_config, f'<model name="{name}"' in sdf_text) == (True, True)


@pytest.mark.parametrize('name', [name for name in _vendored_models() if name != SHARED_TEXTURES])
def test_every_file_a_vendored_model_references_is_in_the_repository(name):
    sdf_text = (MODELS_DIRECTORY / name / 'model.sdf').read_text()

    missing = [
        f'model://{folder}/{relative}'
        for folder, relative in MODEL_URI.findall(sdf_text)
        if not (MODELS_DIRECTORY / folder / relative).is_file()
    ]

    assert missing == []


@pytest.mark.parametrize('name', _vendored_models())
def test_no_vendored_model_points_at_a_file_on_the_machine_that_built_it(name):
    leaked = [
        path.name
        for path in _model_files(name)
        if path.suffix in {'.sdf', '.config', '.gltf', '.dae', '.mtl', '.obj'}
        and re.search(r'file://|/mnt/|/home/|[A-Za-z]:\\\\', path.read_text(errors='ignore'))
    ]

    assert leaked == []


@pytest.mark.parametrize('name', _vendored_models())
def test_every_vendored_model_is_credited(name):
    assert f'`{name}`' in ATTRIBUTION_FILE.read_text()


def _source_by_installed_path(monkeypatch):
    """Each file setup.py installs, keyed by its install path, valued by its source path."""

    captured = {}
    monkeypatch.setattr(setuptools, 'setup', lambda **arguments: captured.update(arguments))
    monkeypatch.chdir(PACKAGE_ROOT)
    runpy.run_path(str(PACKAGE_ROOT / 'setup.py'), run_name='__main__')

    return {
        os.path.normpath(os.path.join(destination, os.path.basename(source))): (
            os.path.normpath(source)
        )
        for destination, sources in captured['data_files']
        for source in sources
    }


def test_the_package_installs_every_vendored_model_file_at_its_own_path(monkeypatch):
    source_by_installed = _source_by_installed_path(monkeypatch)
    relative_paths = [
        path.relative_to(PACKAGE_ROOT) for name in _vendored_models() for path in _model_files(name)
    ]
    expected = {
        os.path.normpath(os.path.join('share', 'cine_gazebo', relative)): os.path.normpath(relative)
        for relative in relative_paths
    }

    missing = sorted(
        installed
        for installed, source in expected.items()
        if source_by_installed.get(installed) != source
    )

    assert missing == []
