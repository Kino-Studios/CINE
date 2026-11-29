"""Download the pinned Gazebo Fuel models the worlds read into a Fuel cache directory.

Run while building the gazebo-sim image, with the same directory in GZ_FUEL_CACHE_PATH:
    python3 /opt/cine/fetch_fuel_models.py --cache-dir /opt/gz-fuel
Gazebo then finds every model in the cache, so a run never downloads one while the world
loads (living_room alone is about 375 MB). Models already present are skipped.
"""

import argparse
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import NamedTuple

from fetch_weights import verify_sha256

FUEL_HOST = 'fuel.gazebosim.org'


class FuelModel(NamedTuple):
    owner: str
    name: str
    version: int
    archive_sha256: str

    @property
    def uri(self):
        return f'https://{FUEL_HOST}/1.0/{self.owner}/models/{self.name}/{self.version}'


FUEL_MODELS = (
    FuelModel(
        'OpenRobotics',
        'Depot',
        6,
        '760ac4a94293a39aaf878243e927608bebdea006ea97e55d95264007548f07de',
    ),
    FuelModel(
        'OpenRobotics',
        'Dining Table',
        1,
        'b7628c4d82d9d6c8ae00ac13dc1238946923d407b7bf0d610075c385460ab49d',
    ),
    # No world includes it any more; cine_gazebo/models/office_building reads its textures
    # from this cached copy.
    FuelModel(
        'OpenRobotics',
        'Indoor lightmap',
        3,
        '606c8d813fd427b4dafeac0247c460427fdc8fedd92b4c03c9b9f57276f80a60',
    ),
    FuelModel(
        'OpenRobotics',
        'Lake House',
        3,
        '9ee9525e1b5abeb83707ffc8dafc34b7c7fff289383f211a2d9889068efa38b7',
    ),
    FuelModel(
        'OpenRobotics',
        'Oven',
        1,
        'b583b3c604a64f85f2aa5cea19e3f04dc9aeb08eec2e3c97bf29a44040b60a70',
    ),
    FuelModel(
        'OpenRobotics',
        'Refrigerator',
        1,
        '00e62c577c1aad6cdb9e08d820cabdbed976d5d65cc9ca963cc9b7890a0ffbf8',
    ),
    FuelModel(
        'OpenRobotics',
        'WoodenChair',
        1,
        '7faf141ce9b8d0cbc4419ae8b233a0175867edbba073a2ea95eddddf7ff50212',
    ),
)


def archive_url(model):
    owner = urllib.parse.quote(model.owner)
    name = urllib.parse.quote(model.name)

    return f'https://{FUEL_HOST}/1.0/{owner}/models/{name}/{model.version}/{name}.zip'


def cache_directory(cache_root, model):
    # Gazebo's Fuel client lowercases owner and name when it looks a model up in its cache.
    owner = model.owner.lower()
    name = model.name.lower()

    return cache_root / FUEL_HOST / owner / 'models' / name / str(model.version)


def resolve_model_uris(model_sdf, model):
    # Gazebo's own Fuel download makes the same rewrite while unpacking; without it the
    # model's meshes and materials under model://<name>/ do not resolve from the cache.
    owner = model.owner.lower()
    name = model.name.lower()
    files_url = f'https://{FUEL_HOST}/1.0/{owner}/models/{name}/{model.version}/files/'

    return model_sdf.replace(f'model://{model.name}/', files_url)


def fetch_model(cache_root, model):
    destination = cache_directory(cache_root, model)
    if (destination / 'model.config').exists():
        print(f'{model.uri} already cached')

        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    url = archive_url(model)
    print(f'Downloading {url}')

    # Unpacked beside the destination and renamed, so an interrupted download never leaves
    # a half-filled model where Gazebo would trust it.
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        archive = Path(staging) / 'model.zip'
        with urllib.request.urlopen(url) as response, open(archive, 'wb') as file_handle:
            shutil.copyfileobj(response, file_handle)

        if not verify_sha256(archive, model.archive_sha256):
            raise RuntimeError(f'{url} does not match sha256 {model.archive_sha256}')

        unpacked = Path(staging) / 'model'

        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(unpacked)

        if not (unpacked / 'model.config').exists():
            raise RuntimeError(f'{url} has no model.config at its root')

        model_sdf = unpacked / 'model.sdf'
        resolved = resolve_model_uris(model_sdf.read_text(encoding='utf-8'), model)
        model_sdf.write_text(resolved, encoding='utf-8')

        unpacked.replace(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--cache-dir', type=Path, required=True)
    arguments = parser.parse_args(argv)

    for model in FUEL_MODELS:
        fetch_model(arguments.cache_dir, model)

    return 0


if __name__ == '__main__':
    sys.exit(main())
