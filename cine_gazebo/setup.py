import os
from glob import glob

from setuptools import setup

package_name = 'cine_gazebo'
share_directory = os.path.join('share', package_name)
# Built from templates by the launch file and installed file by file below.
DRONE_MODELS = ('cine_iris', 'cine_source_one')


def room_model_files():
    """(install directory, files) for every file of the room worlds' vendored models."""

    entries = []

    for directory, subdirectories, file_names in os.walk('models'):
        subdirectories.sort()

        if directory == 'models':
            subdirectories[:] = [name for name in subdirectories if name not in DRONE_MODELS]
            continue

        if file_names:
            entries.append(
                (
                    os.path.join(share_directory, directory),
                    sorted(os.path.join(directory, name) for name in file_names),
                ),
            )

    return entries


setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        (share_directory, ['package.xml']),
        (os.path.join(share_directory, 'launch'), glob('launch/*.launch.py')),
        (os.path.join(share_directory, 'worlds'), glob('worlds/*.sdf.template')),
        (os.path.join(share_directory, 'models'), ['models/ATTRIBUTION.md']),
        (os.path.join(share_directory, 'models', 'cine_iris'), glob('models/cine_iris/*')),
        (
            os.path.join(share_directory, 'models', 'cine_source_one'),
            ['models/cine_source_one/model.config', 'models/cine_source_one/model.sdf.template'],
        ),
        (
            os.path.join(share_directory, 'models', 'cine_source_one', 'meshes'),
            glob('models/cine_source_one/meshes/*'),
        ),
        *room_model_files(),
        (os.path.join(share_directory, 'config'), glob('config/*.yaml')),
        (os.path.join(share_directory, 'config'), glob('config/*.json')),
        (os.path.join(share_directory, 'config', 'ardupilot'), glob('config/ardupilot/*.parm')),
    ],
    install_requires=['setuptools'],
    entry_points={
        'console_scripts': [
            'subject_pose_publisher = cine_gazebo.subject_pose_publisher:main',
            'sitl_flight_starter = cine_gazebo.sitl_flight_starter:main',
            'odometry_relay = cine_gazebo.odometry_relay:main',
            'glare_meter = cine_gazebo.glare_meter:main',
            'light_vector_publisher = cine_gazebo.light_vector_publisher:main',
        ],
    },
    zip_safe=True,
    maintainer='fishnos',
    maintainer_email='fishnos@users.noreply.github.com',
    description=(
        "Gazebo world, drone model with the Pi camera's lens, and Gazebo-to-ROS bridges for "
        'flying the CINE stack against ArduPilot SITL.'
    ),
    license='GPL-3.0-only',
    extras_require={'test': ['pytest']},
)
