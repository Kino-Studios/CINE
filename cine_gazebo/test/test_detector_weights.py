from pathlib import Path

from cine_gazebo.detector_weights import detector_weights_file

WEIGHTS_DIRECTORY = Path('/weights')


def share_directories(package_name):
    if package_name == 'cine_sensing_yolo':
        return '/install/cine_sensing_yolo/share/cine_sensing_yolo'

    raise LookupError(package_name)


def test_package_relative_weights_resolve_under_the_package_share_directory():
    weights_file = detector_weights_file(
        'cine_sensing_yolo/models/homeobjects_yolo11n_trained.pt',
        WEIGHTS_DIRECTORY,
        share_directories,
    )

    assert weights_file == Path(
        '/install/cine_sensing_yolo/share/cine_sensing_yolo/models/homeobjects_yolo11n_trained.pt',
    )


def test_bare_weights_name_is_looked_up_in_the_weights_directory():
    weights_file = detector_weights_file('yolo11n.pt', WEIGHTS_DIRECTORY, share_directories)

    assert weights_file == Path('/weights/yolo11n.pt')


def test_unknown_package_falls_back_to_the_weights_directory_where_it_is_missing():
    weights_file = detector_weights_file(
        'missing_package/models/weights.pt',
        WEIGHTS_DIRECTORY,
        share_directories,
    )

    assert weights_file == Path('/weights/missing_package/models/weights.pt')
