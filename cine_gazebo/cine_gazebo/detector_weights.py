from pathlib import Path, PurePosixPath


def detector_weights_file(model_path_text, weights_directory, share_directory_lookup):
    """The file the detector loads for the profile's MODEL_PATH.

    `<package>/<path>` resolves under that package's share directory without importing
    cine_sensing_config (it loads every config); other names sit in the weights directory.
    """

    package_name, *remaining_segments = PurePosixPath(model_path_text).parts
    if remaining_segments:
        try:
            return Path(share_directory_lookup(package_name), *remaining_segments)
        except LookupError:
            pass

    return weights_directory / model_path_text
