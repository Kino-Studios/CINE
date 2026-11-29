from types import SimpleNamespace

from cine_agent.cost_functions.detection_pairing import DetectionPairer, stamp_seconds


def test_old_detection_is_not_reprojected_on_later_ticks():
    pairer = DetectionPairer(tolerance_s=0.1)
    pairer.add_depth_image(1.0, 'depth at 1.0')
    pairer.add_odometry(1.0, 'pose at 1.0')
    pairer.add_detection(1.0, 'detection at 1.0')
    assert pairer.take_paired() is not None

    pairer.add_depth_image(1.1, 'depth at 1.1')
    pairer.add_odometry(1.1, 'pose at 1.1')

    assert pairer.take_paired() is None


def test_estimate_uses_depth_closest_to_detection_stamp():
    pairer = DetectionPairer(tolerance_s=0.1)
    pairer.add_depth_image(0.90, 'depth at 0.90')
    pairer.add_depth_image(1.00, 'depth at 1.00')
    pairer.add_depth_image(1.10, 'depth at 1.10')
    pairer.add_odometry(1.02, 'pose at 1.02')
    pairer.add_detection(1.02, 'detection at 1.02')

    paired = pairer.take_paired()

    assert paired.depth_image == 'depth at 1.00'


def test_estimate_uses_odometry_closest_to_detection_stamp():
    pairer = DetectionPairer(tolerance_s=0.1)
    pairer.add_depth_image(1.04, 'depth at 1.04')
    pairer.add_odometry(0.95, 'pose at 0.95')
    pairer.add_odometry(1.05, 'pose at 1.05')
    pairer.add_odometry(1.15, 'pose at 1.15')
    pairer.add_detection(1.04, 'detection at 1.04')

    paired = pairer.take_paired()

    assert paired.odometry == 'pose at 1.05'


def test_estimate_carries_the_detection_and_its_stamp():
    pairer = DetectionPairer(tolerance_s=0.1)
    pairer.add_depth_image(1.0, 'depth at 1.0')
    pairer.add_odometry(1.0, 'pose at 1.0')
    pairer.add_detection(1.0, 'detection at 1.0')

    paired = pairer.take_paired()

    assert (paired.stamp_s, paired.detection) == (1.0, 'detection at 1.0')


def test_no_estimate_when_depth_too_far_from_detection_time():
    pairer = DetectionPairer(tolerance_s=0.1)
    pairer.add_depth_image(0.8, 'depth at 0.8')
    pairer.add_depth_image(1.2, 'depth at 1.2')
    pairer.add_odometry(1.0, 'pose at 1.0')
    pairer.add_detection(1.0, 'detection at 1.0')

    assert pairer.take_paired() is None


def test_no_estimate_when_odometry_too_far_from_detection_time():
    pairer = DetectionPairer(tolerance_s=0.1)
    pairer.add_depth_image(1.0, 'depth at 1.0')
    pairer.add_odometry(0.7, 'pose at 0.7')
    pairer.add_odometry(1.3, 'pose at 1.3')
    pairer.add_detection(1.0, 'detection at 1.0')

    assert pairer.take_paired() is None


def test_detection_waits_for_a_depth_image_taken_after_it():
    pairer = DetectionPairer(tolerance_s=0.1)
    pairer.add_depth_image(0.95, 'depth at 0.95')
    pairer.add_odometry(1.0, 'pose at 1.0')
    pairer.add_detection(1.0, 'detection at 1.0')
    assert pairer.take_paired() is None

    pairer.add_depth_image(1.01, 'depth at 1.01')
    paired = pairer.take_paired()

    assert paired.depth_image == 'depth at 1.01'


def test_newest_pairable_detection_supersedes_older_ones():
    pairer = DetectionPairer(tolerance_s=0.1)
    pairer.add_depth_image(1.0, 'depth at 1.0')
    pairer.add_depth_image(1.1, 'depth at 1.1')
    pairer.add_odometry(1.0, 'pose at 1.0')
    pairer.add_odometry(1.1, 'pose at 1.1')
    pairer.add_detection(1.0, 'detection at 1.0')
    pairer.add_detection(1.1, 'detection at 1.1')

    assert pairer.take_paired().detection == 'detection at 1.1'
    assert pairer.take_paired() is None


def test_pose_older_than_the_odometry_history_is_forgotten():
    pairer = DetectionPairer(tolerance_s=0.1)
    pairer.add_depth_image(0.05, 'depth at 0.05')
    pairer.add_odometry(0.0, 'pose at 0.0')
    pairer.add_odometry(2.0, 'pose at 2.0')
    pairer.add_detection(0.05, 'detection at 0.05')

    assert pairer.take_paired() is None


def test_frames_from_before_a_clock_reset_are_never_paired():
    pairer = DetectionPairer(tolerance_s=0.1)
    pairer.add_depth_image(100.0, 'depth before reset')
    pairer.add_odometry(100.0, 'pose before reset')
    pairer.add_depth_image(5.0, 'depth after reset')
    pairer.add_odometry(5.0, 'pose after reset')
    pairer.add_depth_image(100.04, 'depth long after reset')
    pairer.add_odometry(100.04, 'pose long after reset')
    pairer.add_detection(100.0, 'detection long after reset')

    paired = pairer.take_paired()

    assert (paired.depth_image, paired.odometry) == (
        'depth long after reset',
        'pose long after reset',
    )


def test_stamp_seconds_adds_the_nanoseconds():
    assert stamp_seconds(SimpleNamespace(sec=3, nanosec=250_000_000)) == 3.25
