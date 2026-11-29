"""Pairs each subject detection with the depth image and pose taken closest to it.

The detector publishes a box about 70 ms after its camera frame, and the cost node runs on
its own timer, so the newest depth and pose belong to a later moment than the box. Each
detection is handed out at most once, so a gap in detections yields no estimates rather
than repeats of the last box. All stamps are message header times, in seconds.
"""

from collections import deque
from dataclasses import dataclass

PAIRING_TOLERANCE_S = 0.1
DEPTH_HISTORY_LENGTH = 10
ODOMETRY_HISTORY_S = 1.0
PENDING_DETECTION_LENGTH = 10


@dataclass(frozen=True)
class PairedDetection:
    stamp_s: float
    detection: object
    depth_image: object
    odometry: object


def stamp_seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class StampedHistory:
    def __init__(self, max_length: int | None = None, max_span_s: float | None = None):
        self._entries: deque[tuple[float, object]] = deque(maxlen=max_length)
        self._max_span_s = max_span_s

    def add(self, stamp_s: float, value):
        # After a simulator reset the old entries look newer than every new one, so span
        # pruning would never remove them and they could pair once the clock catches up.
        if self._entries and stamp_s < self._entries[-1][0]:
            self._entries.clear()

        self._entries.append((stamp_s, value))

        if self._max_span_s is not None:
            while self._entries[0][0] < stamp_s - self._max_span_s:
                self._entries.popleft()

    def settled_closest(self, stamp_s: float, tolerance_s: float):
        """(settled, value) for the entry nearest stamp_s; settled None: none ever will be."""

        if not self._entries or self._entries[-1][0] < stamp_s:
            return False, None

        nearest_stamp_s, nearest_value = min(
            self._entries,
            key=lambda entry: abs(entry[0] - stamp_s),
        )
        if abs(nearest_stamp_s - stamp_s) > tolerance_s:
            return True, None

        return True, nearest_value


class DetectionPairer:
    def __init__(self, tolerance_s: float = PAIRING_TOLERANCE_S):
        self.tolerance_s = tolerance_s
        self._depth_images = StampedHistory(max_length=DEPTH_HISTORY_LENGTH)
        self._odometry = StampedHistory(max_span_s=ODOMETRY_HISTORY_S)
        self._pending: deque[tuple[float, object]] = deque(maxlen=PENDING_DETECTION_LENGTH)

    def add_depth_image(self, stamp_s: float, depth_image):
        self._depth_images.add(stamp_s, depth_image)

    def add_odometry(self, stamp_s: float, odometry):
        self._odometry.add(stamp_s, odometry)

    def add_detection(self, stamp_s: float, detection):
        self._pending.append((stamp_s, detection))

    def take_paired(self) -> PairedDetection | None:
        """Returns the newest detection that pairs now, dropping it and every older one."""

        for index in range(len(self._pending) - 1, -1, -1):
            stamp_s, detection = self._pending[index]
            depth_settled, depth_image = self._depth_images.settled_closest(
                stamp_s,
                self.tolerance_s,
            )
            odometry_settled, odometry = self._odometry.settled_closest(
                stamp_s,
                self.tolerance_s,
            )
            if depth_image is not None and odometry is not None:
                for _ in range(index + 1):
                    self._pending.popleft()

                return PairedDetection(stamp_s, detection, depth_image, odometry)

            if (depth_settled and depth_image is None) or (odometry_settled and odometry is None):
                del self._pending[index]

        return None
