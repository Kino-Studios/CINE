"""A centripetal Catmull-Rom path through the route, and the carrot goal that moves along it.
The centripetal form (Yuksel, Schaefer and Keyser 2011) never cusps or loops inside a segment."""

import math
from typing import NamedTuple

import numpy

CENTRIPETAL_ALPHA = 0.5
_MIN_DENSE_SAMPLES_PER_SEGMENT = 64
_DENSE_SAMPLES_PER_SPACING = 4


class SmoothReferencePath(NamedTuple):
    points: numpy.ndarray
    arc_lengths_m: numpy.ndarray
    waypoint_arc_lengths_m: tuple[float, ...]
    waypoint_point_indices: tuple[int, ...]

    @property
    def length_m(self) -> float:
        return float(self.arc_lengths_m[-1])


def _knot_interval(start, end):
    return float(numpy.linalg.norm(end - start)) ** CENTRIPETAL_ALPHA


def _catmull_rom_segment(before, start, end, after, fractions):
    """Points of the centripetal spline from `start` to `end` (Barry-Goldman pyramid)."""

    knot_0 = 0.0
    knot_1 = knot_0 + _knot_interval(before, start)
    knot_2 = knot_1 + _knot_interval(start, end)
    knot_3 = knot_2 + _knot_interval(end, after)
    knot = (knot_1 + fractions * (knot_2 - knot_1))[:, None]

    first_a = ((knot_1 - knot) * before + (knot - knot_0) * start) / (knot_1 - knot_0)
    second_a = ((knot_2 - knot) * start + (knot - knot_1) * end) / (knot_2 - knot_1)
    third_a = ((knot_3 - knot) * end + (knot - knot_2) * after) / (knot_3 - knot_2)
    first_b = ((knot_2 - knot) * first_a + (knot - knot_0) * second_a) / (knot_2 - knot_0)
    second_b = ((knot_3 - knot) * second_a + (knot - knot_1) * third_a) / (knot_3 - knot_1)

    return ((knot_2 - knot) * first_b + (knot - knot_1) * second_b) / (knot_2 - knot_1)


def _cumulative_lengths(points):
    steps = numpy.linalg.norm(numpy.diff(points, axis=0), axis=1)

    return numpy.concatenate([[0.0], numpy.cumsum(steps)])


def _resampled_segment(before, start, end, after, spacing_m):
    chord_m = float(numpy.linalg.norm(end - start))
    dense_count = max(
        _MIN_DENSE_SAMPLES_PER_SEGMENT,
        int(math.ceil(_DENSE_SAMPLES_PER_SPACING * chord_m / spacing_m)),
    )
    fractions = numpy.linspace(0.0, 1.0, dense_count + 1)
    dense = _catmull_rom_segment(before, start, end, after, fractions)
    dense_lengths = _cumulative_lengths(dense)
    step_count = max(1, int(round(dense_lengths[-1] / spacing_m)))
    targets = numpy.linspace(0.0, dense_lengths[-1], step_count + 1)[1:]
    resampled = numpy.column_stack(
        [numpy.interp(targets, dense_lengths, dense[:, axis]) for axis in range(3)],
    )
    # The spline meets its waypoint only up to rounding; the path must pass through it exactly.
    resampled[-1] = end

    return resampled


def build_smooth_reference_path(waypoints, spacing_m=0.05, duplicate_tolerance_m=0.01):
    """The path through `waypoints`, sampled every ~`spacing_m`; a waypoint within
    `duplicate_tolerance_m` of the last one kept is skipped and shares that one's place."""

    kept = []
    kept_position_of_waypoint = []

    for waypoint in waypoints:
        point = numpy.asarray(waypoint, dtype=float)
        if not kept or numpy.linalg.norm(point - kept[-1]) > duplicate_tolerance_m:
            kept.append(point)

        kept_position_of_waypoint.append(len(kept) - 1)

    if not kept:
        raise ValueError('a reference path needs at least one waypoint')

    control = numpy.array(kept)
    if len(control) == 1:
        return SmoothReferencePath(
            points=control,
            arc_lengths_m=numpy.zeros(1),
            waypoint_arc_lengths_m=tuple(0.0 for _ in kept_position_of_waypoint),
            waypoint_point_indices=tuple(0 for _ in kept_position_of_waypoint),
        )

    # Mirrored end points give each end segment a tangent along its own chord.
    padded = numpy.vstack([2.0 * control[0] - control[1], control, 2.0 * control[-1] - control[-2]])
    pieces = [control[:1]]
    kept_point_indices = [0]

    for segment in range(len(control) - 1):
        before, start, end, after = padded[segment : segment + 4]
        piece = _resampled_segment(before, start, end, after, spacing_m)
        pieces.append(piece)
        kept_point_indices.append(kept_point_indices[-1] + len(piece))

    points = numpy.vstack(pieces)
    arc_lengths_m = _cumulative_lengths(points)
    waypoint_point_indices = tuple(
        kept_point_indices[position] for position in kept_position_of_waypoint
    )

    return SmoothReferencePath(
        points=points,
        arc_lengths_m=arc_lengths_m,
        waypoint_arc_lengths_m=tuple(
            float(arc_lengths_m[index]) for index in waypoint_point_indices
        ),
        waypoint_point_indices=waypoint_point_indices,
    )


def point_at_arc_length(path, arc_length_m):
    """The path point `arc_length_m` along it, clamped to the path's ends."""

    if len(path.points) == 1:
        return tuple(float(coordinate) for coordinate in path.points[0])

    arc_length_m = min(max(float(arc_length_m), 0.0), path.length_m)
    index = int(numpy.searchsorted(path.arc_lengths_m, arc_length_m, side='right')) - 1
    index = min(max(index, 0), len(path.points) - 2)
    span_m = path.arc_lengths_m[index + 1] - path.arc_lengths_m[index]
    fraction = 0.0 if span_m <= 0.0 else (arc_length_m - path.arc_lengths_m[index]) / span_m
    point = path.points[index] + fraction * (path.points[index + 1] - path.points[index])

    return tuple(float(coordinate) for coordinate in point)


def project_progress(path, position, from_arc_length_m, window_m):
    """Arc length of the path point nearest `position`, searched from `from_arc_length_m` up to
    `window_m` ahead only, so progress never moves back nor jumps to another leg of the route."""

    start_m = min(max(float(from_arc_length_m), 0.0), path.length_m)

    if len(path.points) == 1:
        return start_m

    end_m = min(path.length_m, start_m + max(0.0, float(window_m)))
    # A search starting at the path's end begins on its last segment, not past it.
    first = min(
        len(path.points) - 2,
        max(0, int(numpy.searchsorted(path.arc_lengths_m, start_m, side='right')) - 1),
    )
    last = min(
        len(path.points) - 1,
        int(numpy.searchsorted(path.arc_lengths_m, end_m, side='left')),
    )
    position = numpy.asarray(position, dtype=float)
    best_arc_length_m = start_m
    best_distance_m = math.inf

    for index in range(first, max(first + 1, last)):
        segment_start = path.points[index]
        segment = path.points[index + 1] - segment_start
        span_m = path.arc_lengths_m[index + 1] - path.arc_lengths_m[index]
        length_squared = float(segment @ segment)
        fraction = 0.0

        if length_squared > 0.0:
            along = float((position - segment_start) @ segment) / length_squared
            fraction = min(1.0, max(0.0, along))

        arc_length_m = min(max(path.arc_lengths_m[index] + fraction * span_m, start_m), end_m)
        fraction = 0.0 if span_m <= 0.0 else (arc_length_m - path.arc_lengths_m[index]) / span_m
        distance_m = float(numpy.linalg.norm(position - (segment_start + fraction * segment)))
        if distance_m < best_distance_m:
            best_distance_m = distance_m
            best_arc_length_m = float(arc_length_m)

    return best_arc_length_m


def carrot_arc_length(path_length_m, progress_m, lookahead_m, next_waypoint_arc_length_m):
    """Where the carrot goes: `lookahead_m` ahead of the drone, but never more than that past
    the next waypoint not yet reached, nor past the path's end."""

    return min(
        progress_m + lookahead_m,
        next_waypoint_arc_length_m + lookahead_m,
        path_length_m,
    )


def carrot_due(carrot_arc_length_m, published_arc_length_m, progress_m, step_m, idle_guard_m):
    """Whether to resend the carrot, which replans: once it has moved a full step, or moved at
    all once the drone is within `idle_guard_m` of the old goal, before the planner idles there."""

    if published_arc_length_m is None:
        return True

    advance_m = carrot_arc_length_m - published_arc_length_m
    if advance_m >= step_m - 1e-9:
        return True

    return advance_m > 1e-6 and published_arc_length_m - progress_m <= idle_guard_m
