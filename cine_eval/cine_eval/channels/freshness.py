"""Freshness channel: how old each stream's data was when the scorer's bag received it."""

import numpy as np

from cine_eval.channels.result import OK, ChannelResult, unchecked
from cine_eval.record import DRONE_TRUE, FlightRecord
from cine_eval.settings import ScoringSettings

NAME = 'freshness'
HEADER = 'header'


def score_freshness(record: FlightRecord, settings: ScoringSettings) -> ChannelResult:
    header_streams = [s for s in record.streams.values() if s.stamp_source == HEADER]
    receipt_stamped = [s.name for s in record.streams.values() if s.stamp_source != HEADER]
    note = f'unchecked, stamped on receipt: {", ".join(receipt_stamped)}' if receipt_stamped else ''

    if not header_streams:
        return unchecked(NAME, '; '.join(['no header-stamped stream', note]).strip('; '))

    summary: dict[str, float] = {}
    worst_ages: list[float] = []
    counted_from_s = _takeoff_time(record, settings)

    for stream in header_streams:
        counted = stream.receive_time >= counted_from_s
        if not counted.any():
            continue

        age_s = stream.receive_time[counted] - stream.time[counted]
        summary[f'{stream.name}.median_age_s'] = float(np.median(age_s))
        summary[f'{stream.name}.max_age_s'] = float(age_s.max())
        worst_ages.append(float(age_s.max()))

    if not worst_ages:
        return unchecked(NAME, 'header-stamped streams are empty')

    summary['max_age_s'] = max(worst_ages)

    return ChannelResult(
        name=NAME,
        status=OK,
        reason=note,
        summary=summary,
        series={},
        clock_hz=0.0,
    )


def _takeoff_time(record: FlightRecord, settings: ScoringSettings) -> float:
    """Stamp of the first airborne true pose; -inf when the record cannot say.

    Ages before takeoff are left out: the stack is still starting up on the ground, and a
    detection queued behind that start-up says nothing about how stale data is in flight.
    """

    drone = record.streams.get(DRONE_TRUE)
    if drone is None or 'position' not in drone.fields:
        return -np.inf

    height_m = np.asarray(drone.fields['position'])[:, 2]
    airborne = np.flatnonzero(height_m > settings.airborne_height_m)

    return float(drone.time[airborne[0]]) if len(airborne) else -np.inf
