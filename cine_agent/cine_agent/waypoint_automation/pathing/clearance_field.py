import math

import numpy

VOXEL_SIZE_M = 0.1
RAY_STEP_M = VOXEL_SIZE_M / 2.0
SEARCH_CELL_SIZE_M = 0.5
COARSE_CELL_SIZE_M = 2.0
PRUNE_PAIR_BUDGET = 2_000_000
QUERY_CHUNK_SIZE = 128
RAY_CHUNK_SIZE = 2000

_COORDINATE_BITS = 21
_COORDINATE_OFFSET = 1 << (_COORDINATE_BITS - 1)
_NEIGHBOR_OFFSETS = numpy.array(
    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=numpy.int64,
)


def _pack_cells(cells):
    """One integer per (x, y, z) cell index, so a cell is found with a sorted search."""

    shifted = cells + _COORDINATE_OFFSET

    return (
        (shifted[..., 0] << (2 * _COORDINATE_BITS))
        | (shifted[..., 1] << _COORDINATE_BITS)
        | shifted[..., 2]
    )


def _cells_of(points, cell_size_m):
    return numpy.floor(points / cell_size_m).astype(numpy.int64)


def _box_squared_distance(queries, low, high):
    outside = numpy.maximum(numpy.maximum(low - queries, queries - high), 0.0)

    return numpy.einsum('...d,...d->...', outside, outside)


def _surviving_pairs(queries, low, high, representative):
    """(query, box) pairs, for every query against every box, that can hold the nearest point."""

    lower_bound = _box_squared_distance(queries, low, high)
    to_representative = queries - representative
    upper_bound = numpy.einsum('qcd,qcd->qc', to_representative, to_representative).min(axis=1)

    return numpy.nonzero(lower_bound <= upper_bound[:, None])


def _prune_pairs(queries, pair_queries, pair_boxes, low, high, representative):
    """Keep (query, box) pairs whose box bound is within the query's best real-point distance."""

    lower_bound = _box_squared_distance(queries[pair_queries], low[pair_boxes], high[pair_boxes])
    to_representative = queries[pair_queries] - representative[pair_boxes]
    real_distance = numpy.einsum('ij,ij->i', to_representative, to_representative)
    query_starts = numpy.searchsorted(pair_queries, numpy.arange(len(queries)))
    upper_bound = numpy.minimum.reduceat(real_distance, query_starts)
    keep = lower_bound <= upper_bound[pair_queries]

    return pair_queries[keep], pair_boxes[keep]


def _expand_ranges(owners, starts, counts):
    """Repeat each owner once per index in its range [start, start + count)."""

    total = int(counts.sum())
    segment_starts = numpy.cumsum(counts) - counts
    within_range = numpy.arange(total) - numpy.repeat(segment_starts, counts)

    return numpy.repeat(owners, counts), numpy.repeat(starts, counts) + within_range


class _CellIndex:
    """Obstacle points sorted by grid cell, for exact nearest-point search near a query."""

    def __init__(self, points, cell_size_m):
        self.cell_size_m = cell_size_m
        keys = _pack_cells(_cells_of(points, cell_size_m))
        order = numpy.argsort(keys, kind='stable')
        self.points = points[order]
        self.sorted_keys = keys[order]
        _, point_starts, point_counts = numpy.unique(
            self.sorted_keys,
            return_index=True,
            return_counts=True,
        )
        cell_low = numpy.minimum.reduceat(self.points, point_starts, axis=0)
        cell_high = numpy.maximum.reduceat(self.points, point_starts, axis=0)
        cell_representative = self.points[point_starts]
        coarse_keys = _pack_cells(_cells_of(cell_representative, COARSE_CELL_SIZE_M))
        cell_order = numpy.argsort(coarse_keys, kind='stable')
        self._cell_point_starts = point_starts[cell_order]
        self._cell_point_counts = point_counts[cell_order]
        self._cell_low = cell_low[cell_order]
        self._cell_high = cell_high[cell_order]
        self._cell_representative = cell_representative[cell_order]
        _, coarse_starts, coarse_counts = numpy.unique(
            coarse_keys[cell_order],
            return_index=True,
            return_counts=True,
        )
        self._coarse_cell_starts = coarse_starts
        self._coarse_cell_counts = coarse_counts
        self._coarse_low = numpy.minimum.reduceat(self._cell_low, coarse_starts, axis=0)
        self._coarse_high = numpy.maximum.reduceat(self._cell_high, coarse_starts, axis=0)
        self._coarse_representative = self._cell_representative[coarse_starts]

    def nearest_distance_any_range(self, queries):
        """Exact distance to the nearest point at any range.

        Boxes are discarded by the distance to their bounding box. A box survives
        only if that bound is no larger than the distance to some real point (one
        representative per box). This runs on coarse cells, then on the small cells
        inside the survivors, so only points near the answer are ever measured.
        """

        rows_per_block = max(1, PRUNE_PAIR_BUDGET // len(self._coarse_cell_starts))
        nearest = numpy.empty(len(queries))

        for start in range(0, len(queries), rows_per_block):
            block = queries[start : start + rows_per_block]
            coarse_queries, coarse_cells = _surviving_pairs(
                block[:, None, :],
                self._coarse_low,
                self._coarse_high,
                self._coarse_representative,
            )
            cell_queries, cells = _expand_ranges(
                coarse_queries,
                self._coarse_cell_starts[coarse_cells],
                self._coarse_cell_counts[coarse_cells],
            )
            cell_queries, cells = _prune_pairs(
                block,
                cell_queries,
                cells,
                self._cell_low,
                self._cell_high,
                self._cell_representative,
            )
            point_queries, points = _expand_ranges(
                cell_queries,
                self._cell_point_starts[cells],
                self._cell_point_counts[cells],
            )
            offsets = self.points[points] - block[point_queries]
            squared = numpy.einsum('ij,ij->i', offsets, offsets)
            query_starts = numpy.searchsorted(point_queries, numpy.arange(len(block)))
            nearest[start : start + len(block)] = numpy.sqrt(
                numpy.minimum.reduceat(squared, query_starts),
            )

        return nearest

    def nearest_distance(self, queries):
        """Exact distance to the nearest point where it is at most one cell, else inf."""

        query_count = len(queries)
        neighbor_cells = _cells_of(queries, self.cell_size_m)[:, None, :] + _NEIGHBOR_OFFSETS
        neighbor_keys = _pack_cells(neighbor_cells).ravel()
        starts = numpy.searchsorted(self.sorted_keys, neighbor_keys, side='left')
        counts = numpy.searchsorted(self.sorted_keys, neighbor_keys, side='right') - starts
        total = int(counts.sum())
        pair_minimum = numpy.full(neighbor_keys.shape, numpy.inf)

        if total:
            nonempty = counts > 0
            nonempty_starts = starts[nonempty]
            nonempty_counts = counts[nonempty]
            segment_starts = numpy.cumsum(nonempty_counts) - nonempty_counts
            within_segment = numpy.arange(total) - numpy.repeat(segment_starts, nonempty_counts)
            point_indices = numpy.repeat(nonempty_starts, nonempty_counts) + within_segment
            query_indices = numpy.repeat(
                numpy.nonzero(nonempty)[0] // len(_NEIGHBOR_OFFSETS),
                nonempty_counts,
            )
            offsets = self.points[point_indices] - queries[query_indices]
            squared = numpy.einsum('ij,ij->i', offsets, offsets)
            pair_minimum[nonempty] = numpy.minimum.reduceat(squared, segment_starts)

        nearest = numpy.sqrt(pair_minimum.reshape(query_count, -1).min(axis=1))
        nearest[nearest > self.cell_size_m] = numpy.inf

        return nearest


class ClearanceField:
    """Distance to obstacles and a record of which space a camera has seen.

    Obstacle points come from a map (ego-planner's occupancy cloud, or sampled room
    boxes). The subject is treated as a vertical cylinder around `subject_center`'s
    x, y, so points within `subject_radius_m + subject_margin_m` horizontally are
    dropped. With `subject_height_m` given, only points up to that height (plus the
    margin) are dropped, so a ceiling above the subject stays an obstacle; without
    it the cylinder is infinite. Seen space is kept in 0.1 m voxels (`VOXEL_SIZE_M`).
    """

    def __init__(
        self,
        obstacle_points,
        subject_center,
        subject_radius_m,
        subject_margin_m=0.2,
        subject_height_m=None,
    ):
        points = numpy.asarray(obstacle_points, dtype=float).reshape(-1, 3)
        points = points[numpy.isfinite(points).all(axis=1)]
        center = numpy.asarray(subject_center, dtype=float)
        horizontal_m = numpy.hypot(points[:, 0] - center[0], points[:, 1] - center[1])
        on_subject = horizontal_m <= subject_radius_m + subject_margin_m

        if subject_height_m is not None:
            on_subject &= points[:, 2] <= subject_height_m + subject_margin_m

        self._points = points[~on_subject]
        self._index = _CellIndex(self._points, SEARCH_CELL_SIZE_M) if len(self._points) else None
        self._occupied_voxels = numpy.unique(_pack_cells(_cells_of(self._points, VOXEL_SIZE_M)))
        self._seen_voxels = numpy.empty(0, dtype=numpy.int64)

    def distance_to_obstacle(self, points):
        """Distance to the nearest kept obstacle point (inf if none), per point."""

        queries = numpy.asarray(points, dtype=float)
        single_point = queries.ndim == 1
        queries = queries.reshape(-1, 3)
        distances = numpy.full(len(queries), numpy.inf)

        if len(self._points):
            for start in range(0, len(queries), QUERY_CHUNK_SIZE):
                chunk = queries[start : start + QUERY_CHUNK_SIZE]
                distances[start : start + QUERY_CHUNK_SIZE] = self._chunk_distance(chunk)

        return float(distances[0]) if single_point else distances

    def add_view(
        self,
        camera_position,
        camera_forward,
        horizontal_fov_rad,
        vertical_fov_rad,
        max_range_m,
    ):
        """Mark the space one camera pose sees, by tracing rays through its view.

        Each ray marks voxels outward until it enters a voxel holding an obstacle
        point or reaches `max_range_m`; the obstacle's own voxel is not marked seen.
        """

        position = numpy.asarray(camera_position, dtype=float)
        directions = self._ray_directions(
            numpy.asarray(camera_forward, dtype=float),
            horizontal_fov_rad,
            vertical_fov_rad,
            max_range_m,
        )
        distances_m = numpy.arange(RAY_STEP_M, max_range_m + RAY_STEP_M / 2.0, RAY_STEP_M)
        sample_numbers = numpy.arange(len(distances_m))
        seen_chunks = [self._seen_voxels]

        for start in range(0, len(directions), RAY_CHUNK_SIZE):
            chunk = directions[start : start + RAY_CHUNK_SIZE]
            samples = position + chunk[:, None, :] * distances_m[None, :, None]
            keys = _pack_cells(_cells_of(samples, VOXEL_SIZE_M))
            hit = numpy.isin(keys, self._occupied_voxels)
            first_hit = numpy.where(hit.any(axis=1), hit.argmax(axis=1), len(distances_m))
            seen_chunks.append(keys[sample_numbers[None, :] < first_hit[:, None]])

        self._seen_voxels = numpy.unique(numpy.concatenate(seen_chunks))

    def is_seen(self, points):
        """True where a point lies in a voxel some added view has seen, shape (M,)."""

        queries = numpy.asarray(points, dtype=float).reshape(-1, 3)
        keys = _pack_cells(_cells_of(queries, VOXEL_SIZE_M))

        return numpy.isin(keys, self._seen_voxels)

    def _chunk_distance(self, queries):
        distances = self._index.nearest_distance(queries)
        unresolved = numpy.nonzero(numpy.isinf(distances))[0]
        if len(unresolved):
            distances[unresolved] = self._index.nearest_distance_any_range(queries[unresolved])

        return distances

    @staticmethod
    def _ray_directions(forward, horizontal_fov_rad, vertical_fov_rad, max_range_m):
        forward = forward / numpy.linalg.norm(forward)
        right = numpy.cross(forward, [0.0, 0.0, 1.0])
        if numpy.linalg.norm(right) < 1e-6:
            right = numpy.cross(forward, [1.0, 0.0, 0.0])

        right /= numpy.linalg.norm(right)
        up = numpy.cross(right, forward)
        half_width = math.tan(horizontal_fov_rad / 2.0)
        half_height = math.tan(vertical_fov_rad / 2.0)
        columns = math.ceil(2.0 * half_width * max_range_m / VOXEL_SIZE_M) + 1
        rows = math.ceil(2.0 * half_height * max_range_m / VOXEL_SIZE_M) + 1
        horizontal, vertical = numpy.meshgrid(
            numpy.linspace(-half_width, half_width, columns),
            numpy.linspace(-half_height, half_height, rows),
        )
        directions = forward + horizontal.reshape(-1, 1) * right + vertical.reshape(-1, 1) * up

        return directions / numpy.linalg.norm(directions, axis=1, keepdims=True)
