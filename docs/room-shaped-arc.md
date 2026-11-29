# Room-shaped arc: planner glue design notes

These notes explain the ROS-free glue between the waypoint generator and the room-shaped arc
solver (`cine_agent/cine_agent/waypoint_automation/pathing/room_arc_planning.py`). They
moved here from that module's docstrings, word for word, to keep the module within the
repository's comment-density limit.

The generator hands the solver ego-planner's inflated occupancy cloud, walls standing in
for the flight bounds, and camera views from the drone's own pose history, then re-plans
the arc while flying. The module holds those pieces so they test without ROS:

- The occupancy cloud is treated as already conservative. Its voxels are inflated by
  ego-planner (`occupancy_inflation_m`), and the solver's 0.5 m obstacle floor is kept
  against the inflated voxels, not the raw surfaces. Only the subject's own voxels are
  widened by the inflation, so the subject's inflated shell is dropped with it.
  The cloud's points are 0.1 m voxel centres, up to 0.087 m (half a voxel diagonal) from
  the surface that filled them. From a depth image ego-planner inflates each occupied
  voxel by a cube of 3 cells on every axis (0.25 m rounded up to 0.3 m). A point 0.5 m
  from every inflated centre is at least 0.5 - 0.087 m from that cube, so at least
  0.413 + 0.3 m from the occupied centre and 0.713 - 0.087 = 0.626 m from the surface:
  the floor holds with 0.126 m to spare. A raw point-cloud input inflates only 1 cell
  vertically, which would leave 0.426 m above and below obstacles; the Gazebo sim feeds
  depth images.
- Each cloud holds only the box around ego-planner's latest depth frame (plus a 1 m
  margin), so the generator keeps a memory of occupied voxels (`OccupancyMemory`): a new
  cloud replaces the voxels inside its own extent and leaves the rest. A voxel outside
  every later cloud's extent is never cleared, which errs towards an obstacle.
- Seen space comes from the drone's pose history: a fixed forward camera looking along
  the drone's heading, level. The cloud alone cannot tell free space from unseen space.
  Marking one view costs about 0.09 s on a room-sized cloud, against 0.06 s for the rest
  of the solve, so `max_views` is 1 to keep a 2 Hz re-plan from holding the generator's
  single-threaded executor most of the time.
- A re-plan keeps every arc point the drone reaches within the committed horizon, and
  the next point always (`committed_index`). Before the arc, the lead time to its first
  point is counted at the approach speed, the cruise speed ego-planner is launched with
  (`max_vel`, from `CinematicConstraints.DEFAULT_MAX_VELOCITY_MPS`), not at the filming
  cap. Today's arc is not swapped for a room arc within that horizon either.
- While filming, the arc beyond the committed points is re-solved only when the map now
  blocks it (`path_is_clear`). A re-solved tail starts its angle grid at the commit
  point's bearing, so on an unchanged map it would still move every later point and
  drift the exit, rebuilding the route ego-planner is flying for no gain.
- The solver densifies its points (down to 0.05 m) where a straight segment between them
  fails the obstacle check. ego-planner replans at every route goal it reaches, so the
  points are thinned to `minimum_goal_spacing_m` before they become goals
  (`thin_to_goal_spacing`). Every kept point is one the solver checked; between goals
  ego-planner plans its own path through its inflated map, as it does for today's arc.

## Function details

**`PlannedArc`.** `profile` is the latest solver result behind it, the previous plan for the
next re-plan's deviation term; after a splice it covers only the re-solved tail.

**`flight_box_wall_points`.** The solver takes no bounds, so the bounds become obstacles.
The first layer sits `floor_m` outside each face: a point on the face keeps exactly the
obstacle floor and a point beyond it does not. Further layers every `floor_m` fill the
planning region, so no point outside the box is more than `floor_m / 2` from a layer. A
face at infinity (no ceiling) gets no layers.

**`build_planning_field`.** The subject's points are dropped out to its radius plus the
solver's margin plus the map inflation, since the subject's voxels in the cloud are
inflated too. GridMap inflates by whole cells (0.25 m becomes three 0.1 m cells), so the
inflation is rounded up the same way.

**`committed_index`.** On the arc, the next point is always committed, then every point
the drone reaches within `horizon_s` at the points' speed caps. Before the arc, the lead
time to its first point at `approach_speed_mps` counts against the horizon, and nothing is
committed beyond it.

**`thin_to_goal_spacing`.** The first and last points stay. A kept point next to the last
one by less than half the spacing is dropped. Each kept point takes the lowest cap among
itself and the dropped points on either side, so thinning never raises a cap.

**`splice_arc`.** The tail must start within `angle_tolerance_rad` of the last committed
point's bearing and turn the same way as the flown arc. Its first point stands in for the
commit point and is dropped, as is any point not past it. The rest is thinned to
`minimum_spacing_m`, counted from the commit point.

## Solver details

From `cine_agent/cine_agent/waypoint_automation/pathing/arc_profile_solver.py`.

**`_flyable_points`.** The flown path is the polyline through the returned points, and its segments cut inside the curved profile. Starting at `waypoint_spacing_m`, the spacing halves until every segment passes the dense check; once segments are no longer than `dense_check_step_m` their ends are the whole check. Returns (radii, points, failing angle); the failing angle is None on success.

**`solve_arc_profile`.** The requested sweep is the shorter way between the anchors' bearings. Build the field with `build_clearance_field` (it passes the subject height). With `map_fully_known` False, cells no added view has seen pay the unknown-space penalty; with no views at all every cell pays it equally, which leaves the optimum unchanged. `previous_profile` (an earlier ArcProfile) adds the deviation term where it covers. An infeasible result carries the reason; the caller falls back to today's arc.
