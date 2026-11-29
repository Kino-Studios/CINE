# Simulated room descriptors

How hard each indoor Gazebo room is for the filming drone, measured by
`cine_eval.scene_descriptors` on the repository worlds. The numbers come only from the
invisible scorer boxes (`proxy_*` models) in each world, not from the visible meshes.

| Room        | Subject                  | Obstacles within 1 m of the route                       | Narrowest gap (m) | Arc points with the subject hidden | Subject range (m) |
| :---------- | :----------------------- | :------------------------------------------------------ | ----------------: | ---------------------------------: | ----------------: |
| living_room | mid-century lounge chair | 2: `proxy_lake_house_box352`, `proxy_lake_house_box353` |              0.82 |                                0 % |              3.12 |
| office      | potted plant             | 0                                                       |              1.07 |                               28 % |              2.90 |
| hall        | sofa                     | 0                                                       |              1.31 |                                0 % |              7.17 |

What each column means:

- **Obstacles within 1 m of the route**: scorer boxes whose surface comes within 1 m of the
  straight lines between the mission waypoints (`config/<room>_waypoints.yaml`). The takeoff
  climb from the spawn point is not part of the route.
- **Narrowest gap**: the smallest distance from those lines to any scorer box, the subject's
  included.
- **Arc points with the subject hidden**: the share of the filming arc's points from which
  the straight line to the centre of the subject's box (`proxy_subject`) passes through
  another box. The arc is the one the waypoint generator bent into the route when the room
  was approved, stored in `config/descriptor_arcs/<room>.json`.
- **Subject range**: the distance from the first waypoint to the centre of the subject's box.

To reproduce a row, render the world template with any wind (the boxes do not depend on it)
and run, from the repository root:

```bash
PYTHONPATH=cine_eval python3 -m cine_eval.scene_descriptors \
    --world <rendered living_room.sdf> \
    --route cine_gazebo/config/living_room_waypoints.yaml \
    --arc cine_gazebo/config/descriptor_arcs/living_room.json \
    --subject proxy_subject --json
```

Measured on 2026-11-29 from the templates in `cine_gazebo/worlds/`.
