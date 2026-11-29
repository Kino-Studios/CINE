# Third-party assets in the Gazebo world and drone model

## Gazebo Fuel models in the worlds (`worlds/*.sdf.template`)

Fetched by Gazebo at run time from Gazebo Fuel; the version number in each URI pins it.
Author: Open Robotics, on Gazebo Fuel (https://app.gazebosim.org/OpenRobotics). Licences
read from the Fuel API (`license_name`) on 2026-11-28. Used unmodified; a world's
collision boxes beside a model are this repository's own.

- `https://fuel.gazebosim.org/1.0/OpenRobotics/models/WoodenChair/1` (the subject in the outdoor worlds): Creative Commons Zero v1.0 Universal (CC0 1.0).
- `https://fuel.gazebosim.org/1.0/OpenRobotics/models/Lake House/3` (living_room building): Creative Commons Attribution 4.0 International (CC BY 4.0).
- `https://fuel.gazebosim.org/1.0/OpenRobotics/models/Indoor lightmap/3` (the textures of the office building below, fetched from Fuel at run time): Creative Commons Attribution 4.0 International (CC BY 4.0).
- `https://fuel.gazebosim.org/1.0/OpenRobotics/models/Depot/6` (hall building): Creative Commons Attribution 4.0 International (CC BY 4.0).
- `https://fuel.gazebosim.org/1.0/OpenRobotics/models/Dining Table/1` (living_room): Creative Commons Attribution 4.0 International (CC BY 4.0).
- `https://fuel.gazebosim.org/1.0/OpenRobotics/models/Oven/1` (living_room): Creative Commons Attribution 4.0 International (CC BY 4.0).
- `https://fuel.gazebosim.org/1.0/OpenRobotics/models/Refrigerator/1` (living_room): Creative Commons Attribution 4.0 International (CC BY 4.0).

CC BY 4.0: http://creativecommons.org/licenses/by/4.0/. CC0 1.0:
http://creativecommons.org/publicdomain/zero/1.0/.

## Models vendored in `models/` for the room worlds

The living_room, office and hall worlds include these as `model://<name>`, from
`cine_gazebo/models/<name>/`. The proxy boxes beside them in each world are this
repository's own.

### Poly Haven models (CC0 1.0)

Downloaded from Poly Haven (https://polyhaven.com), glTF at 1k textures, and wrapped in a
`model.config` and `model.sdf` for Gazebo; the meshes and textures are unmodified except
where an entry says otherwise. Every
Poly Haven asset is released under CC0 1.0 (https://polyhaven.com/license).

- `Barrel_01`: https://polyhaven.com/a/Barrel_01 (hall), CC0 1.0.
- `Barrel_02`: https://polyhaven.com/a/Barrel_02 (hall), CC0 1.0.
- `cardboard_box_01`: https://polyhaven.com/a/cardboard_box_01 (mesh used by `cardboard_box_01_large`), CC0 1.0.
- `plastic_crate_02`: https://polyhaven.com/a/plastic_crate_02 (mesh used by `plastic_crate_02_large`), CC0 1.0.
- `wooden_crate_02`: https://polyhaven.com/a/wooden_crate_02 (mesh used by `wooden_crate_02_large`), CC0 1.0.
- `tool_cart`: https://polyhaven.com/a/tool_cart (hall), CC0 1.0.
- `sofa_02`: https://polyhaven.com/a/sofa_02 (living_room), CC0 1.0.
- `sofa_03`: https://polyhaven.com/a/sofa_03 (the hall's subject), CC0 1.0.
- `modern_coffee_table_01`: https://polyhaven.com/a/modern_coffee_table_01 (hall, living_room), CC0 1.0.
- `potted_plant_01`: https://polyhaven.com/a/potted_plant_01 (the office's subject; hall, living_room), CC0 1.0.
- `potted_plant_02`: https://polyhaven.com/a/potted_plant_02 (living_room), CC0 1.0.
- `side_table_01`: https://polyhaven.com/a/side_table_01 (living_room), CC0 1.0.
- `mid_century_lounge_chair`: https://polyhaven.com/a/mid_century_lounge_chair (the living room's subject), CC0 1.0.
- `desk_lamp_arm_01`: https://polyhaven.com/a/desk_lamp_arm_01 (living_room), CC0 1.0.
- `desk_lamp_arm_01_grey`: https://polyhaven.com/a/desk_lamp_arm_01 (office), CC0 1.0; the same
  mesh with its diffuse texture recoloured grey.
- `cardboard_box_01_large`, `plastic_crate_02_large`, `wooden_crate_02_large` (hall): the
  Poly Haven models above, scaled by 1.6, 2.0 and 1.4 in their `model.sdf`; they reference
  the original folders' meshes.
- `office_textures`: Poly Haven textures `ash_veneer` (https://polyhaven.com/a/ash_veneer),
  `poly_wool_herringbone` (https://polyhaven.com/a/poly_wool_herringbone) and `rough_linen`
  (https://polyhaven.com/a/rough_linen), 1k diffuse, normal and roughness maps, CC0 1.0,
  shared by the procedural office models below.

### Office building (CC BY 4.0, modified)

- `office_building`: derived from Gazebo Fuel's `OpenRobotics/Indoor lightmap`, version 3
  (https://app.gazebosim.org/OpenRobotics/fuel/models/Indoor%20lightmap/3), by Open
  Robotics, licensed CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Changes: the
  three wall benches and the floor are removed from the mesh
  (`meshes/indoor_lightmap_nobench.dae`) and the model is renamed. Its textures are not
  copied: `model.sdf` points at the unmodified Fuel model's texture files, which
  `docker/gazebo-sim/fetch_fuel_models.py` caches in the image.

### Procedural models (this repository's own work)

Built for these worlds from boxes, cylinders and generated meshes, with the Poly Haven
textures in `office_textures`; no third-party geometry.

- `pallet` (hall): a Euro-style pallet, 1.2 x 0.8 x 0.145 m.
- `carpet` (office): the office floor carpet.
- `copier`, `desk_dual`, `desk_std`, `filing_cabinet`, `meeting_table`, `office_chair`,
  `partition_120`, `partition_180`, `water_cooler` (office): office furniture.

## Drone model (`models/cine_iris/model.sdf.template`)

- Derived from `models/iris_with_ardupilot/model.sdf` of ArduPilot's `ardupilot_gazebo`,
  commit `f116b03552d05c8d0b0bed5ed67033a1183121d1`
  (https://github.com/ArduPilot/ardupilot_gazebo), licensed LGPL-3.0. Its model.config
  credits Fadri Furrer, Michael Burri, Mina Kamel, Janosch Nikolic and Markus Achtelik,
  maintained by John Hsu.
- Changes: renamed to `cine_iris`; commented-out debugging markers dropped; added a fixed
  camera link with the Pi camera's lens, wind on every link, and a pose publisher.
- `iris_with_standoffs` and its meshes are not copied; they are included from the same
  `ardupilot_gazebo` checkout at run time.

## Source One drone model (`models/cine_source_one/model.sdf.template`)

- The ArduPilot plugin block, the rotor joint and `LiftDrag` layout and the pose and joint
  state publishers follow the same `iris_with_ardupilot` file (commit
  `f116b03552d05c8d0b0bed5ed67033a1183121d1`, LGPL-3.0, credits as above).
- Changes: the Iris meshes are replaced by the owner's meshes (below); mass, inertia, motor
  positions, blade count and lift numbers are the TBS Source One build's; the ArduPilot
  plugin's multiplier is 3666.
- Visual meshes (`models/cine_source_one/meshes/`), committed:
  - `carbon.obj`, and the frame parts in `airframe.obj`: TBS Source One V5 CAD,
    `SO_V5.iges` from Team BlackSheep's `tbs-trappy/source_one` repository
    (https://github.com/tbs-trappy/source_one), licensed GPL-3.0. Converted to meshes,
    re-coloured and given planar texture coordinates.
  - `pi5.obj`: Raspberry Pi 5 STEP model
    (https://datasheets.raspberrypi.com/rpi5/RaspberryPi5-step.zip), MIT licence,
    "Copyright (c) 2026 Raspberry Pi Ltd". Decimated to about 44k triangles.
  - `camera.obj`: Camera Module 3 Wide STEP model
    (https://pip-assets.raspberrypi.com/categories/1207-design-files/documents/RP-008154-DS-1-camera-module-3-step.zip,
    terms at https://www.raspberrypi.com/licensing/), which Raspberry Pi permits
    anyone "to use, copy, modify, and/or distribute ... for any purpose". Decimated to
    about 23k triangles.
  - The rest of `airframe.obj`: the owner's CAD STLs in `models/cine_source_one/cad/`
    (battery box, battery wire part, Pi adapter plate, camera mount) and generated pieces
    (standoffs, wiring, capacitor, XT60), the project owner's own work.
  - `carbon_twill.png`: generated, the project owner's own work.
- Visual meshes named `restricted_*`, ignored by git here because their sources do not
  allow redistribution. They and their CAD sources live in the private
  `Kino-Studios/CINE-CAD` repository; `python3 tools/download_assets.py` copies them in
  for anyone with access:
  - `restricted_motors.obj`, `restricted_prop_ccw.obj`, `restricted_prop_cw.obj`,
    `restricted_stack.obj`: GrabCAD community models of a 2207 motor, a 5-inch tri-blade
    prop and the SpeedyBee F405 stack
    (https://grabcad.com/library/speedybee-f405-mini-stack-1; the motor and prop pages
    were not recorded). GrabCAD's terms allow private, non-commercial use only
    (https://help.grabcad.com/article/246-how-can-models-be-used-and-shared).
  - `restricted_guards.obj`: motor guards by Thingiverse user Uno3000
    (https://www.thingiverse.com/thing:6956818), licensed CC BY-NC-SA.
  - Without these files Gazebo loads the model with those visuals missing; physics is
    unaffected.

## Ground (`model://runway` in the world)

- Included unmodified from the same `ardupilot_gazebo` checkout (LGPL-3.0), as
  `worlds/iris_runway.sdf` there does.
