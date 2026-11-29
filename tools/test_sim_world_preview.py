import json
import re

import pytest
import sim_world_preview

BOX_AND_CYLINDER_WORLD = """<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="fixture">
    {{wind}}
    <model name="wall_north">
      <static>true</static>
      <pose>1 2 1.5 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><box><size>4 0.2 3</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><box><size>4 0.2 3</size></box></geometry>
        </visual>
      </link>
    </model>
    <model name="pillar">
      <pose>-3 5 2 0 0 0</pose>
      <link name="link">
        <visual name="visual">
          <geometry><cylinder><radius>0.4</radius><length>4</length></cylinder></geometry>
        </visual>
      </link>
    </model>
  </world>
</sdf>
"""


def _single_shape_named(world, model_name):
    shapes = [shape for shape in world.shapes if shape.model == model_name]
    assert len(shapes) == 1

    return shapes[0]


def test_box_model_keeps_its_size_and_pose():
    world = sim_world_preview.parse_world(BOX_AND_CYLINDER_WORLD)

    wall = _single_shape_named(world, 'wall_north')

    assert (wall.kind, wall.size, wall.position) == ('box', [4.0, 0.2, 3.0], [1.0, 2.0, 1.5])


def test_cylinder_model_keeps_its_radius_and_length():
    world = sim_world_preview.parse_world(BOX_AND_CYLINDER_WORLD)

    pillar = _single_shape_named(world, 'pillar')

    assert (pillar.kind, pillar.size, pillar.position) == ('cylinder', [0.4, 4.0], [-3.0, 5.0, 2.0])


def test_link_offset_turns_with_the_model_yaw():
    world = sim_world_preview.parse_world("""<sdf version="1.9"><world name="w">
      <model name="shelf">
        <pose degrees="true">10 0 0 0 0 90</pose>
        <link name="link">
          <pose>1 0 0 0 0 0</pose>
          <visual name="v"><geometry><sphere><radius>0.5</radius></sphere></geometry></visual>
        </link>
      </model>
    </world></sdf>""")

    shelf = _single_shape_named(world, 'shelf')

    assert shelf.position == pytest.approx([10.0, 1.0, 0.0])


def test_collision_primitive_is_used_when_the_visual_is_a_mesh():
    world = sim_world_preview.parse_world("""<sdf version="1.9"><world name="w">
      <model name="sofa">
        <pose>2 3 0.4 0 0 0</pose>
        <link name="link">
          <collision name="c"><geometry><box><size>2 0.9 0.8</size></box></geometry></collision>
          <visual name="v"><geometry><mesh><uri>model://sofa/sofa.dae</uri></mesh></geometry></visual>
        </link>
      </model>
    </world></sdf>""")

    sofa = _single_shape_named(world, 'sofa')

    assert (sofa.kind, sofa.size) == ('box', [2.0, 0.9, 0.8])


def test_mesh_only_model_gets_a_placeholder_at_its_pose():
    world = sim_world_preview.parse_world("""<sdf version="1.9"><world name="w">
      <model name="lamp">
        <pose>4 -1 0 0 0 0</pose>
        <link name="link">
          <visual name="v"><geometry><mesh><uri>model://lamp/lamp.dae</uri></mesh></geometry></visual>
        </link>
      </model>
    </world></sdf>""")

    lamp = _single_shape_named(world, 'lamp')

    assert (lamp.kind, lamp.position[:2]) == ('placeholder', [4.0, -1.0])


def test_fuel_include_gets_a_placeholder_named_after_its_uri():
    world = sim_world_preview.parse_world("""<sdf version="1.9"><world name="w">
      <include>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Office Chair</uri>
        <pose>1 1 0 0 0 0</pose>
      </include>
    </world></sdf>""")

    assert [shape.model for shape in world.shapes] == ['Office Chair']


def test_actor_named_subject_is_placed_at_its_first_script_pose():
    world = sim_world_preview.parse_world("""<sdf version="1.9"><world name="w">
      <actor name="subject">
        <script><trajectory id="0" type="walk">
          <waypoint><time>0</time><pose>0 10 1.0 0 0 -1.5708</pose></waypoint>
          <waypoint><time>5</time><pose>3 10 1.0 0 0 -1.5708</pose></waypoint>
        </trajectory></script>
      </actor>
    </world></sdf>""")

    assert (world.subject.name, world.subject.position) == ('subject', [0.0, 10.0, 1.0])


def test_drone_include_marks_the_spawn_instead_of_an_obstacle():
    world = sim_world_preview.parse_world("""<sdf version="1.9"><world name="w">
      <include>
        <uri>model://cine_iris</uri>
        <name>cine_iris</name>
        <pose degrees="true">0.5 -1 0.195 0 0 90</pose>
      </include>
    </world></sdf>""")

    assert (world.spawn.position, world.shapes) == ([0.5, -1.0, 0.195], [])


def test_waypoints_list_parses_without_pyyaml():
    text = '# comment\n- [0.0, 3.0, 2.5]\n- [-5.1, 6, 3.0]  # trailing\n'

    assert sim_world_preview.parse_waypoints_without_yaml(text) == [
        (0.0, 3.0, 2.5),
        (-5.1, 6.0, 3.0),
    ]


def test_catalog_entry_names_its_own_waypoints_file(tmp_path):
    (tmp_path / 'cine_gazebo' / 'config').mkdir(parents=True)
    (tmp_path / 'cine_gazebo' / 'config' / 'office_waypoints.yaml').write_text('- [1, 2, 3]\n')
    catalog = {'office': {'world': 'office', 'mission_waypoints': 'config/office_waypoints.yaml'}}

    waypoints_path = sim_world_preview.scenario_waypoints_path(catalog['office'], tmp_path)

    assert waypoints_path == tmp_path / 'cine_gazebo' / 'config' / 'office_waypoints.yaml'


def test_catalog_entry_without_waypoints_uses_the_launch_default(tmp_path):
    waypoints_path = sim_world_preview.scenario_waypoints_path({'world': 'open_field'}, tmp_path)

    assert waypoints_path == tmp_path / 'cine_gazebo' / 'config' / 'mission_waypoints.yaml'


def test_turned_wall_is_framed_by_its_footprint_plus_the_margin():
    world = sim_world_preview.parse_world("""<sdf version="1.9"><world name="w">
      <model name="wall">
        <pose degrees="true">0 0 1.5 0 0 90</pose>
        <link name="link">
          <collision name="c"><geometry><box><size>8 0.2 3</size></box></geometry></collision>
        </link>
      </model>
    </world></sdf>""")

    scene = sim_world_preview.build_scene(title='room', world=world, waypoints=[])

    assert scene['bounds'] == {'min': [-3, -6, 0], 'max': [3, 6, 5]}


def _page_for_three_waypoints():
    world = sim_world_preview.parse_world(BOX_AND_CYLINDER_WORLD)
    scene = sim_world_preview.build_scene(
        title='living_room',
        world=world,
        waypoints=[(0.0, 1.0, 2.0), (1.0, 2.0, 2.0), (2.0, 3.0, 2.5)],
    )

    return sim_world_preview.render_html(scene)


def test_page_header_names_the_scenario():
    page = _page_for_three_waypoints()

    assert '<h1>living_room</h1>' in page


def test_page_lists_one_marker_per_waypoint():
    page = _page_for_three_waypoints()

    assert page.count('class="waypoint-row"') == 3


def test_page_embeds_the_scene_as_json():
    page = _page_for_three_waypoints()

    script_pattern = r'<script type="application/json" id="scene-data">(.*?)</script>'
    scene = json.loads(re.search(script_pattern, page, re.S).group(1))

    assert len(scene['waypoints']) == 3
