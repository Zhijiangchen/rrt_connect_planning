

## RRT_planner
This is the method that i create in myself based the RRT_connect fast,and do some optimization in it,and test it using the machine elfin03

```text
azimuth = -45°
elevation = 25°
```

In this project convention, `-45°` is the `+X`-side view and is the opposite of the old `135°` `-X`-side view.

## What changed

Modified files:

```text
src/rrt_connect_planner/config/e03_config.yaml
src/rrt_connect_planner/src/rrt_connect_planner/visualization/gif_create.py
src/rrt_connect_planner/src/rrt_connect_planner/visualization/show_rrt_test_scene.py
src/rrt_connect_planner/scripts/integration_tests/test_goal_workspace_feasibility.py
src/rrt_connect_planner/scripts/integration_tests/test_single_world_target_trajectory.py
src/rrt_connect_planner/scripts/integration_tests/test_continuous_world_targets.py
src/rrt_connect_planner/launch/test_goal_workspace_feasibility.launch
src/rrt_connect_planner/launch/test_single_world_target_trajectory.launch
src/rrt_connect_planner/launch/test_continuous_world_targets.launch
```

## New launch arguments

### Workspace feasibility figure

```bash
roslaunch rrt_connect_planner test_goal_workspace_feasibility.launch \
  view_azimuth:=-45.0 \
  view_elevation:=25.0
```

### Single-target GIF

```bash
roslaunch rrt_connect_planner test_single_world_target_trajectory.launch \
  create_gif:=true \
  gif_view_mode:=global \
  gif_view_azimuth:=-45.0 \
  gif_view_elevation:=25.0 \
  gif_show_window:=false
```

### Continuous-target GIF

```bash
roslaunch rrt_connect_planner test_continuous_world_targets.launch \
  create_gif:=true \
  gif_view_mode:=global \
  gif_view_azimuth:=-45.0 \
  gif_view_elevation:=25.0 \
  gif_show_window:=false
```

## If you want the old -X view back

Use:

```bash
gif_view_azimuth:=135.0
```

or for the workspace feasibility figure:

```bash
view_azimuth:=135.0
```

## Build

```bash
cd /ws
source /opt/ros/noetic/setup.bash
rm -rf build devel
catkin_make
source /ws/devel/setup.bash
```
