# Docker usage for rrt_connect_planner

This folder lets an Ubuntu 24.04 host run the ROS1 planner inside isolated
ROS containers:

- `noetic`: ROS Noetic on Ubuntu 20.04/Focal, Python 3. Recommended for full tests.
- `melodic`: ROS Melodic on Ubuntu 18.04/Bionic, Python 2. Compatibility/build target.

## 1. Build Noetic

```bash
cd ~/rrt_connect_ws

docker compose -f docker/docker-compose.yml build noetic
```

Enter:

```bash
docker compose -f docker/docker-compose.yml run --rm noetic bash
```

Because compose bind-mounts your local `src/`, rebuild after source changes:

```bash
/docker/scripts/build_ws.sh
/docker/scripts/print_runtime_check.sh
/docker/scripts/run_smoke_tests.sh
```

## 2. Run the node in Noetic

Terminal A:

```bash
docker compose -f docker/docker-compose.yml run --rm noetic bash
/docker/scripts/build_ws.sh
roscore
```

Terminal B:

```bash
docker compose -f docker/docker-compose.yml run --rm noetic bash
source /ws/devel/setup.bash
roslaunch rrt_connect_planner planner_server.launch \
  joint_states_topic:=/joint_states
```

Terminal C, single target:

```bash
docker compose -f docker/docker-compose.yml run --rm noetic bash
source /ws/devel/setup.bash
roslaunch rrt_connect_bringup world_target_client.launch \
  goal_file:=/ws/src/rrt_connect_bringup/config/world_target_goal_offline_test.yaml
```

For real robot use `world_target_goal.yaml`, keep `joint_names: []` and
`start_positions: []`, and make sure `/joint_states` is available.

## 3. Multi-target sequence

```bash
roslaunch rrt_connect_bringup world_target_client.launch \
  goal_file:=/ws/src/rrt_connect_bringup/config/world_target_sequence_goal.yaml
```

## 4. Melodic compatibility

```bash
docker compose -f docker/docker-compose.yml build melodic
docker compose -f docker/docker-compose.yml run --rm melodic bash
/docker/scripts/build_ws.sh
/docker/scripts/print_runtime_check.sh
```

If you need to test the full pipeline in Melodic but Python TOPP-RA is not
available, run:

```bash
/docker/scripts/melodic_allow_quintic_fallback.sh
/docker/scripts/build_ws.sh
```

This does not pretend to be TOPP-RA.  It changes `requireTOPPRA: false`, so the
existing code can use its explicitly-labelled B-spline quintic fallback.

## 5. GUI windows / scene display / GIF

On the Ubuntu host:

```bash
xhost +local:root
```

Then start the container with compose and run the visualization launch/tests.
For GIF-only output, GUI display is not required; outputs go to
`~/rrt_connect_outputs` inside the container and `./outputs` on the host.

## 6. Required robot description

The project expects `elfin_description` to exist as a ROS package in `/ws/src`,
with the URDF path configured in:

```text
/ws/src/rrt_connect_planner/config/e03_config.yaml
```

If your real gripper URDF already contains `gripper_tcp`, set:

```yaml
robotModel:
  useUrdfTcpIfAvailable: true
  addVirtualGripperIfMissing: false
```

If the bare arm URDF has no gripper TCP yet, keep the temporary fallback:

```yaml
robotModel:
  addVirtualGripperIfMissing: true
```
