#!/usr/bin/env bash
# Runs inside a disposable ROS-only container. Do not source Jazzy in the Habitat interpreter.
set -eo pipefail
cd /ws
export HOME=/tmp/apexnav-home
mkdir -p "$HOME"
source /opt/ros/jazzy/setup.bash

if [[ "$1" != serve-existing && "$1" != test-existing ]]; then
    export MAKEFLAGS="-j3" CMAKE_BUILD_PARALLEL_LEVEL=3
    rm -f install/.apexnav-sources
    source_hash=$(python3 tools/planner_sources.py)
    colcon build --base-paths src --symlink-install --parallel-workers 2 \
        --cmake-args -DCMAKE_BUILD_TYPE=Release
    if [[ "$source_hash" != "$(python3 tools/planner_sources.py)" ]]; then
        echo "Planner sources changed during the build. Please rebuild." >&2
        exit 1
    fi
    printf '%s\n' "$source_hash" > install/.apexnav-sources
else
    python3 tools/planner_sources.py --verify
fi
source install/setup.bash
export PYTHONPATH="/ws:${PYTHONPATH:-}"
if [[ "$1" == build ]]; then
    exit 0
fi

# Separate process groups let us stop only nodes launched by this invocation.
children=()
start_node() {
    local logfile=$1
    shift
    setsid "$@" >"/run/apexnav/$logfile.log" 2>&1 &
    children+=("$!")
}
stop_nodes() {
    local pid
    for pid in "${children[@]}"; do
        kill -INT -- "-$pid" 2>/dev/null || true
    done
    for pid in "${children[@]}"; do
        wait "$pid" || true
    done
    children=()
}
trap 'exit 143' TERM INT
trap stop_nodes EXIT

start_planner() {
    # All PlanStep processes share this container's IPC namespace. Keep networked
    # topic users and external ROS installations on their own transport settings.
    export FASTRTPS_DEFAULT_PROFILES_FILE=/ws/docker/jazzy/fastdds_local.xml
    start_node planner ros2 launch exploration_manager exploration.launch.py synchronous_steps:=true
    start_node bridge python3 -m habitat2ros.step_bridge --socket /run/apexnav/plan.sock
}
case "$1" in
    serve|serve-existing)
        start_planner
        wait -n
        echo "Planner or bridge exited unexpectedly" >&2
        exit 1
        ;;
    test|test-existing)
        colcon test --base-paths src --return-code-on-test-failure
        colcon test-result --verbose
        export ROS_DOMAIN_ID=61
        start_node controller ros2 run trajectory_manager traj_server --ros-args \
            --params-file /ws/src/planner/trajectory_manager/config/control_param.yaml
        python3 tests/ros/trajectory.py -v
        stop_nodes
        export ROS_DOMAIN_ID=62
        start_node topics ros2 launch exploration_manager exploration.launch.py
        python3 tests/ros/topic_planner.py -v
        stop_nodes
        export ROS_DOMAIN_ID=63
        start_node continuous ros2 launch exploration_manager exploration_traj.launch.py
        python3 tests/ros/topic_planner.py --continuous -v
        stop_nodes
        export ROS_DOMAIN_ID=64
        start_planner
        python3 tests/ros/tour_service.py -v
        python3 tests/ros/plan_step.py /run/apexnav/plan.sock -v
        ;;
    *) echo "Use build, test, test-existing, serve, or serve-existing" >&2; exit 2 ;;
esac
