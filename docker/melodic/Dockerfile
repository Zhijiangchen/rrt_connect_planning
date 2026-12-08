# ROS Melodic = Ubuntu 18.04/Bionic + Python 2.
# This image is mainly for Melodic compatibility/build tests.  True TOPP-RA
# under Python2 may not be available; use Noetic for the full TOPP-RA chain.
# Build from project root:
#   docker build -f docker/melodic/Dockerfile -t rrt-connect:melodic .
FROM ros:melodic-ros-base-bionic

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=melodic
ENV WS=/ws

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash-completion \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    git \
    locales \
    lsb-release \
    python-catkin-tools \
    python-empy \
    python-matplotlib \
    python-numpy \
    python-pil \
    python-pip \
    python-rospkg \
    python-rosdep \
    python-scipy \
    python-yaml \
    ros-${ROS_DISTRO}-actionlib \
    ros-${ROS_DISTRO}-actionlib-msgs \
    ros-${ROS_DISTRO}-geometry-msgs \
    ros-${ROS_DISTRO}-moveit-msgs \
    ros-${ROS_DISTRO}-robot-state-publisher \
    ros-${ROS_DISTRO}-sensor-msgs \
    ros-${ROS_DISTRO}-tf2-ros \
    ros-${ROS_DISTRO}-trajectory-msgs \
    ros-${ROS_DISTRO}-visualization-msgs \
    ros-${ROS_DISTRO}-xacro \
    ros-${ROS_DISTRO}-pinocchio \
 && rm -rf /var/lib/apt/lists/*

RUN locale-gen en_US.UTF-8 zh_CN.UTF-8 || true
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

# Python2 visual-mesh helper only.  Do not force toppra here; many modern
# toppra releases are Python3-oriented.  For Melodic full planning, either
# install a compatible TOPP-RA manually or allow the explicit quintic fallback.
RUN python -m pip install --no-cache-dir 'trimesh<4'

WORKDIR ${WS}
COPY src ${WS}/src
COPY docker/entrypoint.sh /entrypoint.sh
COPY docker/scripts /docker/scripts
RUN chmod +x /entrypoint.sh /docker/scripts/*.sh

RUN /docker/scripts/build_ws.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
