# ROS Noetic = Ubuntu 20.04/Focal + Python 3.
# Build from project root:
#   docker build -f docker/noetic/Dockerfile -t rrt-connect:noetic .
FROM ros:noetic-ros-base-focal

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=noetic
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
    python3-catkin-tools \
    python3-empy \
    python3-matplotlib \
    python3-numpy \
    python3-pil \
    python3-pip \
    python3-rospkg \
    python3-rosdep \
    python3-scipy \
    python3-yaml \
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

# Optional but convenient for Visual mesh and true TOPP-RA tests.
# IMPORTANT for ROS Noetic/Focal: do not allow pip to install the newest
# NumPy next to Ubuntu's apt SciPy.  Old apt SciPy releases still reference
# np.typeDict, which was removed in NumPy 1.24.  Pin a compatible pip stack
# so trimesh -> scipy.spatial imports do not crash during visualization.
RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel \
 && python3 -m pip install --no-cache-dir \
      'numpy==1.23.5' \
      'scipy==1.10.1' \
      'trimesh<4' \
      toppra

WORKDIR ${WS}
COPY src ${WS}/src
COPY docker/entrypoint.sh /entrypoint.sh
COPY docker/scripts /docker/scripts
RUN chmod +x /entrypoint.sh /docker/scripts/*.sh

# Build once into the image.  When using docker-compose bind mounts, run
# /docker/scripts/build_ws.sh again after editing source code.
RUN /docker/scripts/build_ws.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
