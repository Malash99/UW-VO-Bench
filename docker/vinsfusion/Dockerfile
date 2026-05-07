# VINS-Fusion build image for UW-VO-Bench Stage VIO.
# Modernizes the upstream Dockerfile (ros:kinetic-perception, EOL since 2021)
# to ros:noetic-perception (Ubuntu 20.04, last ROS 1 LTS).
#
# Build context = external/VINS-Fusion/  (source baked into /catkin_ws/src/VINS-Fusion).
#
# Notes:
# - libceres-dev from apt (1.14, Noetic default). Saves the upstream source build.
# - -j2 cap for catkin build to stay under Docker Desktop's WSL2 memory budget
#   (template-heavy Ceres + g2o-style code OOMs on 8 GB default with -j$(nproc)).
# - dos2unix-strips text files (Windows checkout produces CRLF that breaks ROS
#   YAML parsers and bash scripts inside the container).

FROM ros:noetic-perception

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC
ENV CATKIN_WS=/root/catkin_ws

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git pkg-config wget unzip ca-certificates \
        libatlas-base-dev libeigen3-dev libgoogle-glog-dev libsuitesparse-dev \
        libceres-dev \
        python3-catkin-tools python3-osrf-pycommon \
        ros-noetic-cv-bridge ros-noetic-image-transport \
        ros-noetic-message-filters ros-noetic-tf \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p $CATKIN_WS/src/VINS-Fusion

# Bake VINS-Fusion source. Strip CRLF first (Windows checkout artifact).
COPY . $CATKIN_WS/src/VINS-Fusion/
WORKDIR $CATKIN_WS

RUN find $CATKIN_WS/src/VINS-Fusion -type f \
        \( -name "*.sh" -o -name "*.txt" -o -name "*.yaml" -o -name "*.cmake" -o -name "*.cpp" -o -name "*.h" \) \
        -exec sed -i 's/\r$//' {} +

# Build with -j2 (memory cap)
ENV TERM=xterm
ENV PYTHONIOENCODING=UTF-8
RUN /bin/bash -c "source /opt/ros/noetic/setup.bash \
    && catkin config --extend /opt/ros/noetic --cmake-args -DCMAKE_BUILD_TYPE=Release \
    && catkin build -j2 \
    && sed -i '/exec \"\$@\"/i source \"/root/catkin_ws/devel/setup.bash\"' /ros_entrypoint.sh"

WORKDIR /workspace
CMD ["/bin/bash"]
