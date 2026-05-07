# ORB-SLAM3 build image for UW-VO-Bench Stage VIO.
# Ubuntu 22.04 + OpenCV 4.5.4 (apt) + Eigen 3.4 + Pangolin v0.6 + ORB-SLAM3 baked in.
# Ubuntu 22.04 chosen because ORB-SLAM3 v1.0 hard-requires OpenCV >= 4.4 (20.04 has 4.2).
# Build context = external/ORB_SLAM3/  (project source baked into /opt/ORB_SLAM3).

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git pkg-config wget unzip ca-certificates \
        libopencv-dev libeigen3-dev \
        libgl1-mesa-dev libglew-dev libepoxy-dev \
        python3-dev \
        libboost-all-dev libssl-dev \
        libxkbcommon-dev wayland-protocols libegl1-mesa-dev libwayland-dev \
    && rm -rf /var/lib/apt/lists/*

# Pangolin v0.6 — last release with the API ORB-SLAM3 v1.0 expects.
WORKDIR /opt
RUN git clone --depth 1 --branch v0.6 https://github.com/stevenlovegrove/Pangolin.git \
    && cd Pangolin && mkdir build && cd build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_PANGOLIN_PYTHON=OFF \
    && make -j$(nproc) && make install && ldconfig \
    && cd /opt && rm -rf Pangolin/build

# Bake ORB-SLAM3 source. Build script handles DBoW2, g2o, Sophus, vocab, then ORB-SLAM3.
# The repo was checked out on Windows so .sh files have CRLF — strip with sed before exec.
# Cap parallelism at -j2 to stay under Docker Desktop's memory budget on Windows
# (template-heavy g2o/Eigen compiles can OOM with -j$(nproc) on default 8 GB allocation).
COPY . /opt/ORB_SLAM3
WORKDIR /opt/ORB_SLAM3
RUN find . -type f \( -name "*.sh" -o -name "*.txt" -o -name "*.yaml" -o -name "*.cmake" \) \
        -exec sed -i 's/\r$//' {} + \
    && sed -i -E 's/make -j[0-9]*/make -j2/g; s/make -j([[:space:]]|$)/make -j2\1/g' build.sh \
    && chmod +x build.sh build_ros.sh \
    && ./build.sh

ENV ORB_SLAM3_ROOT=/opt/ORB_SLAM3

# Pangolin's viewer thread needs an X display. xvfb-run hangs in containers
# (waits on SIGUSR1 from Xvfb that doesn't always fire), so we use a tiny
# custom wrapper that starts Xvfb, sleeps briefly, sets DISPLAY, and execs.
RUN apt-get update && apt-get install -y --no-install-recommends \
        xvfb \
    && rm -rf /var/lib/apt/lists/*

RUN printf '%s\n' \
    '#!/bin/sh' \
    'Xvfb :99 -screen 0 1280x1024x24 -nolisten tcp >/dev/null 2>&1 &' \
    'sleep 0.5' \
    'export DISPLAY=:99' \
    'exec "$@"' \
    > /usr/local/bin/with-xvfb && chmod +x /usr/local/bin/with-xvfb

WORKDIR /workspace
CMD ["/bin/bash"]
