#!/usr/bin/env bash
# Build the ORB-SLAM3 Docker image (uwvo/orbslam3:v1.0).
#
# The Dockerfile + dockerignore live in docker/orbslam3/ (git-tracked).
# The ORB-SLAM3 source is cloned to external/ORB_SLAM3/ (gitignored).
# Docker requires the .dockerignore at the build-context root, so we copy it
# into external/ORB_SLAM3/.dockerignore before invoking docker build.
#
# Usage: bash scripts/build_orbslam3_image.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/external/ORB_SLAM3"
DOCKERFILE="$ROOT/docker/orbslam3/Dockerfile"
IGNORE_SRC="$ROOT/docker/orbslam3/dockerignore"
TAG="uwvo/orbslam3:v1.0"

if [ ! -d "$SRC" ]; then
    echo "ORB-SLAM3 source missing — clone it first:"
    echo "    git clone --depth 1 https://github.com/UZ-SLAMLab/ORB_SLAM3.git $SRC"
    exit 1
fi

cp -f "$IGNORE_SRC" "$SRC/.dockerignore"

echo "Building $TAG …"
docker build -t "$TAG" -f "$DOCKERFILE" "$SRC"
echo "Done: $TAG"
