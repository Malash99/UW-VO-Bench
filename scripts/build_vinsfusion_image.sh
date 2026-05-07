#!/usr/bin/env bash
# Build the VINS-Fusion Docker image (uwvo/vinsfusion:v1.0).
#
# Dockerfile + dockerignore live in docker/vinsfusion/ (git-tracked).
# Source is cloned to external/VINS-Fusion/ (gitignored).
#
# Usage: bash scripts/build_vinsfusion_image.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/external/VINS-Fusion"
DOCKERFILE="$ROOT/docker/vinsfusion/Dockerfile"
IGNORE_SRC="$ROOT/docker/vinsfusion/dockerignore"
TAG="uwvo/vinsfusion:v1.0"

if [ ! -d "$SRC" ]; then
    echo "VINS-Fusion source missing — clone it first:"
    echo "    git clone --depth 1 https://github.com/HKUST-Aerial-Robotics/VINS-Fusion.git $SRC"
    echo "    cd $SRC && git restore --source=HEAD :/   # works around 1 Windows-illegal filename in support_files/paper/"
    exit 1
fi

cp -f "$IGNORE_SRC" "$SRC/.dockerignore"

echo "Building $TAG …"
docker build -t "$TAG" -f "$DOCKERFILE" "$SRC"
echo "Done: $TAG"
