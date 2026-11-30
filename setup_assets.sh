#!/usr/bin/env bash
# Fetch the Unitree Go1 model (MuJoCo Menagerie) into assets/unitree_go1
set -e
cd "$(dirname "$0")"
mkdir -p assets
if [ ! -d assets/_menagerie ]; then
  git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git assets/_menagerie
fi
rm -rf assets/unitree_go1
cp -r assets/_menagerie/unitree_go1 assets/unitree_go1
echo "Go1 model ready in assets/unitree_go1"
