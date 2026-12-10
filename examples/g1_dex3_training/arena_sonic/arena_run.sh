#!/bin/bash
# Run one command in the Isaac Lab-Arena 0.3.1 image (isaaclab_arena:latest) on one GPU, headless, logged.
# Usage: ARENA_ROOT=<dir> [G1_EVAL_ROOT=<isaac eval data>] [ARENA_GPU=0] arena_run.sh <log name> '<command>'
# The command runs in /workspaces/isaaclab_arena. Mounts: Arena clone ($ARENA_SRC, default ~/work/IsaacLab-Arena),
# this repo's examples/g1_dex3_training at /code, GR00T-WholeBodyControl ($GEAR_SRC) at /gear, $G1_EVAL_ROOT at
# /g1_isaac_eval (read-only), $ARENA_ROOT/{models,datasets,eval}. Kit shader cache, downloaded S3 assets (/tmp/https)
# and the OptiX cache persist under $ARENA_ROOT/cache/persist (startup ~11 min -> ~1-2 min).
# Narrower than Arena's docker/run_docker.sh: one GPU, no --privileged, no docker.sock. RM=" " keeps the container.
# AUTODATA_SRC=<AutoData checkout> mounts it read-only at /autodata and appends it to PYTHONPATH.
set -euo pipefail
NAME=$1; CMD=$2
A=${ARENA_ROOT:?set ARENA_ROOT}
CODE=$(cd "$(dirname "$0")/.." && pwd)
SRC=${ARENA_SRC:-$HOME/work/IsaacLab-Arena}
GEAR=${GEAR_SRC:-$HOME/work/GR00T-WholeBodyControl}
EVAL=${G1_EVAL_ROOT:-$A/g1_isaac_eval}
U=$(id -un)
AD_MOUNT=(); AD_PATH=
if [ -n "${AUTODATA_SRC:-}" ]; then AD_MOUNT=(-v "$AUTODATA_SRC:/autodata:ro"); AD_PATH=:/autodata; fi
mkdir -p $A/cache/persist/{kit_cache,tmp_https,optix} $A/logs $A/models $A/datasets $A/eval $EVAL
docker run ${RM:---rm} --name arena-$NAME \
  --gpus "\"device=${ARENA_GPU:-0}\"" --runtime=nvidia --net=host --ipc=host \
  --ulimit memlock=-1 --ulimit stack=-1 \
  -v $SRC:/workspaces/isaaclab_arena \
  -v $A/models:/models -v $A/datasets:/datasets -v $A/eval:/eval \
  -v $CODE:/code:ro -v $GEAR:/gear:ro -v $EVAL:/g1_isaac_eval:ro "${AD_MOUNT[@]}" \
  -e PYTHONPATH=/code -e GEAR_ROOT=/gear \
  -v $A/cache:/home/$U/.cache \
  -v $A/cache/persist/kit_cache:/isaac-sim/kit/cache -v $A/cache/persist/tmp_https:/tmp/https \
  -v $A/cache/persist/optix:/var/tmp/OptixCache_$U \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES \
  -e DOCKER_RUN_USER_ID=$(id -u) -e DOCKER_RUN_USER_NAME=$U \
  -e DOCKER_RUN_GROUP_ID=$(id -g) -e DOCKER_RUN_GROUP_NAME=$(id -gn) \
  -e ISAACLAB_PATH=/workspaces/isaaclab_arena/submodules/IsaacLab \
  isaaclab_arena:latest "cd /workspaces/isaaclab_arena && export PYTHONPATH=/code$AD_PATH:\$PYTHONPATH GEAR_ROOT=/gear && $CMD" \
  2>&1 | tee $A/logs/$NAME.log
