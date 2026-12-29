#!/usr/bin/env bash
# OpenFOAM 11 extracted from cached .deb after VM restart lost apt install.
# /opt/openfoam11 is a symlink to openfoam/of11-root/opt/openfoam11
. /opt/openfoam11/etc/bashrc 2>/dev/null
export LD_LIBRARY_PATH="$HOME/workspace/shadovane/gemini-safe-territory/openfoam/deps-root/usr/lib/x86_64-linux-gnu:$HOME/workspace/shadovane/gemini-safe-territory/openfoam/deps-root/usr/lib/x86_64-linux-gnu/openmpi/lib:$LD_LIBRARY_PATH"
