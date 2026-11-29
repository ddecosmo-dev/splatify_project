#!/bin/bash
# run this on your mac (not on delta): copies devin's dataset to delta
#   bash upload_data.sh <delta_username> /projects/bbXX/<delta_username>/splatify
# delta asks for your password + duo push
set -euo pipefail
user="$1"
remote_root="$2"
local_folder="${3:-$HOME/Downloads/abo-selected-20}"

# skip mac finder files; masks/meshes/models are copied too for later evaluation
rsync -av --exclude ".DS_Store" "$local_folder" \
    "$user@login.delta.ncsa.illinois.edu:$remote_root/data/"
