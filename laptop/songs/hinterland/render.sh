#!/usr/bin/env bash
# Renders every Hinterland take through the laptop queue, then writes MP3s to transfer/hinterland/ in this repo.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../../.." && pwd); out="$repo/transfer/hinterland"
mkdir -p "$out"
gpu_idle() { # wait until no other process holds GPU memory (jobs started outside ~/band/q)
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do sleep 60; done
}
take() { # name bpm seed
  local name="hinterland-$1-$3"
  if [ ! -f ~/band/outputs/$name.wav ]; then
    gpu_idle
    ~/band/q ~/band/gen.sh "$here/$1.caption.txt" "$here/$1.lyrics.txt" 180 "$3" "$name" "$2"
  fi
  ffmpeg -loglevel error -y -i ~/band/outputs/$name.wav -codec:a libmp3lame -q:a 2 "$out/$name.mp3"
}
take woods 66 4101
take village 76 4101
take river 60 4101
take city 72 4101
take road 80 4101
take woods 66 4102
ls -l "$out"
