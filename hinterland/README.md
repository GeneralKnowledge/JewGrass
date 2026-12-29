# Hinterland background music (Kaggle batch 1)

Gentle medieval instrumental pieces for the game Hinterland: no vocals, no drums, quiet, for playing low under
ambience. The game does all crossfading; this folder only produces individual songs.

8 places, each with one fixed key and tempo so its pieces blend: woods, village, river, city, road, meadow, moor,
night. 5 caption variants per place (different lead instruments), 180-240 s. `python3 build.py` writes
`tracks.yaml` (the Kaggle notebook format).

Batch 1 (Dec 29): 4 seeds each from 4201, XL turbo = 160 takes, about 9.4 h of music.

    python3 kaggle/laptop/kjob.py run JOB=render BRANCH=claude/project-thread-eqvetp \
      TRACKS_YAML=hinterland/tracks.yaml TAKES=4 FIRST_SEED=4201

The six laptop test takes (2B turbo) Reuben approved are in transfer/hinterland/ and laptop/songs/hinterland/.
