# AI video benchmark (GTX 1060)

Which open video model can make real moving footage for the music videos on
the band laptop? This folder generates **the same 5-second scene** with each
candidate and records how long it takes, how much GPU memory and RAM it needs,
the clip itself, and whether a clip can be continued from its own last frame.

The scene (`scene.yaml`) is dawn in a Highland glen with ruined crofts, in the
surreal, animated, illustrated look Reuben chose (not live action), from
Deed to the Glen. Image-to-video models all start from the same SD 1.5
keyframe (`bench.py keyframe`). Text-to-video models get the prompt alone.

| Name | Model | Kind | Output |
|---|---|---|---|
| `animatediff` | AnimateDiff v3 on SD 1.5 | text-to-video | 512x288, 40 frames at 8 fps |
| `ltx` | LTX-Video 2B | image-to-video | 768x416, 121 frames at 24 fps |
| `cogvideox-2b` | CogVideoX 2B | text-to-video (2B has no image input) | 720x480, 49 frames at 8 fps |
| `wan21-1.3b` | Wan 2.1 T2V 1.3B | text-to-video | 832x480, 81 frames at 16 fps |
| `wan22-5b` | Wan 2.2 TI2V 5B | image-to-video | 832x480, 121 frames at 24 fps |
| `framepack` | FramePack I2V (HunyuanVideo 13B) | image-to-video, extends itself | 640x384, 150 frames at 30 fps |

## Running it on the laptop

```bash
bash video/bench/setup.sh        # once: own venv in ~/band/tools/videobench (ACE-Step untouched)
bash video/bench/run.sh          # all models, cheapest first; or: run.sh ltx wan21-1.3b
```

Results go to `~/band/videobench/`: `report.md` (table), `compare.mp4` (all
clips side by side), `contact.jpg` (first, middle and last frames), and per
model `clip.mp4` and `result.json`. For `ltx` and `wan22-5b`, `continued.mp4`
is the clip plus a second one started from its last frame, to judge the seam.

`run.sh` downloads first (with retries), then runs each model under
`~/band/.gpu.lock`, at low priority, capped at `BENCH_MEM` RAM (default 24G;
`heavy.sh`'s 6G is too small) and `BENCH_HOURS` per model (default 2.5). A run
that hits the time limit or runs out of memory still records its seconds per
step, so the report can estimate a full clip.

Downloads total roughly 150 GB, mostly the text encoders, which are stored in
fp32: Wan's is 22 GB. Weights go to `~/band/models/hf` (`HF_HOME`).

## How the models fit a 6 GB Pascal card

- **All GPU maths in fp32.** Pascal has no bf16, and fp16 runs at 1/64 speed
  (ACE-Step also got NaNs from fp16 on this card).
- **The text encoder runs first, on the CPU, in bf16**, and is freed before
  the video model loads. Through the pipeline loader, transformers ignores
  the dtype and loads it as fp32, which is 22 GB for Wan, so `load_sub` loads
  the encoders directly.
- **The video model streams from RAM to the GPU one block at a time**
  (diffusers group offloading), and the VAE decodes in tiles.
- **FramePack** is 13B (26 GB in bf16, which can't be stored as fp32 in RAM):
  it stays bf16 in RAM and each layer is widened to fp32 on the GPU just before
  it runs (`widen_on_gpu`).

Expect FramePack to be very slow or to fail on this card: its README lists
RTX 30, 40 and 50 only, and says GTX 10-series is untested. That is still a
result.

## Checked in the cloud (CPU, tiny settings, `--smoke`)

These pass end to end: the keyframe; `animatediff`; `wan21-1.3b` (text
encoded on CPU, then streamed); `ltx` and `ltx --continue` (image-to-video
from the keyframe, then from its own last frame); `report`. `cogvideox-2b`,
`wan22-5b` and `framepack` share these code paths but were not downloaded
here (35 to 70 GB each). Their first laptop run is their test, and a failure
is recorded and the next model runs.
