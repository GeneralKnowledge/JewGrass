# AI video benchmark on the laptop

Machine: NVIDIA GeForce GTX 1060 with Max-Q Design (6066 MB), 7782 MB RAM, 12 CPU threads; torch 2.10.0+cu126, diffusers 0.43.0.

| Model | Kind | Size and length | Steps | Status | Generate (min) | Min per video second | s/step | Hours for a 3.5-min song | GPU peak (MB) | RAM peak (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| sd-interp | i2v | 768x448, 120 fr @ 24 fps | 5/5 | ok | 1.6 | 0.31 | 15.7 | 0.9 | 5370 | 4102 |
| animatediff | t2v | 512x288, 40 fr @ 8 fps | 25/25 | ok | 60.2 | 12.0 | 143.1 | 41.7 | 6046 | 5387 |
| ltx | i2v | 512x288, 121 fr @ 24 fps | 40/40 | ok | 17.7 | 3.5 | 11.0 | 5.1 | 5060 | 5716 |
| cogvideox-2b | t2v | 720x480, 49 fr @ 8 fps | 0/50 | oom |  |  |  |  | 3704 | 4380 |

Hours for a 3.5-min song = denoising time only, as if the whole song were generated as back-to-back clips with the model kept loaded (decode and loading add to it).

**cogvideox-2b**: oom: `OutOfMemoryError: CUDA out of memory. Tried to allocate 262.00 MiB. GPU 0 has a total capacity of 5.92 GiB of which 248.50 MiB is free. Including non-PyTorch memory, this process has 5.67 GiB memory in use. Of the allocated memory 5.10 GiB is allocated by PyTorch, and 507.69 MiB is reserved by PyTor`

Continuation test (second clip started from the first clip's last frame, joined at the 5 s mark): ltx/continued.mp4
