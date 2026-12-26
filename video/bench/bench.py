"""AI video model benchmark: the same 5-second scene from each candidate model,
on the band laptop's GTX 1060 (Pascal, 6 GB, no usable fp16/bf16 maths).

  python bench.py list
  python bench.py fetch MODEL            # download weights only (retry-safe)
  python bench.py keyframe               # out/keyframe.png from SD 1.5 (shared start image)
  python bench.py run MODEL [--smoke] [--device cuda|cpu]
  python bench.py report                 # out/report.md, out/compare.mp4, out/contact.jpg

Every run writes out/<model>/result.json as it goes (one line of timing per
denoising step), so a run that is killed by the time limit or runs out of
memory still says how far it got and how long a full clip would take.

How the models are made to fit (see README.md for why):
  * all maths in fp32: Pascal has no bf16 and runs fp16 at 1/64 speed (the
    ACE-Step work also got NaNs from fp16 on this card);
  * the text encoder runs first, on the CPU, then is thrown away, so the text
    encoder and the video model are never in RAM together;
  * weights stay 16-bit and each layer is widened to fp32 on the GPU just
    before it runs, which halves their memory (the laptop has 8 GB of RAM);
  * models up to ~4 GB in 16-bit sit whole on the GPU (`whole`); bigger ones
    stream from RAM to the GPU block by block (diffusers group offloading);
  * the T5-class text encoders (9-11 GB) run on the CPU within a small RAM
    budget, the rest read from disk layer by layer; the prompt embeddings are
    cached in $BENCH_OUT/embeds/ so each prompt is encoded once. All local.
"""
import argparse
import gc
import json
import os
import platform
import resource
import sys
import threading
import time
import traceback

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("BENCH_OUT", os.path.join(HERE, "out"))
SCENE = yaml.safe_load(open(os.path.join(HERE, "scene.yaml")))

# Each model: what it is, where its weights are, and how we run it here.
# steps are close to each model's own defaults, shortened where the default is
# far above what a 1060 can do in an evening; the report states them.
MODELS = {
    "animatediff": dict(
        what="AnimateDiff v3 motion module on SD 1.5 (text-to-video, 16-frame windows stitched)",
        repo="stable-diffusion-v1-5/stable-diffusion-v1-5", adapter="guoyww/animatediff-motion-adapter-v1-5-3",
        kind="t2v", width=512, height=288, frames=40, fps=8, steps=25, guidance=7.5, store="fp16", whole=True),
    "ltx": dict(
        what="LTX-Video 2B (image-to-video)",
        repo="Lightricks/LTX-Video", kind="i2v", width=512, height=288, frames=121, fps=24,  # 768x416 ran out of GPU memory
        steps=40, guidance=3.0, store="bf16", whole=True),
    "cogvideox-2b": dict(
        what="CogVideoX 2B (text-to-video; the 2B has no image-to-video)",
        repo="zai-org/CogVideoX-2b", kind="t2v", width=512, height=320, frames=49, fps=8,  # 720x480 ran out of GPU memory in attention
        steps=50, guidance=6.0, store="bf16", whole=True),
    "wan21-1.3b": dict(
        what="Wan 2.1 T2V 1.3B (text-to-video)",
        repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", kind="t2v", width=832, height=480, frames=81, fps=16,
        steps=30, guidance=5.0, store="bf16", whole=True),
    "wan22-5b": dict(
        what="Wan 2.2 TI2V 5B (image-to-video)",
        repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers", kind="i2v", width=832, height=480, frames=121, fps=24,
        steps=30, guidance=5.0, store="bf16"),
    "framepack": dict(
        what="FramePack I2V (HunyuanVideo 13B, next-frame packing)",
        repo="hunyuanvideo-community/HunyuanVideo", transformer="lllyasviel/FramePackI2V_HY",
        image_encoder="lllyasviel/flux_redux_bfl", kind="i2v", width=640, height=384, frames=150, fps=30,
        steps=25, guidance=10.0, store="bf16"),
}
MODELS["ltx095"] = dict(MODELS["ltx"], what="LTX-Video 0.9.5 2B (image-to-video; newer release, same text encoder)",
                        repo="Lightricks/LTX-Video-0.9.5", embeds="ltx", decode_timestep=0.05,
                        decode_noise_scale=0.025)
MODELS["sd-interp"] = dict(
    what="Baseline: SD 1.5 keyframes (each an img2img step on from the last, slowly pushing in), "
         "motion filled in by frame interpolation (ffmpeg minterpolate)",
    repo="stable-diffusion-v1-5/stable-diffusion-v1-5", kind="i2v", width=768, height=448, frames=120, fps=24,
    steps=30, guidance=7.0, store="fp32", keys=6, strength=0.35, push=0.04)
ORDER = ["sd-interp", "animatediff", "ltx", "cogvideox-2b", "wan21-1.3b", "wan22-5b", "framepack"]


# ---------------------------------------------------------------- measuring

class Meter:
    """Peak GPU memory (torch and nvidia-smi), peak process RSS, lowest free RAM."""

    def __init__(self, torch, device):
        self.torch, self.device = torch, device
        self.smi_peak_mb = 0
        self.min_avail_mb = 1e12
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        import subprocess
        while not self._stop.is_set():
            if self.device == "cuda":
                try:
                    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                         capture_output=True, text=True, timeout=5).stdout
                    self.smi_peak_mb = max(self.smi_peak_mb, int(out.split()[0]))
                except Exception:
                    pass
            try:
                for ln in open("/proc/meminfo"):
                    if ln.startswith("MemAvailable"):
                        self.min_avail_mb = min(self.min_avail_mb, int(ln.split()[1]) / 1024)
            except Exception:
                pass
            self._stop.wait(1.0)

    def snapshot(self):
        d = {"rss_peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
             "ram_min_available_mb": round(self.min_avail_mb)}
        if self.device == "cuda":
            t = self.torch.cuda
            d.update(vram_torch_peak_mb=round(t.max_memory_allocated() / 2**20),
                     vram_reserved_peak_mb=round(t.max_memory_reserved() / 2**20),
                     vram_smi_peak_mb=self.smi_peak_mb)
        return d

    def stop(self):
        self._stop.set()


def env_info(torch):
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cpu_threads": os.cpu_count(), "host": platform.node()}
    try:
        import diffusers
        import transformers
        info.update(diffusers=diffusers.__version__, transformers=transformers.__version__)
    except Exception:
        pass
    try:
        info["ram_total_mb"] = round(int(open("/proc/meminfo").readline().split()[1]) / 1024)
    except Exception:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, vram_total_mb=round(p.total_memory / 2**20),
                    compute_capability=f"{p.major}.{p.minor}", cuda=torch.version.cuda)
    return info


class Result:
    """result.json, rewritten after every change so a killed run leaves its data."""

    def __init__(self, name, cfg):
        self.dir = os.path.join(OUT, name)
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "result.json")
        self.d = {"model": name, "what": cfg["what"], "status": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "settings": {k: cfg[k] for k in ("kind", "width", "height", "frames", "fps", "steps", "guidance", "store")},
                  "times_s": {}, "step_s": []}
        self.save()

    def save(self):
        tmp = self.path + ".tmp"
        json.dump(self.d, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path)


# ---------------------------------------------------------------- loading tricks

def widen_on_gpu(torch, module, storage):
    """Keep `module`'s weights in `storage` (16-bit) and compute in fp32.

    Linear/Conv/Embedding layers are widened just before they run (diffusers
    layerwise casting); everything else that owns weights (norms, scale/shift
    tables, rotary buffers) is small and is simply made fp32 for good."""
    from diffusers.hooks import apply_layerwise_casting
    from diffusers.hooks._common import _GO_LC_SUPPORTED_PYTORCH_LAYERS as CASTED
    for m in module.modules():
        if isinstance(m, CASTED):
            continue
        for p in m.parameters(recurse=False):
            if p.is_floating_point():
                p.data = p.data.float()
        for name, b in list(m._buffers.items()):
            if b is not None and b.is_floating_point():
                m._buffers[name] = b.float()
    apply_layerwise_casting(module, storage_dtype=storage, compute_dtype=torch.float32, skip_modules_pattern=())

    # Some models cast their input to the layer's *stored* dtype first (Wan's time embedder does
    # `timestep.to(next(parameters()).dtype)`), which is 16-bit here; widen such inputs to fp32 too.
    def to_fp32(_m, args):
        return tuple(a.float() if torch.is_tensor(a) and a.dtype in (torch.bfloat16, torch.float16) else a
                     for a in args)
    for m in module.modules():
        if isinstance(m, CASTED):
            m.register_forward_pre_hook(to_fp32)


def stream_to_gpu(torch, module, device, leaf=False):
    """Group offloading: the model lives in RAM and moves to the GPU a block at a time.
    leaf=True gives every layer its own hook; needed for VAEs, whose tiled encode/decode
    calls inner modules directly and bypasses the block-level hooks."""
    from diffusers.hooks import apply_group_offloading
    if leaf:
        apply_group_offloading(module, onload_device=torch.device(device), offload_device=torch.device("cpu"),
                               offload_type="leaf_level")
    else:
        apply_group_offloading(module, onload_device=torch.device(device), offload_device=torch.device("cpu"),
                               offload_type="block_level", num_blocks_per_group=1)


def chunk_feed_forward(torch, module, tokens=1024):
    """Run every FeedForward in `module` over the sequence `tokens` at a time.
    The FF is per token, so the result is identical; only the 4x-wide fp32
    intermediate shrinks (CogVideoX-2B and LTX ran out of the 6 GB card there,
    and their blocks have no built-in set_chunk_feed_forward)."""
    from diffusers.models.attention import FeedForward
    for m in module.modules():
        if not isinstance(m, FeedForward):
            continue
        orig = m.forward

        def fwd(hidden_states, *a, _orig=orig, **k):
            if hidden_states.dim() != 3 or hidden_states.shape[1] <= tokens:
                return _orig(hidden_states, *a, **k)
            return torch.cat([_orig(h, *a, **k) for h in hidden_states.split(tokens, dim=1)], dim=1)
        m.forward = fwd


def free_denoiser(torch, pipe):
    """After the last step, drop the transformer/UNet weights from the GPU so the VAE decode
    has the card (LTX finished all 40 steps at 512x288, then ran out of memory decoding
    with the 4.5 GB transformer still resident). Storage is freed in place because the
    pipelines keep their own references to the model until __call__ returns."""
    for n in ("transformer", "transformer_2", "unet"):
        m = getattr(pipe, n, None)
        if m is None:
            continue
        for t in list(m.parameters()) + list(m.buffers()):
            t.data = torch.empty(0, dtype=t.dtype, device="cpu")
    gc.collect()
    torch.cuda.empty_cache()


def place(torch, pipe, names, device, storage, whole=False):
    """Put each video-stage component on the GPU in the cheapest way that fits.
    The VAE is always fp32 (small, and decoding is where 16-bit maths breaks)."""
    for n in names:
        m = getattr(pipe, n, None)
        if m is None:
            continue
        if n == "vae":
            m.float()
            for f in ("enable_tiling", "enable_slicing"):
                if hasattr(m, f):
                    try:
                        getattr(m, f)()
                    except Exception:
                        pass
        elif storage is not torch.float32:
            widen_on_gpu(torch, m, storage)
        if n == "transformer":
            chunk_feed_forward(torch, m)
        if device == "cpu":
            continue
        if whole and n != "vae":  # the VAE streams: it is only needed once, at the end
            m.to(device)
        else:
            stream_to_gpu(torch, m, device, leaf=(n == "vae"))


def load_sub(repo, sub, dtype, **more):
    """One component of a pipeline repo, loaded straight in `dtype`. (Through the
    pipeline loader, transformers models ignore the dtype and come in as fp32:
    22 GB for Wan's text encoder.)"""
    import importlib
    from huggingface_hub import hf_hub_download
    lib, cls = json.load(open(hf_hub_download(repo, "model_index.json")))[sub]
    C = getattr(importlib.import_module(lib), cls)
    kw = {"dtype": dtype} if lib == "transformers" else {"torch_dtype": dtype}
    return C.from_pretrained(repo, subfolder=sub, **kw, **more)


def converted_copy(repo, sub, dtype):
    """A one-time copy of a pipeline component's weights in `dtype`, in ~1 GB shards, made one
    tensor at a time. Some text encoders ship as fp32 (LTX's T5 is 19 GB): loading those under
    the laptop's RAM cap means converting in memory while the cap evicts the files being read,
    which thrashes for hours. From a copy already in the right dtype the loader can leave the
    layers that don't fit on disk and read them in place. Returns the folder to load from."""
    import glob
    import shutil
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    src = os.path.join(snapshot_download(repo, allow_patterns=[f"{sub}/*"]), sub)
    files = sorted(glob.glob(os.path.join(src, "*.safetensors")))
    import torch
    on_disk = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    with safe_open(files[0], "pt") as f:
        biggest = max(f.keys(), key=lambda k: f.get_slice(k).get_shape() and
                      __import__("math").prod(f.get_slice(k).get_shape()))
        if on_disk.get(f.get_slice(biggest).get_dtype()) == dtype:
            return src  # already stored in the right dtype
    tag = str(dtype).split(".")[-1]
    dst = os.path.join(os.environ.get("BENCH_CONVERTED", os.path.expanduser("~/band/models/converted")),
                       repo.replace("/", "--"), f"{sub}-{tag}")
    if os.path.exists(os.path.join(dst, "model.safetensors.index.json")):
        return dst
    os.makedirs(dst, exist_ok=True)
    for extra in os.listdir(src):
        if not extra.endswith(".safetensors") and not extra.endswith(".index.json"):
            shutil.copy(os.path.join(src, extra), dst)
    weight_map, part, size, n = {}, {}, 0, 0

    def flush():
        nonlocal part, size, n
        if part:
            n += 1
            name = f"model-{n:05d}.safetensors"
            save_file(part, os.path.join(dst, name), metadata={"format": "pt"})
            weight_map.update({k: name for k in part})
            part, size = {}, 0
            gc.collect()
    for fn in files:
        with safe_open(fn, "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                t = t.to(dtype) if t.is_floating_point() else t
                part[k] = t.contiguous()
                size += t.numel() * t.element_size()
                if size > 2**30:
                    flush()
    flush()
    json.dump({"metadata": {}, "weight_map": weight_map},
              open(os.path.join(dst, "model.safetensors.index.json"), "w"))
    return dst


def prefetch_blocks(model, folder):
    """The laptop's only disk is a 5400 rpm HDD. Weights left on disk are read through mmap page
    faults, about 80 random 4-5 KB reads a second (0.4 MB/s): hours for a 9 GB text encoder.
    Instead, just before each transformer block runs, read that block's bytes from the
    safetensors files in large sequential chunks (~80 MB/s) so the page faults hit the cache,
    and drop them from the cache once the block is done."""
    import struct
    import torch
    files = {}
    ranges = {}
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".safetensors"):
            continue
        path = os.path.join(folder, fn)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                ranges[k] = (path, 8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1])

    def spans(keys):
        by_file = {}
        for k in keys:
            p, a, b = ranges[k]
            by_file.setdefault(p, []).append((a, b))
        out = []
        for p, rs in by_file.items():
            rs.sort()
            a0, b0 = rs[0]
            for a, b in rs[1:]:
                if a - b0 > 8 << 20:  # gap over 8 MB: start a new span
                    out.append((p, a0, b0))
                    a0 = a
                b0 = max(b0, b)
            out.append((p, a0, b0))
        return out

    def warm(sp):
        for p, a, b in sp:
            fd = files.setdefault(p, os.open(p, os.O_RDONLY))
            pos = a
            while pos < b:
                got = os.pread(fd, min(16 << 20, b - pos), pos)
                if not got:
                    break
                pos += len(got)

    def drop(sp):
        for p, a, b in sp:
            try:
                os.posix_fadvise(files[p], a, b - a, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
    covered = set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 8:
            for i, blk in enumerate(mod):
                pre = f"{name}.{i}."
                keys = [k for k in ranges if k.startswith(pre)]
                if not keys:
                    continue
                covered.update(keys)
                sp = spans(keys)
                blk.register_forward_pre_hook(lambda *_, sp=sp: warm(sp))
                blk.register_forward_hook(lambda *_, sp=sp: drop(sp))
    rest = spans([k for k in ranges if k not in covered])
    model.register_forward_pre_hook(lambda *_: warm(rest))
    return len(covered), len(ranges)


def encode_on_cpu(torch, pipe_cls, repo, enc_names, encode, storage):
    """Run only the text encoder(s), on the CPU, and return the embeddings.
    They stay 16-bit and compute in bf16 there: the CPU has bf16 maths (only the
    1060 lacks it), and the 13B-class encoders would not fit in RAM as fp32."""
    kw = {k: None for k in ("transformer", "unet", "vae", "image_encoder", "motion_adapter", "transformer_2",
                            "image_processor", "feature_extractor") if k in pipe_cls.__init__.__code__.co_varnames}
    budget = os.environ.get("BENCH_ENC_RAM", "512MiB")  # nearly all of it read from disk, block by block
    for n in enc_names:
        # Within a small RAM budget: the layers that don't fit stay on disk (accelerate offload)
        # and are read in one at a time while the prompt is encoded. Slow, but it runs locally in
        # 8 GB with a 9-11 GB text encoder.
        import importlib
        from huggingface_hub import hf_hub_download
        lib, cls = json.load(open(hf_hub_download(repo, "model_index.json")))[n]
        C = getattr(importlib.import_module(lib), cls)
        src = converted_copy(repo, n, storage)
        kw[n] = C.from_pretrained(src, dtype=storage, device_map="auto", max_memory={"cpu": budget},
                                  offload_folder=os.path.join(OUT, "offload", n)).eval()
        print(f"{n}: prefetching {'%d of %d' % prefetch_blocks(kw[n], src)} tensors block by block", flush=True)
    pipe = pipe_cls.from_pretrained(repo, **kw)
    with torch.no_grad():
        out = encode(pipe)
    out = {k: (v.float() if hasattr(v, "float") and v.is_floating_point() else v) for k, v in out.items()}
    del pipe, kw
    gc.collect()
    return out


# ---------------------------------------------------------------- the models

def embed_key():
    """Saved embeddings are only valid for the exact prompt and negative prompt."""
    import hashlib
    return hashlib.sha1((SCENE["prompt"] + "\0" + SCENE["negative"]).encode()).hexdigest()[:12]


def embed_path(name):
    name = MODELS.get(name, {}).get("embeds", name)  # models sharing a text encoder share the cache
    """Prompt embeddings are computed on this machine (`bench.py embed MODEL`) and cached with the results."""
    return os.path.join(OUT, "embeds", f"{name}.pt")


def run_sd_interp(device, smoke):
    """Reuben's cheaper idea as a baseline: a handful of SD 1.5 keyframes, then interpolation.
    Keyframe 0 is the shared keyframe; each next one is the last, zoomed in a little and passed
    through img2img at low strength, so the shot holds while details drift. ffmpeg's
    motion-compensated interpolation fills 24 fps between them."""
    import subprocess
    import torch
    from PIL import Image
    from diffusers import StableDiffusionImg2ImgPipeline
    cfg = dict(MODELS["sd-interp"])
    if smoke:
        cfg.update(width=256, height=160, steps=4, keys=3)
    res = Result("sd-interp" + ("-smoke" if smoke else ""), cfg)
    res.d["env"] = env_info(torch)
    meter = Meter(torch, device)
    W, H, K = cfg["width"], cfg["height"], cfg["keys"]
    t0 = time.time()
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(cfg["repo"], torch_dtype=torch.float32,
                                                          safety_checker=None, requires_safety_checker=False)
    pipe.to(device)
    if device == "cuda":
        pipe.enable_attention_slicing()
    res.d["times_s"]["load"] = round(time.time() - t0, 1)
    t1 = time.time()
    img = Image.open(os.path.join(OUT, "keyframe.png")).convert("RGB").resize((W, H), Image.LANCZOS)
    keys = [img]
    for k in range(1, K):
        z = cfg["push"]
        crop = img.crop((int(W * z / 2), int(H * z / 2), int(W * (1 - z / 2)), int(H * (1 - z / 2))))
        g = torch.Generator("cpu").manual_seed(SCENE["seed"] + k)
        last = [time.time()]
        img = pipe(SCENE["prompt"], negative_prompt=SCENE["negative"], image=crop.resize((W, H), Image.LANCZOS),
                   strength=cfg["strength"], num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"],
                   generator=g).images[0]
        res.d["step_s"].append(round(time.time() - last[0], 2))  # here: seconds per keyframe
        res.d.update(meter.snapshot())
        res.save()
        keys.append(img)
    kd = os.path.join(res.dir, "keys")
    os.makedirs(kd, exist_ok=True)
    for k, im in enumerate(keys):
        im.save(os.path.join(kd, f"{k:03d}.png"))
    seconds = cfg["frames"] / cfg["fps"]
    key_fps = (K - 1) / seconds
    mp4 = os.path.join(res.dir, "clip.mp4")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-framerate", f"{key_fps:.4f}", "-i",
                    os.path.join(kd, "%03d.png"), "-vf",
                    f"minterpolate=fps={cfg['fps']}:mi_mode=mci:mc_mode=aobmc:vsbmc=1,format=yuv420p",
                    "-c:v", "libx264", "-crf", "18", mp4], check=True)
    for tag, k in (("first", 0), ("mid", K // 2), ("last", K - 1)):
        keys[k].save(os.path.join(res.dir, f"{tag}.jpg"), quality=90)
    keys[-1].save(os.path.join(res.dir, "last.png"))
    res.d["times_s"]["generate"] = round(time.time() - t1, 1)
    res.d.update(meter.snapshot(), status="ok", frames_out=cfg["frames"], seconds_out=round(seconds, 2),
                 finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                 note="step_s here = seconds per SD keyframe; steps column = keyframes")
    res.d["settings"]["steps"] = K - 1
    res.d["minutes_per_video_second"] = round(res.d["times_s"]["generate"] / 60 / seconds, 2)
    res.save()
    meter.stop()
    print(json.dumps({k: res.d[k] for k in ("model", "status", "times_s", "minutes_per_video_second")}))


def run_model(name, device, smoke, cont=False, embed_only=False):
    if name == "sd-interp":
        return run_sd_interp(device, smoke)
    import torch
    from PIL import Image
    from diffusers.utils import export_to_video

    cfg = dict(MODELS[name])
    if smoke:  # tiny settings: checks the plumbing in a few minutes on a CPU
        cfg.update(width=min(cfg["width"], 256) // 32 * 32, height=min(cfg["height"], 160) // 32 * 32,
                   steps=2)
        cfg["frames"] = {"animatediff": int(os.environ.get("SMOKE_AD_FRAMES", 16)), "ltx": 9, "cogvideox-2b": 9, "wan21-1.3b": 5, "wan22-5b": 5,
                         "framepack": 9}[name]
    tag = name + ("-smoke" if smoke else "")
    res = Result(tag + ("-cont" if cont else ""), cfg)
    torch.manual_seed(SCENE["seed"])
    res.d["env"] = env_info(torch)
    res.save()
    meter = Meter(torch, device)
    gen = torch.Generator("cpu").manual_seed(SCENE["seed"])
    W, H, F = cfg["width"], cfg["height"], cfg["frames"]
    prompt, neg = SCENE["prompt"], SCENE["negative"]
    image = None
    if cfg["kind"] == "i2v" and not embed_only:
        # a continuation starts from the last frame of this model's own first clip
        kp = os.path.join(OUT, tag, "last.png") if cont else os.path.join(OUT, "keyframe.png")
        if not os.path.exists(kp):
            raise SystemExit(f"missing {kp}: run `bench.py keyframe` (or the first clip) first")
        image = Image.open(kp).convert("RGB").resize((W, H), Image.LANCZOS)

    t_start = time.time()
    last = [time.time()]

    def on_step(pipe, i, t, kw):
        now = time.time()
        res.d["step_s"].append(round(now - last[0], 2))
        last[0] = now
        res.d.update(meter.snapshot())
        res.save()
        if device == "cuda" and i + 1 >= (getattr(pipe, "num_timesteps", None) or cfg["steps"]):
            free_denoiser(torch, pipe)
        return kw

    fp32 = torch.float32
    storage = {"fp32": fp32, "bf16": torch.bfloat16, "fp16": torch.float16}[cfg["store"]]
    t0 = time.time()

    if name == "animatediff":
        from diffusers import AnimateDiffPipeline, DDIMScheduler, MotionAdapter
        from diffusers import UNet2DConditionModel, UNetMotionModel
        adapter = MotionAdapter.from_pretrained(cfg["adapter"], torch_dtype=storage)
        unet2d = UNet2DConditionModel.from_pretrained(cfg["repo"], subfolder="unet", torch_dtype=storage)
        # Merging SD's UNet with the motion module builds a fresh, randomly initialised model in fp32
        # on the CPU (~5.5 GB, minutes of init) before copying weights in: on the 8 GB laptop that
        # alone went into swap. Build it straight on the GPU, in 16-bit, instead.
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(storage)
        try:
            with torch.device(device):
                unet = UNetMotionModel.from_unet2d(unet2d, adapter)
        finally:
            torch.set_default_dtype(old_dtype)
        del unet2d
        gc.collect()
        pipe = AnimateDiffPipeline.from_pretrained(cfg["repo"], unet=unet, motion_adapter=adapter,
                                                   torch_dtype=storage)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, beta_schedule="linear",
                                                   clip_sample=False, timestep_spacing="linspace", steps_offset=1)
        if F > 16:
            pipe.enable_free_noise(context_length=16, context_stride=4)
            # the ResNet blocks otherwise see all frames x 2 (guidance) at once: too much for 6 GB
            pipe.enable_free_noise_split_inference(spatial_split_size=256, temporal_split_size=8)
            # diffusers' mid block calls its resnets positionally, which the split wrapper can't split
            # (it would run nothing): unwrap those
            from diffusers.pipelines.free_noise_utils import SplitInferenceModule
            mb = pipe.unet.mid_block
            for name in ("resnets", "attentions", "motion_modules"):
                mods = getattr(mb, name, None)
                if mods is not None:
                    for k in range(len(mods)):
                        if isinstance(mods[k], SplitInferenceModule):
                            mods[k] = mods[k].module
        # CLIP is small: keep it plain fp32 (the pipeline casts the prompt embeddings to the text
        # encoder's dtype, and they must reach the UNet as fp32)
        pipe.text_encoder.float().to(device)
        place(torch, pipe, ["unet", "vae"], device, storage, cfg.get("whole", False))
        # 16 frames x 2 (guidance) through each feed-forward layer at once needed 1.8 GB more than the
        # 6 GB card had: run the feed-forwards in chunks and the attention in slices instead
        pipe.unet.enable_forward_chunking(chunk_size=1, dim=1)
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
        res.d["times_s"]["load"] = round(time.time() - t0, 1)
        t1 = time.time()
        frames = pipe(prompt=prompt, negative_prompt=neg, num_frames=F, width=W, height=H,
                      num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"], generator=gen,
                      callback_on_step_end=on_step).frames[0]

    else:
        if name in ("ltx", "ltx095"):
            from diffusers import LTXImageToVideoPipeline as P

            def enc(p):
                pe, pm, ne, nm = p.encode_prompt(prompt, neg, do_classifier_free_guidance=True, device="cpu",
                                                 dtype=torch.bfloat16, max_sequence_length=128)
                return dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne,
                            negative_prompt_attention_mask=nm)
            enc_names, vid_names = ["text_encoder"], ["transformer", "vae"]
            call = dict(image=image, width=W, height=H, num_frames=F, frame_rate=cfg["fps"])
            for k in ("decode_timestep", "decode_noise_scale"):
                if k in cfg:
                    call[k] = cfg[k]
        elif name == "cogvideox-2b":
            from diffusers import CogVideoXPipeline as P

            def enc(p):
                pe, ne = p.encode_prompt(prompt, neg, do_classifier_free_guidance=True, device="cpu", dtype=torch.bfloat16)
                return dict(prompt_embeds=pe, negative_prompt_embeds=ne)
            enc_names, vid_names = ["text_encoder"], ["transformer", "vae"]
            call = dict(width=W, height=H, num_frames=F, use_dynamic_cfg=True)
        elif name in ("wan21-1.3b", "wan22-5b"):
            if cfg["kind"] == "i2v":
                from diffusers import WanImageToVideoPipeline as P
            else:
                from diffusers import WanPipeline as P

            def enc(p):
                pe, ne = p.encode_prompt(prompt, neg, do_classifier_free_guidance=True, device="cpu", dtype=torch.bfloat16)
                return dict(prompt_embeds=pe, negative_prompt_embeds=ne)
            enc_names, vid_names = ["text_encoder"], ["transformer", "transformer_2", "vae", "image_encoder"]
            call = dict(width=W, height=H, num_frames=F)
            if image is not None:
                call["image"] = image
        elif name == "framepack":
            from diffusers import HunyuanVideoFramepackPipeline as P

            def enc(p):
                pe, pp, pm = p.encode_prompt(prompt, prompt, device="cpu", dtype=torch.bfloat16)
                return dict(prompt_embeds=pe, pooled_prompt_embeds=pp, prompt_attention_mask=pm)
            enc_names, vid_names = ["text_encoder", "text_encoder_2"], ["transformer", "vae", "image_encoder"]
            call = dict(image=image, width=W, height=H, num_frames=F, latent_window_size=9,
                        sampling_type="inverted_anti_drifting")
        else:
            raise SystemExit(f"unknown model {name}")

        if embed_only:
            e = encode_on_cpu(torch, P, MODELS[cfg["embeds"]]["repo"] if cfg.get("embeds") else cfg["repo"], enc_names, enc, torch.bfloat16)
            os.makedirs(os.path.dirname(embed_path(name)), exist_ok=True)
            torch.save({"key": embed_key(), "embeds": {k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
                                                       for k, v in e.items()}}, embed_path(name))
            print("wrote", embed_path(name))
            return
        saved = torch.load(embed_path(name)) if os.path.exists(embed_path(name)) else None
        if saved and saved["key"] == embed_key():
            embeds = {k: (v.float() if v.is_floating_point() else v) for k, v in saved["embeds"].items()}
            res.d["text_encoder"] = "cached from an earlier local encode"
        else:  # no saved embeddings for this prompt yet: encode now, on this machine, and keep them
            embeds = encode_on_cpu(torch, P, MODELS[cfg["embeds"]]["repo"] if cfg.get("embeds") else cfg["repo"], enc_names, enc, torch.bfloat16)
            os.makedirs(os.path.dirname(embed_path(name)), exist_ok=True)
            torch.save({"key": embed_key(), "embeds": {k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
                                                       for k, v in embeds.items()}}, embed_path(name))
            res.d["text_encoder"] = "encoded on this machine's CPU (disk offload)"
        res.d["times_s"]["text_encode"] = round(time.time() - t0, 1)
        res.d.update(meter.snapshot())
        res.save()

        t0 = time.time()
        extra = {n: None for n in enc_names}
        extra.update({k: None for k in ("tokenizer", "tokenizer_2")
                      if k in P.__init__.__code__.co_varnames})
        if name == "framepack":
            from diffusers import HunyuanVideoFramepackTransformer3DModel
            from transformers import SiglipImageProcessor, SiglipVisionModel
            extra["transformer"] = HunyuanVideoFramepackTransformer3DModel.from_pretrained(
                cfg["transformer"], torch_dtype=storage)
            extra["image_encoder"] = SiglipVisionModel.from_pretrained(cfg["image_encoder"], subfolder="image_encoder",
                                                                       dtype=fp32)
            extra["feature_extractor"] = SiglipImageProcessor.from_pretrained(cfg["image_encoder"],
                                                                              subfolder="feature_extractor")
            pipe = P.from_pretrained(cfg["repo"], torch_dtype=storage, **extra)
        else:
            if cfg.get("whole") and device == "cuda":
                # load the video model straight onto the GPU so it never sits in the laptop's RAM
                try:
                    extra["transformer"] = load_sub(cfg["repo"], "transformer", storage, device_map=device)
                    res.d["transformer_load"] = "straight to GPU"
                except Exception as e:
                    res.d["transformer_load"] = f"via RAM ({e.__class__.__name__}: {str(e)[:200]})"
            pipe = P.from_pretrained(cfg["repo"], torch_dtype=storage, **extra)
        place(torch, pipe, vid_names, device, storage, cfg.get("whole", False))
        res.d["times_s"]["load"] = round(time.time() - t0, 1)
        res.d.update(meter.snapshot())
        res.save()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        g = dict(guidance_scale=cfg["guidance"])
        # precomputed embeddings load on the CPU; the pipelines pass them to the model as given
        embeds = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in embeds.items()}
        out = pipe(prompt=None, num_inference_steps=cfg["steps"], generator=gen,
                   callback_on_step_end=on_step, **g, **call, **embeds)
        frames = out.frames[0]

    res.d["times_s"]["generate"] = round(time.time() - t1, 1)
    res.d["times_s"]["total"] = round(time.time() - t_start, 1)
    mp4 = os.path.join(res.dir, "clip.mp4")
    export_to_video(frames, mp4, fps=cfg["fps"])
    if not isinstance(frames[0], Image.Image):
        import numpy as np
        frames = [Image.fromarray((np.clip(f, 0, 1) * 255).astype("uint8")) for f in frames]
    for tag, k in (("first", 0), ("mid", len(frames) // 2), ("last", len(frames) - 1)):
        frames[k].save(os.path.join(res.dir, f"{tag}.jpg"), quality=90)
    frames[-1].save(os.path.join(res.dir, "last.png"))  # lossless, for the continuation test
    res.d.update(meter.snapshot(), status="ok", frames_out=len(frames),
                 seconds_out=round(len(frames) / cfg["fps"], 2), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    gs = res.d["times_s"]["generate"]
    res.d["minutes_per_video_second"] = round(gs / 60 / max(res.d["seconds_out"], 1e-6), 1)
    res.save()
    meter.stop()
    print(json.dumps({k: res.d[k] for k in ("model", "status", "times_s", "minutes_per_video_second")}))


def keyframe(device):
    import torch
    from diffusers import StableDiffusionPipeline
    k = SCENE["keyframe"]
    pipe = StableDiffusionPipeline.from_pretrained(k["model"], torch_dtype=torch.float32, safety_checker=None,
                                                   requires_safety_checker=False)
    pipe.to(device)
    if device == "cuda":
        pipe.enable_attention_slicing()
    g = torch.Generator("cpu").manual_seed(k.get("seed", SCENE["seed"]))
    img = pipe(SCENE["prompt"], negative_prompt=SCENE["negative"], width=k["width"], height=k["height"],
               num_inference_steps=k["steps"], guidance_scale=k["guidance"], generator=g).images[0]
    os.makedirs(OUT, exist_ok=True)
    img.save(os.path.join(OUT, "keyframe.png"))
    print("wrote", os.path.join(OUT, "keyframe.png"))


def fetch(name):
    """Download a model's weights, retrying (home internet drops)."""
    from diffusers import DiffusionPipeline
    from huggingface_hub import snapshot_download
    cfg = MODELS[name]
    jobs = [lambda: DiffusionPipeline.download(cfg["repo"])]
    if cfg.get("embeds"):  # shares another model's text encoder (and its cached embeddings): skip it
        jobs = [lambda: snapshot_download(cfg["repo"], ignore_patterns=["text_encoder/*", "media/*", "*.gif"])]
    if name == "animatediff":
        jobs.append(lambda: snapshot_download(cfg["adapter"], allow_patterns=["*.json", "*.safetensors"]))
    if name == "framepack":
        jobs.append(lambda: snapshot_download(cfg["transformer"]))
        jobs.append(lambda: snapshot_download(cfg["image_encoder"],
                                              allow_patterns=["image_encoder/*", "feature_extractor/*"]))
    for job in jobs:
        for attempt in range(1, 31):
            try:
                print("->", job())
                break
            except Exception as e:  # network drop: wait and resume (the hub resumes partial files)
                print(f"download failed ({e.__class__.__name__}: {e}); retry {attempt} in 30 s", flush=True)
                time.sleep(30)
        else:
            raise SystemExit(f"could not download {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "fetch", "keyframe", "run", "report", "embed"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--continue", dest="cont", action="store_true",
                    help="image-to-video only: a second clip from the last frame of the first")
    a = ap.parse_args()
    if a.cmd == "list":
        for n in ORDER:
            print(f"{n:<14} {MODELS[n]['what']}")
        return
    if a.cmd == "report":
        import report
        report.main(OUT, MODELS, ORDER)
        return
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.cmd == "fetch":
        fetch(a.model)
    elif a.cmd == "keyframe":
        keyframe(device)
    elif a.cmd == "embed":  # encode the prompt once, on this machine's CPU, and cache the embeddings
        run_model(a.model, "cpu", False, embed_only=True)
    elif a.cmd == "run":
        name = a.model
        try:
            run_model(name, device, a.smoke, a.cont)
        except BaseException as e:  # record the failure: that is a result too
            p = os.path.join(OUT, name + ("-smoke" if a.smoke else "") + ("-cont" if a.cont else ""), "result.json")
            d = json.load(open(p)) if os.path.exists(p) else {"model": name}
            msg = f"{e.__class__.__name__}: {e}"
            oom = "out of memory" in msg.lower() or isinstance(e, MemoryError)
            d.update(status="oom" if oom else ("killed" if isinstance(e, KeyboardInterrupt) else "error"),
                     error=msg[:2000], traceback=traceback.format_exc()[-4000:],
                     finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump(d, open(p, "w"), indent=1)
            print("FAILED:", msg[:500], file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
