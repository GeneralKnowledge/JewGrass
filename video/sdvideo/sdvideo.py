"""Music video from Stable Diffusion images: one painted shot per sung line, a slow camera
move through each, the picture evolving between two keyframes, cuts where lines start, the
sung words set into the picture, the song underneath.

  python sdvideo.py keyframes glen-chorus.yaml [--only 3,5] [--device cuda|cpu]   # GPU, ~15 s per image
  python sdvideo.py render glen-chorus.yaml [--preview]                          # CPU, no AI models

keyframes writes out/<name>/keys/NN-a.png and NN-b.png and out/<name>/contact.jpg, so the
pictures can be judged before anything is animated. render needs only those PNGs, so a
re-render (new cuts, camera, text) never runs a model again.

Why not an AI video model: on the band laptop (GTX 1060 6 GB, 8 GB RAM) the ones that fit
either flashed (AnimateDiff) or melted the scene (LTX); see video/bench/.
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.dirname(HERE)
FONT = os.path.join(VIDEO, "assets", "fonts", "Caveat-VF.ttf")
W, H, FPS = 1280, 720, 24


def load(spec_path):
    spec = yaml.safe_load(open(spec_path))
    spec["name"] = os.path.splitext(os.path.basename(spec_path))[0]
    spec["out"] = os.path.join(os.environ.get("SDVIDEO_OUT", os.path.join(HERE, "out")), spec["name"])
    os.makedirs(os.path.join(spec["out"], "keys"), exist_ok=True)
    return spec


# ---------------------------------------------------------------- keyframes (GPU)

def keyframes(spec, device, only, tries=0):
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
    model = spec.get("model", "stable-diffusion-v1-5/stable-diffusion-v1-5")
    # fp32: the 1060 (Pascal) has no fast 16-bit maths, and fp16 gave NaNs on it before
    t2i = StableDiffusionPipeline.from_pretrained(model, torch_dtype=torch.float32, safety_checker=None,
                                                  requires_safety_checker=False).to(device)
    i2i = StableDiffusionImg2ImgPipeline(**t2i.components)
    if device == "cuda":
        t2i.enable_attention_slicing()
    w, h = spec["size"]
    steps = 4 if os.environ.get("SDVIDEO_SMOKE") else spec.get("steps", 30)
    for i, shot in enumerate(spec["shots"]):
        if only and i not in only:
            continue
        seed = shot.get("seed", spec["seed"] + 101 * i)
        prompt = f'{shot["prompt"]}, {spec["style"]}'
        if tries:  # candidates only: several seeds of the first picture, to choose from (set `seed:`)
            cand = []
            for s in range(seed, seed + tries):
                g = torch.Generator("cpu").manual_seed(s)
                img = t2i(prompt, negative_prompt=spec["negative"], width=w, height=h, num_inference_steps=steps,
                          guidance_scale=spec.get("guidance", 7.5), generator=g).images[0]
                cand.append((s, img))
            sheet = Image.new("RGB", (w // 2 * len(cand), h // 2 + 30), (18, 16, 22))
            d = ImageDraw.Draw(sheet)
            for k, (s, img) in enumerate(cand):
                sheet.paste(img.resize((w // 2, h // 2)), (k * w // 2, 30))
                d.text((k * w // 2 + 8, 2), f"seed {s}", font=ImageFont.truetype(FONT, 24), fill=(235, 225, 200))
            sheet.save(os.path.join(spec["out"], f"candidates-{i + 1:02d}.jpg"), quality=88)
            print(f"shot {i + 1}: candidates", flush=True)
            continue
        g = torch.Generator("cpu").manual_seed(seed)
        a = t2i(prompt, negative_prompt=spec["negative"], width=w, height=h, num_inference_steps=steps,
                guidance_scale=spec.get("guidance", 7.5), generator=g).images[0]
        a.save(key_path(spec, i, "a"))
        # the end of the shot: the same picture, repainted a little (strength), so the
        # shot holds its place but things in it shift and grow
        g = torch.Generator("cpu").manual_seed(seed + 1)
        b = i2i(prompt, image=a, negative_prompt=spec["negative"], strength=shot.get("evolve", 0.4),
                num_inference_steps=steps, guidance_scale=spec.get("guidance", 7.5), generator=g).images[0]
        b.save(key_path(spec, i, "b"))
        print(f"shot {i + 1}/{len(spec['shots'])}: {shot['line']}", flush=True)
    if not tries:
        contact(spec)


def key_path(spec, i, ab):
    return os.path.join(spec["out"], "keys", f"{i:02d}-{ab}.png")


def contact(spec):
    tw, th = 384, 224
    n = len(spec["shots"])
    sheet = Image.new("RGB", (tw * 2 + 8, (th + 30) * n), (18, 16, 22))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 22)
    for i, shot in enumerate(spec["shots"]):
        y = i * (th + 30)
        d.text((8, y + 2), f'{i + 1}. {shot["line"]}', font=f, fill=(235, 225, 200))
        for j, ab in enumerate("ab"):
            p = key_path(spec, i, ab)
            if os.path.exists(p):
                sheet.paste(Image.open(p).convert("RGB").resize((tw, th)), (j * (tw + 8), y + 30))
    sheet.save(os.path.join(spec["out"], "contact.jpg"), quality=88)


# ---------------------------------------------------------------- render (CPU)

def song_lines(spec):
    """The sung lines inside [start, end), with word times, from the song's timing.yaml."""
    t = yaml.safe_load(open(os.path.join(VIDEO, "songs", spec["song"], "timing.yaml")))
    lines = [l for l in t["lines"] if spec["start"] - 1 <= l["words"][0][0] < spec["end"]]
    want = [s["line"] for s in spec["shots"]]
    got = [l["text"] for l in lines]
    if [x.lower() for x in got[:len(want)]] != [x.lower() for x in want]:
        raise SystemExit(f"shot lines don't match the song's timing.yaml lines:\n {want}\n {got}")
    return lines[:len(want)]


def beats(spec):
    p = os.path.join(VIDEO, "songs", spec["song"], "media", "beats.json")
    if not os.path.exists(p):
        return np.array([])
    b = np.array(json.load(open(p))["beats"])
    return b[(b >= spec["start"]) & (b < spec["end"])]


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


CAMERA = {  # (start, end) as (zoom, x, y): zoom >= 1, x/y in -1..1 of the spare margin
    "push": ((1.0, 0, 0), (1.18, 0, -0.2)),
    "pull": ((1.2, 0, 0.1), (1.02, 0, 0)),
    "pan-left": ((1.12, 0.9, 0), (1.12, -0.9, 0)),
    "pan-right": ((1.12, -0.9, 0), (1.12, 0.9, 0)),
    "rise": ((1.14, 0, 0.9), (1.14, 0, -0.9)),
}


def frame_of(img, zoom, x, y):
    """Crop a W x H view from img (already at 1.25x size) at this zoom/offset."""
    iw, ih = img.size
    cw, ch = iw / (1.25 * zoom), ih / (1.25 * zoom)
    cx = iw / 2 + x * (iw - cw) / 2
    cy = ih / 2 + y * (ih - ch) / 2
    return img.resize((W, H), Image.BICUBIC, box=(cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2))


class Lyrics:
    """The sung line, painted onto the picture: hand lettering in cream with dark ink edges,
    each word fading in as it is sung, the word being sung in gold."""

    def __init__(self, size=78):
        self.f = ImageFont.truetype(FONT, size)
        try:
            self.f.set_variation_by_name(b"Bold")
        except Exception:
            pass

    def layout(self, words, at):
        space = self.f.getlength(" ")
        rows, row, wid = [], [], 0
        for t, w in words:
            lw = self.f.getlength(w)
            if row and wid + space + lw > W * 0.84:
                rows.append(row)
                row, wid = [], 0
            row.append((t, w, lw))
            wid += lw + (space if wid else 0)
        rows.append(row)
        lh = int(self.f.size * 1.05)
        y0 = 40 if at == "top" else H - 50 - lh * len(rows)
        out = []
        for r, row in enumerate(rows):
            total = sum(x[2] for x in row) + space * (len(row) - 1)
            x = (W - total) / 2
            for t, w, lw in row:
                out.append((t, w, x, y0 + r * lh))
                x += lw + space
        return out

    def draw(self, frame, placed, now, end):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ink = ImageDraw.Draw(layer)
        fade_out = 1 - ease((now - (end - 0.25)) / 0.25)
        cur = max([t for t, *_ in placed if t <= now], default=None)
        for t, w, x, y in placed:
            a = ease((now - t + 0.05) / 0.15) * fade_out
            if a <= 0:
                continue
            col = (255, 206, 84) if t == cur else (250, 240, 214)
            ink.text((x, y), w, font=self.f, fill=col + (int(255 * a),),
                     stroke_width=5, stroke_fill=(28, 16, 40, int(235 * a)))
        shadow = layer.split()[3].filter(ImageFilter.GaussianBlur(9))
        dark = Image.new("RGBA", (W, H), (10, 4, 20, 0))
        dark.putalpha(shadow.point(lambda v: int(v * 0.55)))
        frame.alpha_composite(dark, (6, 8))
        frame.alpha_composite(layer)
        return frame


def render(spec, preview):
    lines = song_lines(spec)
    bt = beats(spec)
    starts = [spec["start"]] + [l["words"][0][0] for l in lines[1:]] + [spec["end"]]
    lyr = Lyrics()
    out = os.path.join(spec["out"], "preview.mp4" if preview else "video.mp4")
    fps = 12 if preview else FPS
    dur = spec["end"] - spec["start"]
    audio = os.path.join(VIDEO, "songs", spec["song"], "media", "master.flac")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    if os.path.exists(audio):
        cmd += ["-ss", f"{spec['start']:.3f}", "-t", f"{dur:.3f}", "-i", audio, "-c:a", "aac", "-b:a", "192k",
                "-af", f"afade=t=in:d=0.3,afade=t=out:st={dur - 0.6:.2f}:d=0.6"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast" if preview else "medium", "-crf", "19",
            "-pix_fmt", "yuv420p", "-shortest", out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    big = (int(W * 1.25), int(H * 1.25))
    for i, shot in enumerate(spec["shots"]):
        a = Image.open(key_path(spec, i, "a")).convert("RGB").resize(big, Image.LANCZOS)
        b = Image.open(key_path(spec, i, "b")).convert("RGB").resize(big, Image.LANCZOS)
        t0, t1 = starts[i], starts[i + 1]
        (z0, x0, y0), (z1, x1, y1) = CAMERA[shot.get("camera", "push")]
        placed = lyr.layout([(t, w) for t, w in lines[i]["words"]], shot.get("text_at", "top"))
        n = round((t1 - spec["start"]) * fps) - round((t0 - spec["start"]) * fps)
        for k in range(n):
            now = t0 + k / fps
            u = k / max(n - 1, 1)
            e = ease(u)
            # a small kick on each beat, decaying fast: the picture breathes with the drums
            since = now - bt[bt <= now][-1] if len(bt) and (bt <= now).any() else 9
            kick = 0.012 * math.exp(-since / 0.12)
            zoom = (z0 + (z1 - z0) * e) * (1 + kick)
            fa = frame_of(a, zoom, x0 + (x1 - x0) * e, y0 + (y1 - y0) * e)
            fb = frame_of(b, zoom, x0 + (x1 - x0) * e, y0 + (y1 - y0) * e)
            f = Image.blend(fa, fb, ease((u - 0.1) / 0.8)).convert("RGBA")
            # cut in from white for 2 frames: a hard cut on the line, softened just enough
            if k < 2:
                f = Image.blend(f, Image.new("RGBA", (W, H), (255, 250, 235, 255)), 0.35 * (2 - k) / 2)
            f = lyr.draw(f, placed, now, t1)
            ff.stdin.write(f.convert("RGB").tobytes())
        print(f"rendered shot {i + 1}/{len(spec['shots'])}", flush=True)
    ff.stdin.close()
    ff.wait()
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["keyframes", "render", "contact"])
    ap.add_argument("spec")
    ap.add_argument("--only", default="", help="comma-separated shot numbers (1-based) to (re)make")
    ap.add_argument("--device", default=None)
    ap.add_argument("--preview", action="store_true", help="12 fps, fast encode")
    ap.add_argument("--tries", type=int, default=0, help="keyframes: N seeds per shot as candidates only")
    a = ap.parse_args()
    spec = load(a.spec)
    if a.cmd == "keyframes":
        import torch
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        only = {int(x) - 1 for x in a.only.split(",") if x.strip()}
        keyframes(spec, dev, only, a.tries)
    elif a.cmd == "contact":
        contact(spec)
    else:
        render(spec, a.preview)


if __name__ == "__main__":
    sys.exit(main())
